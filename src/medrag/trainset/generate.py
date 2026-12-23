"""Write synthetic search queries for sampled passages with a small open model on a GPU.

    python -m medrag.trainset.generate --passages passages.parquet --out queries/ --model Qwen/...

For each passage the model writes three queries in one reply, one per style:

- ``keyword``: what people type into a search box ("statin myopathy coenzyme Q10");
- ``question``: a plain research question;
- ``clinical``: a question phrased the way a clinician or researcher would ask it (population,
  intervention or exposure, outcome).

One reply for all three styles reads the passage once (the prompt is ~80% of the tokens), and the model
sees its own earlier queries, which nudges it to make them differ.

The job is resumable: passages are processed in fixed shards of ``--shard-size``; a shard whose file exists
is skipped, and ``--resume-from`` copies finished shards from an earlier run's output. ``--time-budget``
stops cleanly before a hosted session's time limit, so the finished shards are saved.

Runs on Kaggle with only torch, transformers and pyarrow (the package is installed without dependencies).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

PROMPT_ID = "queries_v1"
STYLES = ("keyword", "question", "clinical")
EXAMPLE_PMIDS = (40465943,)
"""Papers used as the worked example inside the prompt; never sampled for training."""

SYSTEM = """You write search queries that people would type to find a medical research abstract.

You get one abstract. Write three different queries that this abstract answers:
1. "keyword": 3 to 8 words, the way people type into a search engine. No question mark.
2. "question": one plain-English research question, 8 to 25 words.
3. "clinical": one question phrased the way a clinician or researcher asks it (the patients or
   population, the treatment or exposure, the outcome), 10 to 30 words.

Rules:
- The searcher has NOT seen the abstract. Never write "this study", "the authors", "the abstract",
  "the passage" or "the trial" as if the reader knows which one.
- Ask about the main finding or a specific result that the abstract really reports.
- Do not copy phrases from the abstract: use your own words, synonyms, common or lay terms, and
  spelled-out or abbreviated forms where natural. Never copy more than 4 words in a row.
- Do not put numbers from the results into the query.
- The three queries must differ from each other in words, not only in form.

Reply with one JSON object and nothing else:
{"keyword": "...", "question": "...", "clinical": "..."}"""

EXAMPLE_PASSAGE = (
    "Over-the-counter and compounded mouthwashes for radiotherapy-induced xerostomia: a randomized "
    "controlled trial.\nHead and neck radiotherapy quantitatively and qualitatively compromises "
    "salivary flow, and salivary substitutes have the potential to alleviate the symptoms. This study "
    "aims to assess the effectiveness of two salivary substitutes in relieving symptoms of "
    "radiotherapy-induced xerostomia through a double-blind randomized controlled trial. Twenty-four "
    "patients were selected from a dental oncology clinic and randomly assigned to the over-the-counter "
    "or compounded mouthwash group. Each patient was instructed to rinse their oral cavity with the "
    "assigned solution three times a day for 30 days. Both participants and researchers were blinded to "
    "the product used during the trial. The impact of xerostomia was assessed using a numerical rating "
    "scale and validated questionnaires on oral health-related quality of life and xerostomia, "
    "administered before and after the intervention and subsequently compared. Both groups exhibited a "
    "statistically significant reduction in xerostomia symptoms. The studied salivary substitutes "
    "produced transient beneficial effects on complaints of radiotherapy-induced xerostomia."
)
EXAMPLE_REPLY = json.dumps(
    {
        "keyword": "saliva substitute rinse dry mouth after head neck radiation",
        "question": "Do artificial saliva mouth rinses ease dry mouth caused by radiation treatment "
        "for head and neck cancer?",
        "clinical": "In head and neck cancer patients with radiation-induced xerostomia, does a "
        "commercial saliva substitute relieve symptoms as well as a pharmacy-compounded one?",
    }
)


def passage_text(title: str, text: str) -> str:
    return f"{title.strip()}\n{text.strip()}"


def build_messages(title: str, text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Abstract:\n{EXAMPLE_PASSAGE}"},
        {"role": "assistant", "content": EXAMPLE_REPLY},
        {"role": "user", "content": f"Abstract:\n{passage_text(title, text)}"},
    ]


_OBJECT = re.compile(r"\{.*?\}", re.S)


def parse_reply(reply: str) -> dict[str, str] | None:
    """The three queries from a reply, or None when no JSON object with all three non-empty keys."""
    for m in _OBJECT.finditer(reply):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and all(isinstance(d.get(s), str) and d[s].strip() for s in STYLES):
            return {s: " ".join(d[s].split()) for s in STYLES}
    return None


# --- the GPU job ---------------------------------------------------------------------------------------


def token_batches(
    order: list[int], lengths: list[int], max_items: int, max_tokens: int
) -> list[list[int]]:
    """Consecutive batches of ``order`` (sorted by length) with at most ``max_items`` prompts and at most
    ``max_tokens`` padded prompt tokens (items x longest prompt), so long passages get smaller batches."""
    out: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        longest = max([lengths[j] for j in cur] + [lengths[i]])
        if cur and (len(cur) + 1 > max_items or (len(cur) + 1) * longest > max_tokens):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def _shards(n: int, size: int) -> list[tuple[int, int]]:
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def run(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(args.passages, columns=["chunk_id", "pmid", "title", "text"]).to_pylist()
    if args.limit:
        rows = rows[: args.limit]
    if args.resume_from:
        for prev in sorted(Path(args.resume_from).glob("queries-*.jsonl")):
            if not (out / prev.name).exists():
                shutil.copy2(prev, out / prev.name)
                print("copied", prev.name, flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    complete = _vllm(args, tok) if args.backend == "vllm" else _hf(args, tok)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"model {args.model} on {gpu} ({args.backend}), {len(rows)} passages", flush=True)

    t_start = time.time()
    report = {
        "model": args.model,
        "gpu": gpu,
        "backend": args.backend,
        "worker": args.worker,
        "prompt_id": PROMPT_ID,
        "shards": [],
    }
    for si, (a, b) in enumerate(_shards(len(rows), args.shard_size)):
        if si % args.workers != args.worker:
            continue
        path = out / f"queries-{si:05d}.jsonl"
        if path.exists():
            continue
        if args.time_budget and time.time() - t_start > args.time_budget:
            print("time budget reached; stopping before shard", si, flush=True)
            break
        t0 = time.time()
        shard = rows[a:b]
        prompts = [
            tok.apply_chat_template(
                build_messages(r["title"], r["text"]), tokenize=False, add_generation_prompt=True
            )
            for r in shard
        ]
        lengths = [len(tok(p).input_ids) for p in prompts]
        replies, new_tokens = complete(prompts, lengths, args.seed + si)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for i, r in enumerate(shard):
                rec = {
                    "chunk_id": r["chunk_id"],
                    "pmid": r["pmid"],
                    "reply": replies[i],
                    "queries": parse_reply(replies[i]),
                    "prompt_tokens": lengths[i],
                    "model": args.model,
                    "prompt_id": PROMPT_ID,
                    "seed": args.seed + si,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(path)
        secs = time.time() - t0
        report["shards"].append(
            {
                "shard": si,
                "passages": len(shard),
                "seconds": round(secs, 1),
                "new_tokens": new_tokens,
            }
        )
        print(
            f"shard {si}: {len(shard)} passages in {secs:.0f} s "
            f"({len(shard) / secs:.2f}/s, {new_tokens / secs:.0f} new tok/s)",
            flush=True,
        )
    report["seconds"] = round(time.time() - t_start, 1)
    report["shards_total"] = len(_shards(len(rows), args.shard_size))
    (out / f"report-{args.backend}-{args.worker}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "shards"}), flush=True)


def _vllm(args: argparse.Namespace, tok):
    """vLLM: continuous batching and paged attention, many times faster than plain generate()."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        dtype="half",  # the T4 has no bfloat16
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        seed=args.seed,
    )

    def complete(prompts: list[str], lengths: list[int], seed: int) -> tuple[list[str], int]:
        sp = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p if args.temperature > 0 else 1.0,
            max_tokens=args.max_new_tokens,
            seed=seed,
        )
        outs = llm.generate(prompts, sp, use_tqdm=False)
        replies = [o.outputs[0].text for o in outs]
        return replies, sum(len(o.outputs[0].token_ids) for o in outs)

    return complete


def _hf(args: argparse.Namespace, tok):
    """Plain transformers generate(), batched by prompt tokens; a batch that runs out of memory is split."""
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    def complete(prompts: list[str], lengths: list[int], seed: int) -> tuple[list[str], int]:
        replies: dict[int, str] = {}
        new_tokens = 0
        torch.manual_seed(seed)

        def generate(idx: list[int]) -> None:
            nonlocal new_tokens
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
            try:
                with torch.no_grad():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=args.temperature > 0,
                        temperature=args.temperature if args.temperature > 0 else None,
                        top_p=args.top_p if args.temperature > 0 else None,
                        pad_token_id=tok.pad_token_id,
                    )
            except torch.OutOfMemoryError:
                del enc
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    raise
                print(f"out of memory at batch {len(idx)}; splitting", flush=True)
                generate(idx[: len(idx) // 2])
                generate(idx[len(idx) // 2 :])
                return
            tail = gen[:, enc.input_ids.shape[1] :]
            for i, seq in zip(idx, tail, strict=True):
                replies[i] = tok.decode(seq, skip_special_tokens=True)
                new_tokens += int((seq != tok.pad_token_id).sum())

        order = sorted(range(len(prompts)), key=lambda i: lengths[i])
        for idx in token_batches(order, lengths, args.batch_size, args.batch_tokens):
            generate(idx)
        return [replies[i] for i in range(len(prompts))], new_tokens

    return complete


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--passages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--batch-tokens", type=int, default=12_000, help="padded prompt tokens per batch"
    )
    ap.add_argument("--shard-size", type=int, default=500)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume-from", default=None)
    ap.add_argument("--time-budget", type=float, default=0, help="seconds; 0 = no limit")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--worker", type=int, default=0, help="this process takes shards i % workers")
    ap.add_argument("--workers", type=int, default=1)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
