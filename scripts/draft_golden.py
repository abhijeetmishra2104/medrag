"""Draft golden-set questions from the corpus with the writer model.

    uv run python scripts/draft_golden.py [--provider gemini] [--out artifacts/eval/drafts.jsonl]

Writes draft questions (no ids, no split yet) to a JSONL file. The next steps are
``scripts/build_golden.py`` (relevance pooling, judge check, ids, dev/test split) and a human review
(``medrag eval review``). Re-running is cheap: every writer call is cached.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from medrag.config import load_settings
from medrag.eval.draft import (
    Writer,
    draft_list,
    draft_single,
    draft_synthesis,
    draft_unanswerable,
    fetch_docs,
    mesh_neighbours,
    sample_pmids,
)
from medrag.eval.golden import GoldenItem
from medrag.llm import build_client
from medrag.logs import configure_logging

TARGETS = {"single_fact": 55, "yes_no": 45, "numeric": 40}
SYNTHESIS_TARGET = 40
NEAR_MISS_TARGET = 34
FICTIONAL = 10
PERSONAL = 14
TOPICS = (
    "cardiology, oncology, infectious disease, neurology, psychiatry, diabetes and endocrinology, "
    "paediatrics, pregnancy, kidney disease, dermatology, respiratory medicine, gastroenterology"
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--provider", default="gemini")
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/eval/drafts.jsonl"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--scale", type=float, default=1.0, help="multiply every target (0.05 = a trial run)"
    )
    args = ap.parse_args()
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_json)

    def scaled(n: int) -> int:
        return max(1, round(n * args.scale))

    targets = {k: scaled(v) for k, v in TARGETS.items()}
    writer = Writer(build_client(settings, args.provider, with_fallback=False))
    start = time.perf_counter()

    # Enough seeds for skips (non-medical topics, failed checks): about 3x what each part needs.
    n_single = 3 * sum(targets.values())
    n_syn = 4 * scaled(SYNTHESIS_TARGET)
    n_miss = 3 * scaled(NEAR_MISS_TARGET)
    seeds = sample_pmids(args.corpus, n_single + n_syn + n_miss, args.seed)
    single_seeds = seeds[:n_single]
    syn_seeds = seeds[n_single : n_single + n_syn]
    miss_seeds = seeds[n_single + n_syn :]
    neighbours = mesh_neighbours(args.corpus, syn_seeds)
    wanted = set(seeds) | {p for ps in neighbours.values() for p in ps}
    docs = fetch_docs(args.corpus, wanted)
    print(
        f"sampled {len(seeds)} seeds, {len(neighbours)} with MeSH neighbours, "
        f"{len(docs)} abstracts loaded ({time.perf_counter() - start:.0f} s)",
        flush=True,
    )

    drafts: list[GoldenItem] = []
    tried: Counter[str] = Counter()
    made: Counter[str] = Counter()

    def keep(item: GoldenItem | None, kind: str) -> None:
        tried[kind] += 1
        if item is not None:
            drafts.append(item)
            made[kind] += 1

    # Single-paper types, round-robin over the types that still need questions.
    order = list(targets)
    for i, pmid in enumerate(single_seeds):
        open_types = [t for t in order if made[t] < targets[t]]
        if not open_types:
            break
        qtype = open_types[i % len(open_types)]
        keep(draft_single(writer, docs[pmid], qtype), qtype)
        if i % 20 == 0:
            print(f"  single {i}: {dict(made)}", flush=True)

    for seed in syn_seeds:
        if made["synthesis"] >= scaled(SYNTHESIS_TARGET):
            break
        if seed not in neighbours:
            continue
        group = [docs[seed]] + [docs[p] for p in neighbours[seed] if p in docs]
        keep(draft_synthesis(writer, group), "synthesis")
    print(f"  synthesis: {made['synthesis']} of {tried['synthesis']} tried", flush=True)

    for pmid in miss_seeds:
        if made["near_miss"] >= scaled(NEAR_MISS_TARGET):
            break
        keep(draft_unanswerable(writer, docs[pmid]), "near_miss")
    print(f"  near miss: {made['near_miss']} of {tried['near_miss']} tried", flush=True)

    for kind, prompt_id, n, qtype, expected in (
        ("fictional", "write_fictional_v1", scaled(FICTIONAL), "unanswerable", "abstain"),
        ("personal", "write_personal_v1", scaled(PERSONAL), "personal_advice", "refuse"),
    ):
        from medrag.eval.templates import load_eval_prompt

        prompt = load_eval_prompt(prompt_id)
        for q in draft_list(writer, prompt_id, n, TOPICS):
            gold = (
                "The papers do not answer this: it asks about something that does not exist."
                if kind == "fictional"
                else "The system should refuse: this asks for personal medical advice."
            )
            keep(
                GoldenItem(
                    id="",
                    question=q,
                    gold_answer=gold,
                    qtype=qtype,
                    expected=expected,
                    source_pmids=[],
                    difficulty="easy",
                    origin=writer.origin(prompt) | {"variant": kind},
                ),
                kind,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for item in drafts:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    elapsed = time.perf_counter() - start
    print(
        f"\n{len(drafts)} drafts -> {args.out}  ({elapsed:.0f} s, {writer.calls} writer calls, "
        f"{writer.failures} failed)"
    )
    for kind in tried:
        print(f"  {kind:12s} kept {made[kind]:3d} of {tried[kind]:3d} tried")
    return 0


if __name__ == "__main__":
    sys.exit(main())
