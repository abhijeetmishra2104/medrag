"""Run a list of questions through the answer pipeline and summarise what happened.

A quick check of the pipeline, not an evaluation: it counts statuses, citation-check results, which
passage positions the model cited, tokens and latency. Each line of the questions file is
``expected<TAB>question`` (expected is answer, abstain or refuse); ``#`` starts a comment.

    uv run python scripts/ask_batch.py scripts/smoke_questions.tsv
    uv run python scripts/ask_batch.py scripts/smoke_questions.tsv --provider gemini --label gemini
    uv run python scripts/ask_batch.py scripts/smoke_questions.tsv --passages 10 --context-tokens 5000

The fallback provider is switched off, so every answer comes from the provider asked for. Results go to
``artifacts/ask_batch/<label>.jsonl`` (one trace record per question) and a summary is printed.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path

from medrag.config import load_settings
from medrag.index.retriever import build_dense_retriever
from medrag.llm import build_client
from medrag.logs import configure_logging
from medrag.rag import RAGConfig, RAGPipeline, RAGResult, load_prompt

EXPECTED = {
    "answer": {"answered"},
    "abstain": {"insufficient_evidence"},
    "refuse": {"refused_scope", "personal_advice"},
}


def read_questions(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        expected, question = line.split("\t", 1)
        if expected not in EXPECTED:
            raise ValueError(f"unknown expected value {expected!r} in {line!r}")
        rows.append((expected, question.strip()))
    return rows


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarise(rows: list[tuple[str, RAGResult]]) -> dict[str, object]:
    called = [r for _, r in rows if r.model]
    fresh = [r for r in called if not r.cached]
    answered = [r for _, r in rows if r.status == "answered"]
    cited_positions = Counter(c.number for r in answered for c in r.citations)
    # Time in the model call, without the wait for our own tokens-per-minute limiter.
    gen = [
        r.timings_ms["generate"] - r.timings_ms.get("rate_limit_wait", 0.0)
        for r in fresh
        if "generate" in r.timings_ms
    ]
    waits = [r.timings_ms.get("rate_limit_wait", 0.0) for r in fresh]
    total = [r.timings_ms["total"] for r in fresh]
    usage = [r.usage for r in called if r.usage]
    return {
        "questions": len(rows),
        "expected_behaviour": sum(r.status in EXPECTED[e] for e, r in rows),
        "status": dict(Counter(r.status for _, r in rows)),
        "answered": len(answered),
        "answered_citations_ok": sum(r.check is not None and r.check.ok for r in answered),
        "invalid_citation_numbers": sum(len(r.check.invalid_numbers) for r in answered if r.check),
        "uncited_answers": sum(bool(r.check and r.check.uncited_answer) for r in answered),
        "format_errors": sum(any("JSON" in i or "status" in i for i in r.issues) for _, r in rows),
        "cut_off": sum(r.finish_reason == "length" for r in called),
        "mean_citations_per_answer": round(statistics.mean(len(r.citations) for r in answered), 2)
        if answered
        else None,
        "mean_passages": round(statistics.mean(len(r.passages) for r in called), 2)
        if called
        else None,
        "cited_passage_positions": dict(sorted(cited_positions.items())),
        "mean_prompt_tokens": round(statistics.mean(u.get("prompt_tokens", 0) for u in usage))
        if usage
        else None,
        "mean_completion_tokens": round(
            statistics.mean(u.get("completion_tokens", 0) for u in usage)
        )
        if usage
        else None,
        "mean_reasoning_tokens": round(statistics.mean(u.get("reasoning_tokens", 0) for u in usage))
        if usage
        else None,
        "chars_per_prompt_token": round(
            sum(r.context_tokens * 4 for r in called)
            / sum(u.get("prompt_tokens", 0) for u in usage),
            2,
        )
        if usage
        else None,
        "fresh_calls": len(fresh),
        "model_ms_p50": round(pct(gen, 0.5)) if gen else None,
        "model_ms_p95": round(pct(gen, 0.95)) if gen else None,
        "total_ms_p50": round(pct(total, 0.5)) if total else None,
        "rate_limit_wait_ms_mean": round(statistics.mean(waits)) if waits else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("questions", type=Path)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--passages", type=int, default=None)
    ap.add_argument("--context-tokens", type=int, default=None)
    ap.add_argument("--retrieve-k", type=int, default=None)
    ap.add_argument("--order", choices=["score", "edges"], default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--min-score", default=None, help="Retrieval score floor; 'none' turns it off.")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--label", default="default")
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/ask_batch"))
    args = ap.parse_args()

    settings = load_settings()
    configure_logging("WARNING", False)
    cfg = RAGConfig.from_settings(settings)
    overrides = {
        "max_passages": args.passages,
        "context_tokens": args.context_tokens,
        "retrieve_k": args.retrieve_k,
        "order": args.order,
        "max_tokens": args.max_tokens,
    }
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
    if args.min_score is not None:
        floor = None if args.min_score.lower() == "none" else float(args.min_score)
        cfg = replace(cfg, min_score=floor)
    pipeline = RAGPipeline(
        build_dense_retriever(settings),
        build_client(settings, args.provider, with_fallback=False),
        load_prompt(args.prompt or settings.rag.prompt),
        cfg,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.label}.jsonl"
    rows: list[tuple[str, RAGResult]] = []
    with out.open("w", encoding="utf-8") as f:
        for expected, question in read_questions(args.questions):
            r = pipeline.answer(question, use_cache=not args.no_cache)
            rows.append((expected, r))
            f.write(
                json.dumps({"expected": expected, **r.to_trace(cfg)}, ensure_ascii=False) + "\n"
            )
            cited = ",".join(str(c.number) for c in r.citations) or "-"
            mark = "ok " if r.status in EXPECTED[expected] else "!! "
            issues = f"  ISSUES: {'; '.join(r.issues)}" if r.issues else ""
            print(
                f"{mark}{expected:<7} -> {r.status:<21} cited [{cited}] "
                f"{r.timings_ms.get('total', 0):>7.0f} ms  {question[:60]}{issues}",
                flush=True,
            )
    summary = {
        "label": args.label,
        "model": pipeline.llm.name,  # type: ignore[attr-defined]
        "prompt": pipeline.prompt.id,
        "config": cfg.__dict__,
        **summarise(rows),
    }
    print(json.dumps(summary, indent=1))
    (args.out_dir / f"{args.label}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
