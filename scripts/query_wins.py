"""Per-question comparison of two evaluation runs: by question type, and the questions with the largest
differences either way (with the relevant papers each run found or missed).

    uv run python scripts/query_wins.py RUN_A RUN_B [--metric ndcg@10] [--top 8]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from medrag.eval.golden import load_qrels


def load(run: Path) -> dict[str, dict]:
    with (run / "results.jsonl").open(encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r.get("retrieval")}


def _ranked(record: dict) -> list[int]:
    r = record["ranked"]
    return [int(p) for p in (json.loads(r) if isinstance(r, str) else r)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--metric", default="ndcg@10")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()
    ra, rb = load(args.a), load(args.b)
    qrels = load_qrels(Path("eval/golden/qrels_v1.jsonl"))
    shared = [q for q in ra if q in rb]
    by_type: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for q in shared:
        by_type[ra[q]["qtype"]].append(
            (ra[q]["retrieval"][args.metric], rb[q]["retrieval"][args.metric])
        )
    print(f"{args.metric} by question type (A = {args.a.name}, B = {args.b.name})")
    for t, v in sorted(by_type.items()):
        a, b = mean(x for x, _ in v), mean(y for _, y in v)
        better = sum(y > x for x, y in v)
        worse = sum(y < x for x, y in v)
        print(
            f"  {t:12s} n={len(v):3d}  A {a:.3f}  B {b:.3f}  B-A {b - a:+.3f}  "
            f"B better {better} / worse {worse}"
        )
    diffs = sorted(
        shared, key=lambda q: rb[q]["retrieval"][args.metric] - ra[q]["retrieval"][args.metric]
    )
    for title, qs in (("B better", diffs[::-1][: args.top]), ("A better", diffs[: args.top])):
        print(f"\n{title}:")
        for q in qs:
            d = rb[q]["retrieval"][args.metric] - ra[q]["retrieval"][args.metric]
            if (title == "B better" and d <= 0) or (title == "A better" and d >= 0):
                break
            rel = {p for p, g in qrels.get(q, {}).items() if g > 0}
            top_a = set(_ranked(ra[q])[:10]) & rel
            top_b = set(_ranked(rb[q])[:10]) & rel
            print(
                f"  {q} [{ra[q]['qtype']}] {args.metric} A {ra[q]['retrieval'][args.metric]:.3f} "
                f"B {rb[q]['retrieval'][args.metric]:.3f}: {ra[q]['question']}"
            )
            print(
                f"      relevant {len(rel)}; in top 10 only A: {sorted(top_a - top_b)}  "
                f"only B: {sorted(top_b - top_a)}"
            )


if __name__ == "__main__":
    main()
