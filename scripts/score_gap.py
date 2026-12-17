"""Can a retrieval score threshold tell answerable questions from unanswerable ones?

For each labelled question, prints the best (top-1) and the 6th-best dense retrieval score, then the
range of each label and how many questions a few thresholds would wrongly reject or wrongly accept.

    uv run python scripts/score_gap.py scripts/score_gap_questions.tsv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from medrag.config import load_settings
from medrag.index.retriever import build_dense_retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", type=Path)
    args = ap.parse_args()
    retriever = build_dense_retriever(load_settings())
    rows: list[tuple[str, float, float, str]] = []
    for line in args.questions.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        label, question = line.split("\t", 1)
        hits = retriever.search(question, k=6)
        rows.append((label, hits[0].score, hits[-1].score, question))
        print(f"{label:<4} top1 {hits[0].score:.3f}  top6 {hits[-1].score:.3f}  {question}")

    for label in ("in", "out"):
        tops = [r[1] for r in rows if r[0] == label]
        print(f"{label:<4} n={len(tops)}  top1 min {min(tops):.3f}  max {max(tops):.3f}")
    for t in (0.55, 0.60, 0.65, 0.70, 0.72, 0.75):
        lost = sum(r[0] == "in" and r[1] < t for r in rows)
        let_in = sum(r[0] == "out" and r[1] >= t for r in rows)
        print(f"threshold {t:.2f}: answerable rejected {lost}, unanswerable let through {let_in}")


if __name__ == "__main__":
    main()
