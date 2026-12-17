"""Turn drafted questions into the golden set: pooled relevance labels, judge checks, ids, splits.

    uv run python scripts/build_golden.py [--drafts artifacts/eval/drafts.jsonl] [--judge nvidia]

Steps:
1. Give every draft an id (``q0001`` ...) in draft order; drop exact duplicate questions.
2. Pool candidates per question: its source papers, the top 10 papers of dense search with the
   question, and (answerable questions) the top 10 of dense search with the gold answer as the query.
3. The judge grades every pooled paper 0/1/2 (labels are appended to the qrels file as they arrive, so
   an interrupted run resumes where it stopped).
4. Checks: an answerable question whose own source paper the judge does not grade 2 gets a note for
   the human reviewer; an "unanswerable" question for which the judge finds an answering paper is
   rejected automatically (a person can still restore it).
5. Source papers of answerable questions get a grade-2 "source" label.
6. Dev/test split (40/60, by question type, questions sharing a paper kept together) and the smoke
   subset (2 dev questions per type).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from medrag.config import load_settings
from medrag.eval.golden import (
    GoldenItem,
    Label,
    append_labels,
    assign_splits,
    load_golden,
    load_labels,
    pick_smoke,
    save_golden,
    to_qrels,
)
from medrag.eval.judge import Judge
from medrag.eval.pool import build_pool, chunk_search, label_missing
from medrag.index.retriever import build_dense_retriever
from medrag.llm import build_client
from medrag.logs import configure_logging


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drafts", type=Path, default=Path("artifacts/eval/drafts.jsonl"))
    ap.add_argument("--golden", type=Path, default=Path("eval/golden/golden_v1.jsonl"))
    ap.add_argument("--qrels", type=Path, default=Path("eval/golden/qrels_v1.jsonl"))
    ap.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    ap.add_argument("--judge", default="nvidia")
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--dev-share", type=float, default=0.4)
    args = ap.parse_args()
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_json)
    start = time.perf_counter()

    # 1. ids. If the golden file exists already, keep its items (and any human review) as they are.
    if args.golden.exists():
        items = load_golden(args.golden, include_rejected=True)
        print(f"loaded {len(items)} questions from {args.golden}")
    else:
        seen: set[str] = set()
        items = []
        for line in args.drafts.read_text(encoding="utf-8").splitlines():
            item = GoldenItem.from_dict(json.loads(line))
            key = " ".join(item.question.lower().split())
            if key in seen:
                continue
            seen.add(key)
            item.id = f"q{len(items) + 1:04d}"
            items.append(item)
        print(f"{len(items)} questions from {args.drafts}")

    # 2. pool. Personal-advice and invented-entity questions need no relevance labels.
    def pooled(i: GoldenItem) -> bool:
        return i.qtype != "personal_advice" and i.origin.get("variant") != "fictional"

    to_pool = [i for i in items if pooled(i)]
    search = chunk_search(build_dense_retriever(settings))
    pool = build_pool(
        to_pool,
        {
            "dense_question": (search, lambda i: i.question),
            "dense_gold": (search, lambda i: i.gold_answer if i.answerable else None),
        },
        depth=args.depth,
    )
    print(
        f"pooled {sum(len(v) for v in pool.values())} candidates for {len(pool)} questions "
        f"({time.perf_counter() - start:.0f} s)",
        flush=True,
    )

    # 3. judge what has no label yet.
    judge = Judge(build_client(settings, args.judge, with_fallback=False))
    qrels = to_qrels(load_labels(args.qrels))
    done = 0

    def save(labels: list[Label]) -> None:
        nonlocal done
        append_labels(labels, args.qrels)
        done += 1
        if done % 25 == 0:
            print(f"  {done} judge calls ({time.perf_counter() - start:.0f} s)", flush=True)

    _, stats = label_missing(to_pool, pool, qrels, judge, args.corpus, on_labels=save)
    print(f"judge: {stats}")

    # 4. checks against the judge's own grades (before source labels are added).
    labels = load_labels(args.qrels)
    judge_grades: dict[str, dict[int, int]] = {}
    for label in labels:
        if label.by.startswith("judge:"):
            judge_grades.setdefault(label.qid, {})[label.pmid] = label.grade
    notes: Counter[str] = Counter()
    for item in to_pool:
        grades = judge_grades.get(item.id, {})
        if item.answerable:
            low = [p for p in item.source_pmids if grades.get(p, 0) < 2]
            if low and item.qtype != "synthesis":
                _note(item, f"check: the judge graded the source paper {grades.get(low[0])}")
                notes["answerable, source not graded 2"] += 1
            elif (
                item.qtype == "synthesis"
                and sum(grades.get(p, 0) >= 1 for p in item.source_pmids) < 2
            ):
                _note(item, "check: the judge found fewer than two source papers relevant")
                notes["synthesis, < 2 sources relevant"] += 1
        else:
            answering = sorted(p for p, g in grades.items() if g == 2)
            if answering and item.review.status == "unreviewed":
                item.review.status = "rejected"
                _note(item, f"auto: the judge found answering papers {answering[:3]}")
                notes["unanswerable, judge found an answer (rejected)"] += 1

    # 5. source labels.
    have_source = {(lb.qid, lb.pmid) for lb in labels if lb.by == "source"}
    new_source = [
        Label(i.id, p, 2, "source")
        for i in items
        if i.answerable
        for p in i.source_pmids
        if (i.id, p) not in have_source
    ]
    append_labels(new_source, args.qrels)

    # 6. splits and smoke subset (only for a fresh set: never move questions between splits later).
    if not args.golden.exists():
        assign_splits(items, args.dev_share)
        pick_smoke(items)
    save_golden(items, args.golden)

    kept = [i for i in items if i.review.status != "rejected"]
    print(
        f"\nwrote {args.golden}: {len(items)} questions, {len(kept)} not rejected "
        f"({time.perf_counter() - start:.0f} s, {judge.calls} judge calls)"
    )
    for name, n in notes.items():
        print(f"  {name}: {n}")
    table = Counter((i.qtype, i.split) for i in kept)
    for qtype in sorted({q for q, _ in table}):
        print(f"  {qtype:16s} dev {table[(qtype, 'dev')]:3d}  test {table[(qtype, 'test')]:3d}")
    return 0


def _note(item: GoldenItem, text: str) -> None:
    # Re-runs repeat the checks: drop an older automatic note of the same kind instead of stacking them.
    kind = text.split(" the judge")[0]
    kept = [n for n in item.review.note.split("; ") if n and not n.startswith(kind)]
    item.review.note = "; ".join([*kept, text])


if __name__ == "__main__":
    sys.exit(main())
