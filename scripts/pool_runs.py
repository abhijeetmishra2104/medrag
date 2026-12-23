"""Judge the papers that evaluation runs put in a top 10 but that have no relevance label yet.

    uv run python scripts/pool_runs.py artifacts/eval/runs/<run> [<run> ...] [--depth 10] [--shard 0/4]

``--shard i/n`` judges only the questions whose id hashes to ``i`` (of ``n``): run n of them in parallel
when the judge's response time, not its rate limit, is the bottleneck. Labels are appended as they arrive.

A new retrieval method can only be scored fairly once the papers it surfaces are labelled (TREC pooling).
Run this on the method's run folders, then score the runs again (the cached search results are re-scored
against the grown label file by running the same evaluation command).
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import retrieval_sweep as rs

from medrag.config import load_settings
from medrag.eval.golden import append_labels, load_labels, load_qrels, to_qrels
from medrag.eval.judge import Judge
from medrag.eval.pool import label_missing
from medrag.llm import build_client


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: only the questions in shard i of n")
    a = ap.parse_args()
    shard, shards = (int(x) for x in a.shard.split("/"))
    qrels = load_qrels(rs.QRELS)
    pooled = {i.id: i for i in rs.pooled_items()}
    need: dict[str, set[int]] = defaultdict(set)
    for run in a.runs:
        for line in (run / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["id"] not in pooled or zlib.crc32(r["id"].encode()) % shards != shard:
                continue
            have = qrels.get(r["id"], {})
            need[r["id"]].update(p for p in r.get("ranked", [])[: a.depth] if p not in have)
    todo = {q: sorted(ps) for q, ps in need.items() if ps}
    print(f"{len(a.runs)} runs: {sum(map(len, todo.values()))} unjudged papers in a top {a.depth}, "
          f"{len(todo)} questions", flush=True)  # fmt: skip
    if a.dry_run or not todo:
        return
    s = load_settings()
    s.llm.providers["nvidia"].requests_per_minute = max(1, 15 // shards)  # 15/min in total
    judge = Judge(build_client(s, "nvidia", with_fallback=False))
    _, stats = label_missing(
        [pooled[q] for q in todo],
        todo,
        to_qrels(load_labels(rs.QRELS)),
        judge,
        Path("data/corpus"),
        on_labels=lambda labels: append_labels(labels, rs.QRELS),
    )
    print(f"judge: {stats}")


if __name__ == "__main__":
    main()
