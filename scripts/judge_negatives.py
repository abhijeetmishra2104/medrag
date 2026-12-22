"""Measure false negatives: let the judge grade a sample of mined candidates (and the positives).

For a fixed random sample of training queries the judge (the evaluation judge, same prompt) grades the query's
own passage and up to six candidates: the three best fused ranks and three random others from the scored
pool. From those grades:

- positive quality: share of own passages graded 2 (answers the query) / 1 / 0;
- false-negative rate by fused rank and by cross-encoder score;
- for each candidate negative rule (skip top ranks, absolute score threshold, margin to the positive): of
  the candidates the rule would keep, the share the judge says are relevant (grade >= 1) or answering (2).

    uv run python scripts/judge_negatives.py label [--job full] [--n 150]
    uv run python scripts/judge_negatives.py report [--job full]
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent


def paths(job: str) -> tuple[Path, Path]:
    base = ROOT / "data" / "trainset" / job
    return base, base / "judged_negatives.jsonl"


def scored(base: Path) -> dict[str, dict]:
    pairs = {r["qid"]: r for r in pq.read_table(base / "ce_input" / "pairs.parquet").to_pylist()}
    out = {}
    for f in sorted((base / "ce_scores").glob("scores-*.parquet")):
        for r in pq.read_table(f).to_pylist():
            p = pairs[r["qid"]]
            assert p["point_ids"] == r["point_ids"]
            out[r["qid"]] = {**p, "scores": r["scores"]}
    return out


def label(job: str, n: int, rpm: int) -> None:
    from medrag.config import load_settings
    from medrag.eval.judge import Judge
    from medrag.llm import build_client

    base, out = paths(job)
    rows = scored(base)
    texts = {
        r["point_id"]: r["text"]
        for r in pq.read_table(base / "ce_input" / "texts.parquet").to_pylist()
    }
    done = set()
    if out.exists():
        done = {json.loads(line)["qid"] for line in out.read_text().splitlines() if line.strip()}
    rng = random.Random(0)
    qids = sorted(rows)
    rng.shuffle(qids)
    s = load_settings()
    s.llm.providers["nvidia"].requests_per_minute = rpm
    judge = Judge(build_client(s, "nvidia", with_fallback=False))
    with out.open("a", encoding="utf-8") as f:
        for qid in qids[:n]:
            if qid in done:
                continue
            r = rows[qid]
            idx = list(range(1, len(r["point_ids"])))
            pick = idx[:3] + rng.sample(idx[3:], min(3, len(idx) - 3))
            chosen = [0, *pick]
            docs = []
            for i in chosen:
                pid = r["point_ids"][
                    i
                ]  # point ids stand in for PMIDs; text = title + chunk, as the CE saw it
                docs.append((pid, "(in the text)", texts[pid]))
            grades = judge.grade_relevance(r["query"], docs)
            if len(grades) != len(docs):
                print(
                    f"{qid}: judge returned {len(grades)}/{len(docs)} grades; skipped",
                    file=sys.stderr,
                )
                continue
            rec = {
                "qid": qid,
                "query": r["query"],
                "items": [
                    {
                        "point_id": r["point_ids"][i],
                        "positive": i == 0,
                        "rank": r["ranks"][i],
                        "ce": r["scores"][i],
                        "grade": grades[r["point_ids"][i]],
                    }
                    for i in chosen
                ],
                "by": f"judge:{judge.name}/judge_relevance_v1",
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(f"judge calls: {judge.calls}")


def report(job: str) -> dict:
    _, path = paths(job)
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    pos = [it for r in recs for it in r["items"] if it["positive"]]
    neg = [(r, it) for r in recs for it in r["items"] if not it["positive"]]
    out: dict = {"queries": len(recs), "candidates": len(neg)}
    out["positive_grades"] = {g: sum(1 for p in pos if p["grade"] == g) for g in (2, 1, 0)}

    def rate(items):
        n = len(items)
        return {
            "n": n,
            "relevant": round(sum(1 for i in items if i["grade"] >= 1) / n, 3) if n else None,
            "answers": round(sum(1 for i in items if i["grade"] == 2) / n, 3) if n else None,
        }

    by_rank = defaultdict(list)
    for _, it in neg:
        by_rank["1-3" if it["rank"] <= 3 else "4-10" if it["rank"] <= 10 else ">10"].append(it)
    out["by_rank"] = {k: rate(v) for k, v in sorted(by_rank.items())}
    by_ce = defaultdict(list)
    edges = [-99, -4, 0, 4, 8, 99]
    for _, it in neg:
        for a, b in itertools.pairwise(edges):
            if a <= it["ce"] < b:
                by_ce[f"[{a},{b})"].append(it)
    out["by_ce"] = {
        k: rate(by_ce[k]) for k in sorted(by_ce, key=lambda k: float(k[1:].split(",")[0]))
    }
    pos_ce = {r["qid"]: next(i["ce"] for i in r["items"] if i["positive"]) for r in recs}
    rules = {}
    for skip in (0, 3):
        for thr in (None, 8.0, 4.0, 0.0):
            for margin in (None, 0.0, 2.0):
                kept = [
                    it
                    for r, it in neg
                    if it["rank"] > skip
                    and (thr is None or it["ce"] < thr)
                    and (margin is None or it["ce"] < pos_ce[r["qid"]] - margin)
                ]
                rules[f"skip{skip}_thr{thr}_margin{margin}"] = {
                    **rate(kept),
                    "kept_share": round(len(kept) / len(neg), 3) if neg else None,
                }
    out["rules"] = rules
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["label", "report"])
    ap.add_argument("--job", default="full")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--rpm", type=int, default=15)
    a = ap.parse_args()
    if a.action == "label":
        label(a.job, a.n, a.rpm)
    print(json.dumps(report(a.job), indent=1))


if __name__ == "__main__":
    main()
