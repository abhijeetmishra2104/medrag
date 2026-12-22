"""Manual quality audit of training pairs: draw a fixed sample, then summarise the reviewer's labels.

    uv run python scripts/audit_training_pairs.py sample [--n 100]   # -> final/audit_sample.jsonl
    uv run python scripts/audit_training_pairs.py report LABELS.jsonl

Each label line: {"qid": ..., "verdict": "good" | "borderline" | "bad", "problems": [...], "note": "...",
"by": "<who>"}. A pair is **good** when the passage answers the query and the query reads like a real search
by someone who has not seen the passage. The sample is stratified by query style (equal thirds) and drawn
with a fixed seed from both splits.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "data" / "trainset" / "final"
PROBLEMS = (
    "not_answered",  # the passage does not answer the query
    "vague",  # too general: many papers would answer it equally well
    "copies_passage",  # mostly the passage's own words
    "wrong_fact",  # the query states something the passage contradicts
    "not_a_search",  # refers to "the study" etc., or is not something a person would search
    "odd_language",  # broken English, odd terms
)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def sample(n: int, seed: int = 0) -> None:
    rows = []
    for split in ("train", "validation"):
        rows += pq.read_table(
            FINAL / f"{split}.parquet", columns=["qid", "style", "query", "positive"]
        ).to_pylist()
    rng = random.Random(seed)
    by_style: dict[str, list[dict]] = {}
    for r in rows:
        by_style.setdefault(r["style"], []).append(r)
    styles = sorted(by_style)
    picked = []
    for i, s in enumerate(styles):
        k = n // len(styles) + (1 if i < n % len(styles) else 0)
        picked += rng.sample(by_style[s], k)
    rng.shuffle(picked)
    out = FINAL / "audit_sample.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(picked)} pairs -> {out}")


def report(labels: Path) -> dict:
    recs = [json.loads(line) for line in labels.read_text().splitlines() if line.strip()]
    styles = {
        json.loads(line)["qid"]: json.loads(line)["style"]
        for line in (FINAL / "audit_sample.jsonl").read_text().splitlines()
    }
    n = len(recs)
    v = Counter(r["verdict"] for r in recs)
    out = {
        "n": n,
        "by": sorted({r.get("by", "") for r in recs}),
        "verdicts": dict(v),
        "good_share": round(v["good"] / n, 3) if n else None,
        "good_ci95": wilson(v["good"], n),
        "good_or_borderline_share": round((v["good"] + v["borderline"]) / n, 3) if n else None,
        "problems": dict(Counter(p for r in recs for p in r.get("problems", []))),
        "by_style": {},
    }
    for s in sorted(set(styles.values())):
        sub = [r for r in recs if styles.get(r["qid"]) == s]
        g = sum(1 for r in sub if r["verdict"] == "good")
        out["by_style"][s] = {"n": len(sub), "good": g, "good_share": round(g / len(sub), 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("action", choices=["sample", "report"])
    ap.add_argument("labels", nargs="?", type=Path)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    if a.action == "sample":
        sample(a.n)
    else:
        print(json.dumps(report(a.labels), indent=1))


if __name__ == "__main__":
    main()
