"""Paired comparison of two sweep settings on the dev split (per-question metric differences).

uv run python scripts/sweep_compare.py SETTING_A SETTING_B [--metric ndcg@10]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import retrieval_sweep as rs

from medrag.eval.golden import load_golden, load_qrels
from medrag.eval.metrics import retrieval_scores
from medrag.eval.stats import paired_bootstrap


def per_question(ranks, name: str, items, qrels, metric: str) -> list[float]:
    return [retrieval_scores(ranks[name][i.id], qrels[i.id])[metric] for i in items]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", nargs="+")
    ap.add_argument("--metric", default="ndcg@10")
    args = ap.parse_args()
    ranks = rs.methods(rs.load_cands())
    qrels = load_qrels(rs.QRELS)
    items = [
        i
        for i in load_golden(rs.GOLDEN)
        if i.split == "dev" and i.answerable and any(g > 0 for g in qrels.get(i.id, {}).values())
    ]
    base = per_question(ranks, args.a, items, qrels, args.metric)
    for b in args.b:
        other = per_question(ranks, b, items, qrels, args.metric)
        c = paired_bootstrap(base, other)
        print(
            f"{b} vs {args.a} [{args.metric}, n={c.n}]: {c.mean_a:.4f} -> {c.mean_b:.4f}, "
            f"{c.diff.mean:+.4f} [{c.diff.low:+.4f}, {c.diff.high:+.4f}] p={c.p_value:.3f}  "
            f"better {c.wins} / worse {c.losses}"
        )


if __name__ == "__main__":
    main()
