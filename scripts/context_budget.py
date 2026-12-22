"""How much relevant evidence do the first N passages hold? Recall of relevant papers at N = 4, 6, 8, 10.

    uv run python scripts/context_budget.py <config> [<config> ...] [--split test]

Reads each config's latest complete run folder (search results only, no LLM calls), re-scored on the current
labels. Paired bootstrap for recall@10 minus recall@6: the evidence the answer step misses at 6 passages.
"""

from __future__ import annotations

import argparse
import statistics

from medrag.eval.ablation import latest_run
from medrag.eval.golden import load_qrels
from medrag.eval.metrics import recall_at_k
from medrag.eval.runner import EvalConfig
from medrag.eval.stats import paired_bootstrap

KS = (4, 6, 8, 10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    print(
        f"{'config':26s} {'n':>4s} " + " ".join(f"R@{k:<4d}" for k in KS) + "  R@10 - R@6 (paired)"
    )
    for name in a.configs:
        cfg = EvalConfig.load(name)
        qrels = load_qrels(cfg.qrels)
        run_dir, records = latest_run(cfg, a.split)
        vals: dict[int, list[float]] = {k: [] for k in KS}
        for r in records:
            g = qrels.get(r["id"], {})
            if r.get("expected") == "answer" and any(v > 0 for v in g.values()):
                for k in KS:
                    vals[k].append(recall_at_k(r["ranked"], g, k))
        c = paired_bootstrap(vals[6], vals[10])
        print(
            f"{name:26s} {len(vals[6]):4d} "
            + " ".join(f"{statistics.mean(vals[k]):.3f} " for k in KS)
            + f"  {c.diff.mean:+.3f} [{c.diff.low:+.3f}, {c.diff.high:+.3f}] p {c.p_value:.4f}"
            + f"  more at 10: {c.wins} questions  ({run_dir.name})"
        )


if __name__ == "__main__":
    main()
