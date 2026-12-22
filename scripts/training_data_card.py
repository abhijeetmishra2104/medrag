"""Write the measured sections of docs/TRAINING_DATA_CARD.md from the files the build produced.

    uv run python scripts/training_data_card.py [--job full] > /tmp/card_tables.md

Prints Markdown tables (counts at each stage, rejection rates, coverage, round trip, false negatives, audit,
examples). The card's prose is written by hand around them; every number comes from this script.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "trainset"
sys.path.insert(0, str(ROOT / "scripts"))


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "n/a"


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="full")
    ap.add_argument("--audit", type=Path, default=T / "final" / "audit_labels.jsonl")
    a = ap.parse_args()
    job = T / a.job
    sample = json.loads((T / "sample_report.json").read_text())

    queries = pq.read_table(job / "queries.parquet").to_pylist()
    rt = pq.read_table(job / "roundtrip.parquet").to_pylist()
    stats = json.loads((T / "final" / "stats.json").read_text())
    gen_reports = [
        json.loads(p.read_text()) for p in sorted((T / "generated" / a.job).glob("report*.json"))
    ]
    passages_done = len({q["chunk_id"] for q in queries})
    print("## Counts at each stage\n")
    n_q = len(queries)
    reasons = Counter(q["reason"] or "kept" for q in queries)
    kept_rules = reasons["kept"]
    kept_rt = stats["queries_after_roundtrip"]
    rows = stats["rows"]
    final = rows.get("train", 0) + rows.get("validation", 0)
    print(
        table(
            ["Stage", "Count", "Kept from previous"],
            [
                ["Papers in the corpus", f"{sample['papers_in_corpus']:,}", ""],
                [
                    "Held out (evaluation, benchmarks, near-duplicates, prompt example)",
                    f"{sample['skipped']['held_out']:,}",
                    "",
                ],
                ["Passages sampled (one per paper, stratified)", f"{sample['sampled']:,}", ""],
                [
                    "Passages with generated queries",
                    f"{passages_done:,}",
                    pct(passages_done, sample["sampled"]),
                ],
                ["Queries generated (3 styles per passage)", f"{n_q:,}", ""],
                ["Queries passing the rule checks", f"{kept_rules:,}", pct(kept_rules, n_q)],
                [
                    "Queries passing the round trip (own paper in hybrid top 20)",
                    f"{kept_rt:,}",
                    pct(kept_rt, kept_rules),
                ],
                [
                    "Queries with at least one hard negative, written",
                    f"{final:,}",
                    pct(final, kept_rt),
                ],
                ["  train", f"{rows.get('train', 0):,}", ""],
                ["  validation", f"{rows.get('validation', 0):,}", ""],
            ],
        )
    )
    print("\n## Rule-check rejections (share of all generated queries)\n")
    styles = ["keyword", "question", "clinical"]
    by = Counter((q["style"], q["reason"] or "kept") for q in queries)
    per_style = Counter(q["style"] for q in queries)
    order = [r for r, _ in reasons.most_common() if r != "kept"]
    print(
        table(
            ["Reason", "All", *styles],
            [
                [r, f"{reasons[r]:,} ({pct(reasons[r], n_q)})"]
                + [f"{by[(s, r)]:,} ({pct(by[(s, r)], per_style[s])})" for s in styles]
                for r in order
            ]
            + [
                ["kept", f"{kept_rules:,} ({pct(kept_rules, n_q)})"]
                + [f"{by[(s, 'kept')]:,} ({pct(by[(s, 'kept')], per_style[s])})" for s in styles]
            ],
        )
    )
    print("\n## Round trip: where the query's own paper lands (queries that passed the rules)\n")
    rows_rt = []
    for col, name in (("dense_paper_rank", "dense (bge-base)"), ("hybrid_paper_rank", "hybrid (default)"),
                      ("bm25_rank", "BM25 (own chunk)")):  # fmt: skip
        rows_rt.append(
            [name]
            + [
                pct(sum(1 for r in rt if r[col] is not None and r[col] <= k), len(rt))
                for k in (1, 5, 20, 100)
            ]
        )
    print(table(["List", "@1", "@5", "@20", "@100"], rows_rt))
    st = Counter(r["style"] for r in rt)
    ok = Counter(
        r["style"]
        for r in rt
        if r["hybrid_paper_rank"] is not None and r["hybrid_paper_rank"] <= 20
    )
    print(
        "\nKept by the round trip per style: "
        + ", ".join(f"{s} {pct(ok[s], st[s])}" for s in styles)
    )
    print("\n## Coverage: sample vs corpus\n")
    cs, ss = sample["corpus_share"], sample["sample_share"]
    print(
        table(
            ["Publication-type group", "Corpus", "Sample"],
            [
                [k, f"{100 * v:.2f}%", f"{100 * ss['ptype'].get(k, 0):.2f}%"]
                for k, v in cs["ptype"].items()
            ],
        )
    )
    print()
    print(
        table(
            ["Year band", "Corpus", "Sample"],
            [
                [k, f"{100 * v:.2f}%", f"{100 * ss['year'].get(k, 0):.2f}%"]
                for k, v in cs["year"].items()
            ],
        )
    )
    print()
    names = sample["topic_names"]
    print(table(["Topic (k-means, named by typical MeSH terms)", "Corpus", "Sample"],
                [[names[k], f"{100 * v:.2f}%", f"{100 * ss['topic'].get(k, 0):.2f}%"]
                 for k, v in cs["topic"].items()]))  # fmt: skip
    print("\n## Hard negatives\n")
    print("Final rule: " + json.dumps(stats["rule"]) + "\n")
    print(
        table(
            ["Candidates dropped", "Count"],
            [[k, f"{v:,}"] for k, v in stats["candidate_drops"].items()],
        )
    )
    npq = Counter({int(k): v for k, v in stats["negatives_per_query"].items()})
    print(
        "\nNegatives per query: " + ", ".join(f"{k}: {npq[k]:,}" for k in sorted(npq, reverse=True))
    )
    for name in ("judged_negatives.jsonl",):
        path = job / name
        if path.exists():
            import judge_negatives as jn

            rep = jn.report(a.job)
            print(f"\nJudge sample ({rep['queries']} queries, {rep['candidates']} candidates):")
            print(f"positives graded 2/1/0: {rep['positive_grades']}")
            print(
                table(
                    ["Rule", "Candidates kept", "Judged relevant (>= 1)", "Judged answering (2)"],
                    [
                        [k, v["kept_share"], v["relevant"], v["answers"]]
                        for k, v in rep["rules"].items()
                    ],
                )
            )
    print("\n## GPU time\n")
    secs = sum(r.get("seconds", 0) for r in gen_reports)
    print(
        f"Query generation: {secs / 3600:.2f} GPU hours over {len(gen_reports)} worker report(s): "
        + ", ".join(f"{r.get('backend')} on {r.get('gpu')}" for r in gen_reports)
    )
    ce = job / "ce_scores" / "report.json"
    if ce.exists():
        r = json.loads(ce.read_text())
        print(
            f"Cross-encoder scoring: {r['seconds'] / 3600:.2f} GPU hours on {r['gpu']} (fp16: {r['half']})"
        )
    if a.audit.exists():
        import audit_training_pairs as au

        print("\n## Manual audit\n")
        print(json.dumps(au.report(a.audit), indent=1))
    print("\n## Examples\n")
    rng = random.Random(1)
    for reason in [*order, "kept"]:
        pool = [q for q in queries if (q["reason"] or "kept") == reason]
        for q in rng.sample(pool, min(2, len(pool))):
            print(f"- **{reason}** ({q['style']}): {q['query']}")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    print(f"\n(tables generated at commit {commit.stdout.strip()})")


if __name__ == "__main__":
    main()
