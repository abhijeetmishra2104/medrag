# ruff: noqa: E501  (report lines)
"""Measure question filters (study type read from the question): off vs hard vs soft, on the hybrid search.

    uv run python scripts/filter_eval.py search      # run the three modes, save rankings
    uv run python scripts/filter_eval.py pool        # judge unlabelled papers in any mode's top 10
    uv run python scripts/filter_eval.py report      # tables

Two question sets:
- ``eval/filters/filter_questions_v1.jsonl``: 24 handwritten questions that ask for a study type. Relevance
  labels for them live in their own file (``eval/filters/qrels_filters_v1.jsonl``), judged like the golden set.
- The golden questions on which the rules fire (they name the source paper's design). Here a hard filter can
  remove the right paper, which is the failure mode worth measuring.

Metrics: nDCG@10 (graded relevance, as everywhere else) and type match@10 (share of the top 10 papers whose
publication types include a requested one). Paired bootstrap against "off".
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from medrag.eval.golden import (
    GoldenItem,
    append_labels,
    load_golden,
    load_labels,
    load_qrels,
    to_qrels,
)
from medrag.eval.metrics import dedupe, ndcg_at_k
from medrag.eval.stats import paired_bootstrap
from medrag.query.filters import extract

QUESTIONS = Path("eval/filters/filter_questions_v1.jsonl")
QRELS = Path("eval/filters/qrels_filters_v1.jsonl")
GOLDEN = Path("eval/golden/golden_v1.jsonl")
GOLDEN_QRELS = Path("eval/golden/qrels_v1.jsonl")
OUT = Path("artifacts/s07/filters_rankings.json")
MODES = ("off", "hard", "soft")
BOOST = 5


def items() -> tuple[list[GoldenItem], list[GoldenItem]]:
    hand = [
        GoldenItem(r["id"], r["question"], "", "synthesis", "answer", [], split="dev")
        for r in map(json.loads, QUESTIONS.read_text().splitlines())
    ]
    gold = [g for g in load_golden(GOLDEN) if g.answerable and not extract(g.question).empty]
    return hand, gold


def search() -> None:
    from medrag.config import load_settings
    from medrag.index.hybrid import build_retriever
    from medrag.query.filters import MetadataRetriever

    s = load_settings()
    s.retrieval.kind = "hybrid"
    s.retrieval.hybrid.method, s.retrieval.hybrid.alpha = "weighted", 0.6
    base = build_retriever(s)
    hand, gold = items()
    out: dict[str, dict] = {}
    for mode in MODES:
        r = MetadataRetriever(base, mode, boost=BOOST, depth=50)
        for it in hand + gold:
            chunks = r.search(it.question, 50)
            types: dict[int, list[str]] = {}
            for c in chunks:
                types.setdefault(c.pmid, list(c.metadata.get("publication_types") or []))
            ranked = [int(p) for p in dedupe(c.pmid for c in chunks)][:20]
            out.setdefault(it.id, {})[mode] = {
                "ranked": ranked,
                "types": {str(p): types[p] for p in ranked},
            }
        print(mode, "done", flush=True)
    OUT.write_text(json.dumps(out))


def pool() -> None:
    from medrag.config import load_settings
    from medrag.eval.judge import Judge
    from medrag.eval.pool import label_missing
    from medrag.llm import build_client

    ranks = json.loads(OUT.read_text())
    hand, gold = items()
    s = load_settings()
    s.llm.providers["nvidia"].requests_per_minute = 15
    judge = Judge(build_client(s, "nvidia", with_fallback=False))
    for group, path in ((hand, QRELS), (gold, GOLDEN_QRELS)):
        qrels = load_qrels(path)
        todo = {}
        for it in group:
            have = qrels.get(it.id, {})
            new = sorted(
                {p for m in MODES for p in ranks[it.id][m]["ranked"][:10] if p not in have}
            )
            if new:
                todo[it.id] = new
        print(f"{path}: {sum(map(len, todo.values()))} papers to judge", flush=True)
        _, stats = label_missing(
            [i for i in group if i.id in todo], todo, to_qrels(load_labels(path)), judge,
            Path("data/corpus"), on_labels=lambda labels, p=path: append_labels(labels, p),
        )  # fmt: skip
        print(stats, flush=True)


def report() -> None:
    ranks = json.loads(OUT.read_text())
    hand, gold = items()
    for name, group, path in (
        ("handwritten study-type questions", hand, QRELS),
        ("golden questions where the rules fire", gold, GOLDEN_QRELS),
    ):
        qrels = load_qrels(path)
        wanted = {it.id: set(extract(it.question).publication_types) for it in group}
        vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        lost: dict[str, int] = defaultdict(int)
        for it in group:
            g = qrels.get(it.id, {})
            for m in MODES:
                r = ranks[it.id][m]
                top = r["ranked"][:10]
                vals[m]["ndcg@10"].append(ndcg_at_k(top, g, 10))
                vals[m]["judged@10"].append(sum(p in g for p in top) / max(len(top), 1))
                vals[m]["type@10"].append(
                    sum(bool(set(r["types"][str(p)]) & wanted[it.id]) for p in top)
                    / max(len(top), 1)
                )
                if it.source_pmids and not set(it.source_pmids) & set(top):
                    lost[m] += 1
        print(f"\n{name} (n={len(group)})")
        print(
            f"{'mode':6s} {'nDCG@10':>8s} {'type@10':>8s} {'judged':>7s}  nDCG vs off (paired)        type@10 vs off"
            + ("   source paper not in top 10" if gold is group else "")
        )
        for m in MODES:
            line = f"{m:6s} {statistics.mean(vals[m]['ndcg@10']):8.3f} {statistics.mean(vals[m]['type@10']):8.3f} {statistics.mean(vals[m]['judged@10']):7.3f}"
            if m != "off":
                for k in ("ndcg@10", "type@10"):
                    c = paired_bootstrap(vals["off"][k], vals[m][k])
                    line += f"  {c.diff.mean:+.3f} [{c.diff.low:+.3f}, {c.diff.high:+.3f}] p {c.p_value:.3f}"
            if gold is group:
                line += f"   {lost[m]}"
            print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["search", "pool", "report"])
    {"search": search, "pool": pool, "report": report}[ap.parse_args().step]()
