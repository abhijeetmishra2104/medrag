"""Search latency per retriever on this laptop: dense, BM25, and hybrid (both + fusion + text fetch).

    uv run python scripts/retrieval_latency.py [--rounds 3] [--k 10]

Every golden question is searched ``rounds`` times per retriever after one warm-up pass; reported times are
wall-clock per query, including query encoding (dense) and fetching chunk text from Qdrant (all ``search``
calls return text). Settings come from ``configs/default.yaml`` (``retrieval``).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from medrag.config import load_settings
from medrag.eval.golden import load_golden
from medrag.index.hybrid import HybridParams, HybridRetriever
from medrag.index.retriever import build_dense_retriever
from medrag.index.sparse import build_sparse_retriever


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("artifacts/s06/latency.json"))
    a = ap.parse_args()
    settings = load_settings()
    h = settings.retrieval.hybrid
    dense = build_dense_retriever(settings)
    sparse = build_sparse_retriever(settings, client=dense.client)
    hybrid = HybridRetriever(
        dense,
        sparse,
        HybridParams(h.method, h.dense_depth, h.sparse_depth, h.rrf_c, h.alpha),
        dense.client,
        settings.index.collection,
    )
    questions = [i.question for i in load_golden(Path("eval/golden/golden_v1.jsonl"))]
    out = {}
    for name, r in {"dense": dense, "bm25": sparse, "hybrid": hybrid}.items():
        for q in questions:  # warm-up: model weights, memory-mapped index pages, Qdrant caches
            r.search(q, a.k)
        times = []
        for _ in range(a.rounds):
            for q in questions:
                t0 = time.perf_counter()
                r.search(q, a.k)
                times.append(1000 * (time.perf_counter() - t0))
        out[name] = {
            "queries": len(times),
            "p50_ms": round(statistics.median(times), 1),
            "p95_ms": round(pct(times, 0.95), 1),
            "max_ms": round(max(times), 1),
        }
        print(name, out[name], flush=True)
    out["settings"] = {
        "k": a.k,
        "sparse": settings.retrieval.sparse.model_dump(mode="json"),
        "hybrid": h.model_dump(),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
