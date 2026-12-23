"""Where does retrieval time go? Times each step of the configured hybrid + rerank retriever, one question at
a time: query embedding, dense search in Qdrant, BM25, fusion + chunk fetch, and cross-encoder reranking.

    uv run python scripts/profile_retrieval.py --n 20 --device cpu --out artifacts/profile_cpu.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from medrag.config import load_settings
from medrag.index.hybrid import build_retriever
from medrag.index.sparse import fetch_chunks
from medrag.rerank.reranker import rerank


def golden_questions(path: Path, n: int, skip: int) -> list[str]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    qs = [r["question"] for r in rows if r.get("status", "accepted") != "rejected"]
    return qs[skip : skip + n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument(
        "--skip", type=int, default=200, help="Start here in the golden file (avoid cached work)."
    )
    ap.add_argument("--device", default=None, help="cpu or mps; default as configured.")
    ap.add_argument("--golden", type=Path, default=Path("eval/golden/golden_v1.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/profile_retrieval.json"))
    args = ap.parse_args()

    s = load_settings()
    if args.device:
        s.index.query_device = args.device
        s.retrieval.rerank.device = args.device
    r = build_retriever(s, args.device)  # RerankingRetriever(HybridRetriever(dense, sparse))
    hybrid, reranker, depth = r.base, r.reranker, r.depth
    dense, sparse = hybrid.dense, hybrid.sparse
    hybrid.search("warm up the models", 10)
    rerank("warm up the models", hybrid.search("warm up", depth), reranker, depth)

    steps: dict[str, list[float]] = {
        k: [] for k in ["embed", "dense_search", "bm25", "fuse_fetch", "rerank", "total"]
    }
    p = hybrid.params
    for q in golden_questions(args.golden, args.n, args.skip):
        t0 = time.perf_counter()
        vec = dense.encoder.encode_queries([q])[0]
        t1 = time.perf_counter()
        dh = [
            (int(h.chunk_id), h.score)
            for h in dense.search_vector(vec, p.dense_depth, with_payload=False)
        ]
        t2 = time.perf_counter()
        sh = sparse.search_ids(q, p.sparse_depth)
        t3 = time.perf_counter()
        fused = hybrid.fuse(dh, sh)[:depth]
        chunks = fetch_chunks(hybrid.client, hybrid.collection, fused)
        t4 = time.perf_counter()
        rerank(q, chunks, reranker, depth)
        t5 = time.perf_counter()
        for k, v in zip(steps, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0], strict=True):
            steps[k].append(v * 1000)
    out = {
        "device": args.device or "configured",
        "n": args.n,
        "rerank_depth": depth,
        "steps_ms": {
            k: {
                "mean": round(float(np.mean(v)), 1),
                "p50": round(float(np.percentile(v, 50)), 1),
                "p95": round(float(np.percentile(v, 95)), 1),
            }
            for k, v in steps.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
