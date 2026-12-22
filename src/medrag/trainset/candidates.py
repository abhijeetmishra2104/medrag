"""Search the index with every kept synthetic query, once, and keep the ranked lists on disk.

For each query: the dense top ``depth`` (bge-base + Qdrant, the baseline retriever) and the BM25 top
``depth``. From these two lists the later steps read

- the round-trip rank: where the query's own passage lands (dense, and the fused hybrid list);
- hard-negative candidates: the fused hybrid list (weighted, alpha 0.6, the default first stage).

Queries go in fixed shards; a finished shard file is skipped on a re-run, so the job can stop and resume.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema(
    [
        ("qid", pa.string()),
        ("dense_ids", pa.list_(pa.int64())),
        ("dense_scores", pa.list_(pa.float32())),
        ("bm25_ids", pa.list_(pa.int64())),
        ("bm25_scores", pa.list_(pa.float32())),
    ]
)


def search_shard(
    queries: Sequence[str],
    encode: Callable[[Sequence[str]], np.ndarray],
    dense_batch: Callable[[np.ndarray, int], list[list[tuple[int, float]]]],
    bm25_top: Callable[[str, int], list[tuple[int, float]]],
    depth: int,
) -> tuple[list[list[tuple[int, float]]], list[list[tuple[int, float]]]]:
    vectors = encode(queries)
    dense = dense_batch(vectors, depth)
    sparse = [bm25_top(q, depth) for q in queries]
    return dense, sparse


def run(
    rows: Sequence[dict],
    out_dir: Path,
    settings,
    depth: int = 100,
    shard_size: int = 2000,
    progress: Callable[[str], None] = print,
) -> None:
    """``rows`` have ``qid`` and ``query``. Writes ``out_dir/cand-NNNNN.parquet``."""
    from qdrant_client import models as qm

    from medrag.index.retriever import build_dense_retriever
    from medrag.index.sparse import build_sparse_retriever

    out_dir.mkdir(parents=True, exist_ok=True)
    dense = build_dense_retriever(settings)
    sparse = build_sparse_retriever(settings, client=dense.client)
    p = dense.params
    search_params = qm.SearchParams(
        hnsw_ef=max(p.ef, depth),
        quantization=qm.QuantizationSearchParams(rescore=p.rescore, oversampling=p.oversampling),
    )

    def dense_batch(vectors: np.ndarray, k: int) -> list[list[tuple[int, float]]]:
        out = []
        for a in range(0, len(vectors), 64):
            reqs = [
                qm.QueryRequest(query=v.tolist(), limit=k, params=search_params, with_payload=False)
                for v in vectors[a : a + 64]
            ]
            for r in dense.client.query_batch_points(dense.collection, requests=reqs):
                out.append([(int(pt.id), float(pt.score)) for pt in r.points])
        return out

    def encode(qs: Sequence[str]) -> np.ndarray:
        return dense.encoder.encode_queries(list(qs), batch_size=64)

    def bm25_top(q: str, k: int) -> list[tuple[int, float]]:
        return sparse.search_ids(q, k)

    n_shards = (len(rows) + shard_size - 1) // shard_size
    t_all = time.time()
    for si in range(n_shards):
        path = out_dir / f"cand-{si:05d}.parquet"
        if path.exists():
            continue
        t0 = time.time()
        part = rows[si * shard_size : (si + 1) * shard_size]
        d, s = search_shard([r["query"] for r in part], encode, dense_batch, bm25_top, depth)
        table = pa.table(
            {
                "qid": [r["qid"] for r in part],
                "dense_ids": [[i for i, _ in x] for x in d],
                "dense_scores": [[v for _, v in x] for x in d],
                "bm25_ids": [[i for i, _ in x] for x in s],
                "bm25_scores": [[v for _, v in x] for x in s],
            },
            schema=SCHEMA,
        )
        tmp = path.with_suffix(".tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(path)
        progress(
            f"shard {si + 1}/{n_shards}: {len(part)} queries in {time.time() - t0:.0f} s "
            f"({len(part) / (time.time() - t0):.1f}/s)"
        )
    (out_dir / "done.json").write_text(
        json.dumps({"queries": len(rows), "depth": depth, "seconds": round(time.time() - t_all, 1)})
    )


def load(out_dir: Path) -> dict[str, dict]:
    """qid -> the four lists."""
    out = {}
    for f in sorted(out_dir.glob("cand-*.parquet")):
        for r in pq.read_table(f).to_pylist():
            out[r.pop("qid")] = r
    return out
