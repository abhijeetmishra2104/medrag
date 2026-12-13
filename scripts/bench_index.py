"""Benchmark the dense index: ANN recall against exact search, query latency, RAM and disk.

Step 1 makes a fixed query set and its exact answers (no Qdrant involved):

    uv run python scripts/bench_index.py truth [--n 500]

It samples ``n`` random paper titles (seed 13), embeds them as queries with the configured model, and
finds the exact 10 nearest chunk vectors by brute force in numpy (dot product of unit vectors = cosine),
streaming the vector shards. Saved to ``data/bench/``.

Step 2 measures one Qdrant collection over several values of the search parameter ``ef``:

    uv run python scripts/bench_index.py sweep --collection medrag_chunks --label "m16 efc100 int8"

Recall@10 here means: of the 10 chunks exact search returns, how many the approximate (HNSW) search also
returns, averaged over queries. It measures the index, not whether the chunks are relevant.
Latency is one query at a time over gRPC, vector search only (the query is already embedded), with and
without fetching payloads. RAM is ``docker stats`` for the Qdrant container; disk is ``du`` of the
collection folder inside the container.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from medrag.config import load_settings
from medrag.index.chunk import read_manifest
from medrag.index.embed import model_slug, read_vectors, vectors_as_numpy
from medrag.index.retriever import DenseRetriever, SearchParams
from medrag.index.store import connect

OUT = Path("data/bench")
CONTAINER = "medrag-qdrant"


def make_truth(n: int, k: int = 100) -> None:
    from medrag.index.embed import Embedder

    s = load_settings().index
    vec_dir = s.vectors_dir / model_slug(s.embed_model)
    vm = read_manifest(vec_dir)
    assert vm is not None and vm["complete"], "need the full vector set"
    dim = int(vm["dim"])  # type: ignore[call-overload]

    # Sample titles from chunk 0 of random papers.
    rng = random.Random(13)
    titles: list[str] = []
    cm = read_manifest(s.chunks_dir)
    assert cm is not None
    total = int(cm["chunks"])  # type: ignore[call-overload]
    wanted = set(rng.sample(range(total), n * 2))
    row = 0
    for shard in cm["outputs"]:  # type: ignore[union-attr]
        t = pq.read_table(s.chunks_dir / shard["path"], columns=["title", "chunk_index"])
        for title, idx in zip(t["title"].to_pylist(), t["chunk_index"].to_pylist(), strict=True):
            if row in wanted and idx == 0 and title not in titles:
                titles.append(title)
            row += 1
    rng.shuffle(titles)
    titles = titles[:n]

    enc = Embedder(s.embed_model, s.device, s.query_prefix, s.max_tokens)
    q = enc.encode_queries(titles)
    del enc

    best_s = np.full((n, k), -np.inf, dtype=np.float32)
    best_i = np.zeros((n, k), dtype=np.int64)
    t0 = time.perf_counter()
    for batch in read_vectors(vec_dir, batch_size=25_000):
        v = vectors_as_numpy(batch, dim)
        ids = np.asarray(batch.column("point_id").to_pylist(), dtype=np.int64)
        scores = q @ v.T
        s_all = np.concatenate([best_s, scores], axis=1)
        i_all = np.concatenate([best_i, np.broadcast_to(ids, scores.shape)], axis=1)
        top = np.argpartition(-s_all, k, axis=1)[:, :k]
        best_s = np.take_along_axis(s_all, top, axis=1)
        best_i = np.take_along_axis(i_all, top, axis=1)
    order = np.argsort(-best_s, axis=1)
    best_s = np.take_along_axis(best_s, order, axis=1)
    best_i = np.take_along_axis(best_i, order, axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "queries.npy", q)
    np.save(OUT / "truth_ids.npy", best_i)
    np.save(OUT / "truth_scores.npy", best_s)
    (OUT / "queries.json").write_text(json.dumps(titles, indent=1))
    print(
        f"{n} queries, exact top-{k} over {vm['vectors']:,} vectors in {time.perf_counter() - t0:.1f}s"
    )


def _docker(*args: str) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True).stdout.strip()


def resources(collection: str) -> dict[str, str]:
    mem = _docker("stats", "--no-stream", "--format", "{{.MemUsage}}", CONTAINER)
    du = _docker("exec", CONTAINER, "du", "-sm", f"/qdrant/storage/collections/{collection}")
    return {"ram": mem.split("/")[0].strip(), "disk_mb": du.split()[0] if du else "?"}


def sweep(collection: str, label: str, efs: list[int], modes: list[str], k: int = 10) -> None:
    s = load_settings().index
    q = np.load(OUT / "queries.npy")
    truth = np.load(OUT / "truth_ids.npy")[:, :k]
    r = DenseRetriever(connect(s.qdrant_url), collection, encoder=None)  # type: ignore[arg-type]
    for v in q[:20]:  # warm up caches
        r.search_vector(v, k, params=SearchParams(ef=64), with_payload=False)

    rows = []
    for mode in modes:
        rescore, oversampling, ignore = {
            "rescore": (True, 2.0, False),
            "rescore-x1": (True, 1.0, False),
            "rescore-x4": (True, 4.0, False),
            "no-rescore": (False, 1.0, False),
            "full": (False, 1.0, True),
        }[mode]
        for ef in efs:
            p = SearchParams(
                ef=ef, rescore=rescore, oversampling=oversampling, ignore_quantization=ignore
            )
            hits, lat = [], []
            for v in q:
                t0 = time.perf_counter()
                res = r.search_vector(v, k, params=p, with_payload=False)
                lat.append(time.perf_counter() - t0)
                hits.append([int(h.chunk_id) for h in res])
            recall = float(
                np.mean([len(set(h) & set(t)) / k for h, t in zip(hits, truth, strict=True)])
            )
            lat_ms = np.array(lat) * 1000
            row = {
                "label": label,
                "mode": mode,
                "ef": ef,
                "recall@10": round(recall, 4),
                "p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
                "p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
            }
            rows.append(row)
            print(row, flush=True)

    # Latency with payload (what `medrag search` fetches), at the configured setting.
    lat = []
    p = SearchParams(ef=s.search_ef, rescore=s.rescore, oversampling=s.oversampling)
    for v in q:
        t0 = time.perf_counter()
        r.search_vector(v, k, params=p, with_payload=True)
        lat.append(time.perf_counter() - t0)
    lat_ms = np.array(lat) * 1000
    res = resources(collection)
    extra = {
        "with_payload_ef": s.search_ef,
        "with_payload_p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
        "with_payload_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
        **res,
    }
    print(extra)
    OUT.mkdir(exist_ok=True)
    with (OUT / "sweeps.jsonl").open("a") as f:
        f.write(
            json.dumps({"label": label, "collection": collection, "rows": rows, **extra}) + "\n"
        )


def end_to_end(device: str, n: int = 200, k: int = 10) -> None:
    """Full `medrag search` path: embed the query text on ``device``, then search with payload."""
    from medrag.index.retriever import build_dense_retriever

    titles = json.loads((OUT / "queries.json").read_text())[:n]
    r = build_dense_retriever(load_settings(), device)
    for t in titles[:10]:  # warm-up (model kernels, caches)
        r.search(t, k)
    enc, total = [], []
    for t in titles:
        t0 = time.perf_counter()
        v = r.encoder.encode_queries([t])[0]
        t1 = time.perf_counter()
        r.search_vector(v, k)
        t2 = time.perf_counter()
        enc.append((t1 - t0) * 1000)
        total.append((t2 - t0) * 1000)
    for name, xs in (("encode", enc), ("encode+search", total)):
        a = np.array(xs)
        print(
            f"{device} {name}: p50 {np.percentile(a, 50):.1f} ms, p95 {np.percentile(a, 95):.1f} ms "
            f"({len(a)} queries)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("truth")
    t.add_argument("--n", type=int, default=500)
    w = sub.add_parser("sweep")
    w.add_argument("--collection", required=True)
    w.add_argument("--label", required=True)
    w.add_argument("--ef", default="16,32,64,128,256")
    w.add_argument(
        "--modes",
        default="rescore,no-rescore",
        help="rescore,rescore-x1,rescore-x4,no-rescore,full",
    )
    e = sub.add_parser("e2e")
    e.add_argument("--device", default="cpu")
    e.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    if args.cmd == "e2e":
        end_to_end(args.device, args.n)
    elif args.cmd == "truth":
        make_truth(args.n)
    else:
        sweep(
            args.collection, args.label, [int(x) for x in args.ef.split(",")], args.modes.split(",")
        )


if __name__ == "__main__":
    main()
