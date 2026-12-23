"""The Qdrant collection that holds the chunk vectors: schema, bulk loading and statistics.

Layout chosen to fit an 8 GB laptop (see the measured numbers in docs/RESULTS.md):

* original float32 vectors: on disk (``memory=cold``), read only to re-score the best candidates;
* quantised copies (int8 by default, 4x smaller): kept in RAM (``pinned``), used for the graph search;
* HNSW graph: ``cached`` (loaded into RAM, may be evicted under memory pressure);
* payload (title, text, metadata): on disk, with RAM indexes on the fields we filter by.

Cosine distance: Qdrant normalises vectors on insert and then uses the dot product. Our vectors are
already unit length, so cosine and dot product rank identically.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pyarrow.parquet as pq
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from medrag.index.chunk import read_manifest
from medrag.index.embed import vectors_as_numpy
from medrag.logs import get_logger

if TYPE_CHECKING:
    from medrag.config import IndexSettings

log = get_logger(__name__)

# Payload fields stored with each point, and the ones that get an index for fast filtering.
PAYLOAD_FIELDS = (
    "chunk_id",
    "pmid",
    "chunk_index",
    "n_chunks",
    "title",
    "text",
    "journal",
    "year",
    "publication_types",
    "mesh_terms",
    "doi",
    "pmcid",
    "has_erratum",
)
PAYLOAD_INDEXES: dict[str, qm.PayloadSchemaType] = {
    "year": qm.PayloadSchemaType.INTEGER,
    "publication_types": qm.PayloadSchemaType.KEYWORD,
    "pmid": qm.PayloadSchemaType.INTEGER,
    "has_erratum": qm.PayloadSchemaType.BOOL,
}


@dataclass(frozen=True)
class IndexConfig:
    collection: str = "medrag_chunks"
    dim: int = 768
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100
    quantization: str = "scalar"  # none | scalar | binary
    distance: str = "cosine"  # cosine | dot


MEMORY_URL = "memory"


def connect(
    url: str = "http://localhost:6333", timeout: int = 120, index: IndexSettings | None = None
) -> QdrantClient:
    """A Qdrant client, or with ``url`` = ``memory`` the in-memory store built from the chunk and vector
    folders of ``index`` (default: the loaded settings) — see :mod:`medrag.index.memory`."""
    if url == MEMORY_URL:
        from medrag.config import load_settings
        from medrag.index.embed import model_slug
        from medrag.index.memory import shared_store

        s = index or load_settings().index
        store = shared_store(s.chunks_dir, s.vectors_dir / model_slug(s.embed_model))
        return cast(QdrantClient, store)  # duck-typed: the calls the search path makes
    return QdrantClient(url=url, prefer_grpc=True, timeout=timeout)


def _quantization(kind: str) -> qm.QuantizationConfig | None:
    if kind == "none":
        return None
    if kind == "scalar":
        return qm.ScalarQuantization(
            scalar=qm.ScalarQuantizationConfig(
                type=qm.ScalarType.INT8, quantile=0.99, memory=qm.Memory.PINNED
            )
        )
    if kind == "binary":
        return qm.BinaryQuantization(binary=qm.BinaryQuantizationConfig(memory=qm.Memory.PINNED))
    raise ValueError(f"unknown quantization {kind!r}")


def create_collection(client: QdrantClient, cfg: IndexConfig, recreate: bool = False) -> None:
    """Create the collection with the graph switched off (``m=0``) for a fast bulk load."""
    if client.collection_exists(cfg.collection):
        if not recreate:
            raise FileExistsError(f"collection {cfg.collection!r} exists; pass recreate=True")
        client.delete_collection(cfg.collection)
    distance = qm.Distance.COSINE if cfg.distance == "cosine" else qm.Distance.DOT
    client.create_collection(
        cfg.collection,
        vectors_config=qm.VectorParams(size=cfg.dim, distance=distance, memory=qm.Memory.COLD),
        hnsw_config=qm.HnswConfigDiff(
            m=0, ef_construct=cfg.hnsw_ef_construct, memory=qm.Memory.CACHED
        ),
        quantization_config=_quantization(cfg.quantization),
        on_disk_payload=True,
    )
    for name, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(cfg.collection, name, field_schema=schema, wait=True)


def _aligned_batches(
    chunks_dir: Path, vectors_dir: Path, batch_size: int
) -> Iterator[tuple[list[dict], np.ndarray, list[int]]]:
    """Payloads, vectors and point ids, batch by batch. Chunk and vector shards have the same rows."""
    vm = read_manifest(vectors_dir)
    cm = read_manifest(chunks_dir)
    if vm is None or cm is None:
        raise FileNotFoundError("chunk or vector manifest missing")
    if vm["chunks_fingerprint"] != cm["fingerprint"]:
        raise ValueError("vectors were made from different chunks; re-run the embedding job")
    dim = int(vm["dim"])  # type: ignore[call-overload]
    for shard in vm["outputs"]:  # type: ignore[attr-defined]
        rows = int(shard["rows"])
        chunk_file = pq.ParquetFile(chunks_dir / shard["path"])
        vec_file = pq.ParquetFile(vectors_dir / shard["path"])
        done = 0
        for cb, vb in zip(
            chunk_file.iter_batches(batch_size=batch_size, columns=list(PAYLOAD_FIELDS)),
            vec_file.iter_batches(batch_size=batch_size),
            strict=False,
        ):
            take = min(cb.num_rows, rows - done)
            if take <= 0:
                break
            cb, vb = cb.slice(0, take), vb.slice(0, take)
            if cb.column("chunk_id") != vb.column("chunk_id"):
                raise ValueError(f"{shard['path']}: chunk and vector rows are out of step")
            yield cb.to_pylist(), vectors_as_numpy(vb, dim), vb.column("point_id").to_pylist()
            done += take


@dataclass
class LoadResult:
    points: int
    upload_seconds: float
    index_seconds: float


def wait_until_indexed(client: QdrantClient, collection: str, poll_s: float = 2.0) -> None:
    """Block until the optimiser has built the graph (status green, nothing left to index)."""
    while True:
        info = client.get_collection(collection)
        if info.status == qm.CollectionStatus.GREEN:
            return
        time.sleep(poll_s)


def load(
    client: QdrantClient,
    cfg: IndexConfig,
    chunks_dir: Path,
    vectors_dir: Path,
    batch_size: int = 512,
    recreate: bool = False,
) -> LoadResult:
    """Create the collection, upload every chunk with its vector, then build the HNSW graph."""
    create_collection(client, cfg, recreate=recreate)
    start = time.perf_counter()
    points = 0
    for payloads, vecs, ids in _aligned_batches(chunks_dir, vectors_dir, batch_size):
        client.upsert(
            cfg.collection,
            points=qm.Batch(ids=list(ids), vectors=vecs.tolist(), payloads=payloads),
            wait=True,  # back-pressure: never queue more than one batch inside Qdrant
        )
        points += len(ids)
        if points % 50_000 < batch_size:
            log.info("index.upload", extra={"fields": {"points": points}})
    wait_until_indexed(client, cfg.collection)
    upload_s = time.perf_counter() - start

    # Now switch the graph on; Qdrant builds it in the background.
    start = time.perf_counter()
    client.update_collection(
        cfg.collection,
        hnsw_config=qm.HnswConfigDiff(m=cfg.hnsw_m, ef_construct=cfg.hnsw_ef_construct),
    )
    time.sleep(1.0)
    wait_until_indexed(client, cfg.collection)
    index_s = time.perf_counter() - start
    count = client.count(cfg.collection, exact=True).count
    if count != points:
        raise RuntimeError(f"uploaded {points} points but the collection holds {count}")
    log.info(
        "index.done",
        extra={
            "fields": {
                "points": points,
                "upload_s": round(upload_s, 1),
                "index_s": round(index_s, 1),
            }
        },
    )
    return LoadResult(points, upload_s, index_s)


def describe(client: QdrantClient, collection: str) -> dict[str, object]:
    """Point count, indexed count, status and the main settings, for printing."""
    info = client.get_collection(collection)
    params = info.config.params
    vec = params.vectors
    assert isinstance(vec, qm.VectorParams)
    return {
        "points": info.points_count,
        "indexed_vectors": info.indexed_vectors_count,
        "segments": info.segments_count,
        "status": str(info.status),
        "distance": str(vec.distance),
        "dim": vec.size,
        "hnsw_m": info.config.hnsw_config.m,
        "hnsw_ef_construct": info.config.hnsw_config.ef_construct,
        "quantization": type(info.config.quantization_config).__name__
        if info.config.quantization_config
        else "none",
    }
