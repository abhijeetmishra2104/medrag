"""The in-memory store answers like Qdrant (its local mode) for the calls the search path makes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from medrag.config import IndexSettings
from medrag.index.memory import PAYLOAD_COLUMNS, MemoryStore, shared_store
from medrag.index.retriever import SearchFilter
from medrag.index.store import connect

DIM = 16
N = 300
TYPES = ["Review", "Randomized Controlled Trial", "Meta-Analysis", "Journal Article"]


def _rows(rng: np.random.Generator) -> list[dict]:
    rows = []
    for i in range(N):
        pmid = 40_000_000 + i // 2
        rows.append(
            {
                "chunk_id": f"{pmid}-{i % 2}",
                "point_id": pmid * 1000 + i % 2,
                "pmid": pmid,
                "chunk_index": i % 2,
                "n_chunks": 2,
                "title": f"title {i}",
                "text": f"text {i}",
                "journal": None if i % 7 == 0 else "J",
                "year": None if i % 11 == 0 else int(2020 + i % 6),
                "publication_types": list(rng.choice(TYPES, size=1 + i % 2, replace=False)),
                "mesh_terms": [],
                "doi": None,
                "pmcid": None,
                "has_erratum": bool(i % 13 == 0),
            }
        )
    return rows


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, list[dict], np.ndarray]:
    rng = np.random.default_rng(0)
    root = tmp_path_factory.mktemp("store")
    chunks, vectors = root / "chunks", root / "vectors" / "model"
    chunks.mkdir()
    vectors.mkdir(parents=True)
    rows = _rows(rng)
    vecs = rng.normal(size=(N, DIM)).astype(np.float32)
    half = N // 2
    outputs = []
    for n, (a, b) in enumerate([(0, half), (half, N)]):
        path = f"part-{n:05d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows[a:b]), chunks / path)
        pq.write_table(
            pa.table(
                {
                    "chunk_id": [r["chunk_id"] for r in rows[a:b]],
                    "point_id": [r["point_id"] for r in rows[a:b]],
                    "vector": pa.FixedSizeListArray.from_arrays(pa.array(vecs[a:b].ravel()), DIM),
                }
            ),
            vectors / path,
        )
        outputs.append({"path": path, "rows": b - a})
    (chunks / "manifest.json").write_text(json.dumps({"fingerprint": "fp"}))
    (vectors / "manifest.json").write_text(
        json.dumps({"chunks_fingerprint": "fp", "dim": DIM, "outputs": outputs})
    )
    return chunks, vectors, rows, vecs


@pytest.fixture(scope="module")
def stores(data) -> tuple[MemoryStore, QdrantClient]:
    chunks, vectors, rows, vecs = data
    mem = MemoryStore.from_folders(chunks, vectors)
    q = QdrantClient(":memory:")
    q.create_collection("c", vectors_config=qm.VectorParams(size=DIM, distance=qm.Distance.COSINE))
    q.upsert(
        "c",
        points=qm.Batch(
            ids=[r["point_id"] for r in rows],
            vectors=vecs.tolist(),
            payloads=[{k: r[k] for k in PAYLOAD_COLUMNS} for r in rows],
        ),
    )
    return mem, q


FILTERS = [
    None,
    SearchFilter(year_min=2022, year_max=2024),
    SearchFilter(publication_types=("Review", "Meta-Analysis")),
    SearchFilter(exclude_errata=True),
    SearchFilter(
        year_min=2023, publication_types=("Randomized Controlled Trial",), exclude_errata=True
    ),
]


@pytest.mark.parametrize("flt", FILTERS)
def test_query_points_matches_qdrant(stores, data, flt) -> None:
    """Same top 10 as Qdrant up to rounding: near-ties (score gaps ~1e-4) may swap places."""
    mem, q = stores
    rows, vecs = data[2], data[3]
    unit = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    row_of = {r["point_id"]: i for i, r in enumerate(rows)}
    rng = np.random.default_rng(1)
    for _ in range(5):
        v = rng.normal(size=DIM).astype(np.float32)
        f = flt.to_qdrant() if flt else None
        a = mem.query_points("c", query=v.tolist(), limit=10, query_filter=f).points
        b = q.query_points(
            "c", query=v.tolist(), limit=10, query_filter=f, with_payload=True
        ).points
        assert len(a) == len(b)
        exact = unit[[row_of[p.id] for p in a]] @ (v / np.linalg.norm(v))
        assert np.allclose(np.sort(exact)[::-1], [p.score for p in b], atol=2e-3)
        assert np.allclose([p.score for p in a], exact, atol=1e-5)
        by_id = {p.id: p.payload for p in b}
        assert all(p.payload == by_id[p.id] for p in a if p.id in by_id)
        if flt is not None:
            assert {p.id for p in a} <= {r["point_id"] for r in rows if _passes(r, flt)}


def _passes(r: dict, f: SearchFilter) -> bool:
    if f.year_min is not None and (r["year"] is None or r["year"] < f.year_min):
        return False
    if f.year_max is not None and (r["year"] is None or r["year"] > f.year_max):
        return False
    if f.publication_types and not set(f.publication_types) & set(r["publication_types"]):
        return False
    return not (f.exclude_errata and r["has_erratum"])


def test_float16_vectors_halve_memory(data) -> None:
    chunks, vectors, _, _ = data
    small = MemoryStore.from_folders(chunks, vectors, dtype=np.float16)
    assert small.vectors.dtype == np.float16
    top = small.query_points("c", query=[1.0] * DIM, limit=5).points
    assert len(top) == 5


def test_query_without_payload_and_retrieve(stores, data) -> None:
    mem, _ = stores
    rows = data[2]
    hits = mem.query_points("c", query=[1.0] * DIM, limit=3, with_payload=False).points
    assert len(hits) == 3 and all(h.payload is None for h in hits)
    ids = [rows[5]["point_id"], 1, rows[200]["point_id"]]  # 1 does not exist: skipped
    got = mem.retrieve("c", ids=ids, with_payload=True)
    assert [p.id for p in got] == [rows[5]["point_id"], rows[200]["point_id"]]
    assert got[1].payload["text"] == "text 200" and got[1].payload["year"] == rows[200]["year"]
    assert mem.get_collection("c").points_count == N


def test_connect_memory_uses_the_index_folders(data) -> None:
    chunks, vectors, _, _ = data
    s = IndexSettings(chunks_dir=chunks, vectors_dir=vectors.parent, embed_model="org/model")
    store = connect("memory", index=s)
    assert isinstance(store, MemoryStore)
    assert store is connect("memory", index=s)  # one store per process
    shared_store.cache_clear()


def test_rejects_vectors_of_other_chunks(data, tmp_path: Path) -> None:
    chunks, vectors, _, _ = data
    other = tmp_path / "vectors"
    other.mkdir()
    for f in vectors.iterdir():
        (other / f.name).write_bytes(f.read_bytes())
    m = json.loads((other / "manifest.json").read_text())
    m["chunks_fingerprint"] = "other"
    (other / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="different chunks"):
        MemoryStore.from_folders(chunks, other)
