"""A read-only, in-memory stand-in for the vector store, for hosts that cannot run a Qdrant server.

It answers the three calls the search path makes, with the same result shapes as ``qdrant-client``:

- ``query_points``: exact cosine search over every chunk vector (normalised float32), with the
  metadata filters :class:`medrag.index.retriever.SearchFilter` produces;
- ``retrieve``: payloads by point id (for BM25 hits);
- ``get_collection``: point count and status (for ``/healthz``).

Vectors and payload columns come straight from the chunk and vector folders (``medrag chunk``,
``medrag embed``). Select it with ``index.qdrant_url: memory``. Exact search reads every vector, so it is only
for corpora of a few hundred thousand chunks; Qdrant's graph search stays the default. Measured on the full
corpus (299,573 chunks, Apple M3): float32 search 18 ms per query, float16 329 ms (numpy has no fast float16
path on CPU), so vectors stay float32 (0.92 GB).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from qdrant_client.http import models as qm

from medrag.index.chunk import read_manifest

PAYLOAD_COLUMNS = (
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


@dataclass
class Point:
    id: int
    score: float = 0.0
    payload: dict[str, Any] | None = None


@dataclass
class QueryResponse:
    points: list[Point] = field(default_factory=list)


@dataclass
class CollectionInfo:
    points_count: int
    status: str = "green"


class MemoryStore:
    """Every chunk vector and payload in memory; exact search. Safe to share between threads."""

    def __init__(self, ids: np.ndarray, vectors: np.ndarray, payloads: pa.Table) -> None:
        if not (len(ids) == len(vectors) == payloads.num_rows):
            raise ValueError("ids, vectors and payloads must have the same number of rows")
        self.ids = np.asarray(ids, dtype=np.int64)
        self.vectors = vectors
        self.payloads = payloads
        self._order = np.argsort(self.ids, kind="stable")
        self._sorted_ids = self.ids[self._order]
        self._masks: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_folders(
        cls, chunks_dir: Path, vectors_dir: Path, dtype: type = np.float32
    ) -> MemoryStore:
        """Read chunk payloads and vectors shard by shard (vectors normalised, stored as ``dtype``)."""
        vm = read_manifest(vectors_dir)
        cm = read_manifest(chunks_dir)
        if vm is None or cm is None:
            raise FileNotFoundError(f"manifest missing in {chunks_dir} or {vectors_dir}")
        if vm["chunks_fingerprint"] != cm["fingerprint"]:
            raise ValueError("vectors were made from different chunks; re-run the embedding job")
        dim = int(vm["dim"])  # type: ignore[call-overload]
        ids, vecs, tables = [], [], []
        for shard in vm["outputs"]:  # type: ignore[attr-defined]
            rows = int(shard["rows"])
            chunks = pq.read_table(chunks_dir / shard["path"], columns=list(PAYLOAD_COLUMNS))
            vt = pq.read_table(
                vectors_dir / shard["path"], columns=["chunk_id", "point_id", "vector"]
            )
            chunks, vt = chunks.slice(0, rows), vt.slice(0, rows)
            if chunks.column("chunk_id") != vt.column("chunk_id"):
                raise ValueError(f"{shard['path']}: chunk and vector rows are out of step")
            v = vt.column("vector").combine_chunks().values.to_numpy(zero_copy_only=False)
            v = v.reshape(-1, dim).astype(np.float32)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            vecs.append(v.astype(dtype, copy=False))
            ids.append(vt.column("point_id").to_numpy())
            tables.append(chunks)
        return cls(np.concatenate(ids), np.concatenate(vecs), pa.concat_tables(tables))

    # --- the qdrant-client calls the search path uses ---

    def query_points(
        self,
        collection_name: str,
        query: Sequence[float],
        limit: int = 10,
        query_filter: qm.Filter | None = None,
        search_params: Any = None,
        with_payload: bool = True,
        **_: Any,
    ) -> QueryResponse:
        q = np.asarray(query, dtype=np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        scores = (self.vectors @ q.astype(self.vectors.dtype)).astype(np.float32)
        if query_filter is not None:
            scores[~self._mask(query_filter)] = -np.inf
        k = min(limit, len(scores))
        if k <= 0:
            return QueryResponse()
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        top = top[np.isfinite(scores[top])]
        rows = self.payloads.take(pa.array(top)).to_pylist() if with_payload else None
        return QueryResponse(
            [
                Point(int(self.ids[i]), float(scores[i]), rows[n] if rows is not None else None)
                for n, i in enumerate(top)
            ]
        )

    def retrieve(
        self, collection_name: str, ids: Sequence[int], with_payload: bool = True, **_: Any
    ) -> list[Point]:
        want = np.asarray(list(ids), dtype=np.int64)
        pos = np.searchsorted(self._sorted_ids, want)
        pos = np.clip(pos, 0, len(self._sorted_ids) - 1)
        found = self._sorted_ids[pos] == want
        rows = self._order[pos[found]]
        payloads = self.payloads.take(pa.array(rows)).to_pylist() if with_payload else None
        return [
            Point(int(pid), 0.0, payloads[n] if payloads is not None else None)
            for n, pid in enumerate(want[found])
        ]

    def get_collection(self, collection_name: str) -> CollectionInfo:
        return CollectionInfo(points_count=len(self.ids))

    def collection_exists(self, collection_name: str) -> bool:
        return True

    # --- filters ---

    def _mask(self, f: qm.Filter) -> np.ndarray:
        key = json.dumps(f.model_dump(exclude_none=True), sort_keys=True, default=str)
        with self._lock:
            if key not in self._masks:
                if len(self._masks) > 64:
                    self._masks.clear()
                self._masks[key] = self._filter_mask(f)
            return self._masks[key]

    def _filter_mask(self, f: qm.Filter) -> np.ndarray:
        n = len(self.ids)
        out = np.ones(n, dtype=bool)
        for c in _as_list(f.must):
            out &= self._condition(c)
        for c in _as_list(f.must_not):
            out &= ~self._condition(c)
        should = _as_list(f.should)
        if should:
            any_of = np.zeros(n, dtype=bool)
            for c in should:
                any_of |= self._condition(c)
            out &= any_of
        return out

    def _condition(self, c: Any) -> np.ndarray:
        if isinstance(c, qm.Filter):
            return self._filter_mask(c)
        if not isinstance(c, qm.FieldCondition):
            raise NotImplementedError(
                f"filter condition {type(c).__name__} is not supported in memory"
            )
        col = self.payloads.column(c.key)
        if c.range is not None:
            values = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)
            ok = ~np.isnan(values)  # a missing year never matches a range
            v = np.nan_to_num(values, nan=0.0)
            r = c.range
            for bound, op in ((r.gte, np.greater_equal), (r.gt, np.greater),
                              (r.lte, np.less_equal), (r.lt, np.less)):  # fmt: skip
                if bound is not None:
                    ok &= op(v, float(bound))  # type: ignore[arg-type]  # numeric ranges only
            return ok
        if isinstance(c.match, qm.MatchValue):
            wanted = {c.match.value}
        elif isinstance(c.match, qm.MatchAny):
            wanted = set(c.match.any)
        else:
            raise NotImplementedError(f"match {type(c.match).__name__} is not supported in memory")
        values = col.to_pylist()
        if pa.types.is_list(col.type):
            return np.fromiter(
                (bool(wanted.intersection(v or ())) for v in values), bool, len(values)
            )
        return np.fromiter((v in wanted for v in values), bool, len(values))


def _as_list(x: Any) -> list[Any]:
    if x is None:
        return []
    return list(x) if isinstance(x, list) else [x]


@lru_cache(maxsize=2)
def shared_store(chunks_dir: Path, vectors_dir: Path) -> MemoryStore:
    """One store per process (the dense and the BM25 retrievers share it)."""
    return MemoryStore.from_folders(chunks_dir, vectors_dir)
