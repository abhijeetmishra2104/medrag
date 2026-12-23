"""The retrieval interface every search method implements, and the dense (vector) implementation.

Later stages add keyword search and hybrid search behind the same ``Retriever`` interface, so the
answer pipeline and the evaluation harness never care which one they are given.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from medrag.index.chunk import MAX_CHUNKS_PER_DOC

if TYPE_CHECKING:
    from medrag.config import Settings


@dataclass(frozen=True)
class SearchFilter:
    """Optional restrictions. Every field that is set must match."""

    year_min: int | None = None
    year_max: int | None = None
    publication_types: tuple[str, ...] = ()
    """Keep chunks whose paper has at least one of these types (e.g. "Randomized Controlled Trial")."""
    exclude_errata: bool = False

    def to_qdrant(self) -> qm.Filter | None:
        must: list[qm.Condition] = []
        if self.year_min is not None or self.year_max is not None:
            must.append(
                qm.FieldCondition(key="year", range=qm.Range(gte=self.year_min, lte=self.year_max))
            )
        if self.publication_types:
            must.append(
                qm.FieldCondition(
                    key="publication_types", match=qm.MatchAny(any=list(self.publication_types))
                )
            )
        if self.exclude_errata:
            must.append(qm.FieldCondition(key="has_erratum", match=qm.MatchValue(value=False)))
        return qm.Filter(must=must) if must else None


@dataclass
class ScoredChunk:
    chunk_id: str
    pmid: int
    score: float
    title: str
    text: str
    metadata: dict[str, object] = field(default_factory=dict)
    """journal, year, publication_types, mesh_terms, doi, pmcid, has_erratum, chunk_index, n_chunks."""
    similarity: float | None = None
    """Cosine similarity between the question and this chunk from dense search, when known. ``score`` is
    whatever the last stage ranked by (cosine, fused score, reranker score); the answer pipeline's
    "nothing close enough, abstain" rule reads ``similarity``, which keeps one meaning across retrievers."""

    @property
    def point_id(self) -> int:
        pmid, dash, idx = self.chunk_id.partition("-")
        return int(pmid) * MAX_CHUNKS_PER_DOC + int(idx) if dash else int(self.chunk_id)

    @classmethod
    def from_payload(cls, score: float, payload: dict[str, object]) -> ScoredChunk:
        p = dict(payload)
        return cls(
            chunk_id=str(p.pop("chunk_id")),
            pmid=int(p.pop("pmid")),  # type: ignore[call-overload]
            score=float(score),
            title=str(p.pop("title")),
            text=str(p.pop("text")),
            metadata=p,
        )


class Retriever(Protocol):
    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[ScoredChunk]: ...


class QueryEncoder(Protocol):
    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray: ...


@dataclass
class SearchParams:
    ef: int = 128
    """HNSW candidate list size at query time: bigger finds more true neighbours but is slower."""
    rescore: bool = True
    """Re-rank the quantised candidates with the full float32 vectors (read from disk)."""
    oversampling: float = 2.0
    """Fetch ``k * oversampling`` candidates from the quantised index before re-scoring."""
    exact: bool = False
    """Skip the graph and compare against every vector (slow; ground truth for ANN recall)."""
    ignore_quantization: bool = False


class DenseRetriever:
    """Embeds the query and asks Qdrant for the nearest chunk vectors."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        encoder: QueryEncoder,
        params: SearchParams | None = None,
    ) -> None:
        self.client = client
        self.collection = collection
        self.encoder = encoder
        self.params = params or SearchParams()

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        vector = self.encoder.encode_queries([query])[0]
        return self.search_vector(vector, k, filters)

    def search_ids(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[tuple[int, float]]:
        """(point id, score) pairs only: no payload, for fusion."""
        vector = self.encoder.encode_queries([query])[0]
        hits = self.search_vector(vector, k, filters, with_payload=False)
        return [(int(h.chunk_id), h.score) for h in hits]

    def search_vector(
        self,
        vector: np.ndarray,
        k: int = 10,
        filters: SearchFilter | None = None,
        params: SearchParams | None = None,
        with_payload: bool = True,
    ) -> list[ScoredChunk]:
        p = params or self.params
        search_params = qm.SearchParams(
            hnsw_ef=p.ef,
            exact=p.exact,
            quantization=qm.QuantizationSearchParams(
                ignore=p.ignore_quantization, rescore=p.rescore, oversampling=p.oversampling
            ),
        )
        response = self.client.query_points(
            self.collection,
            query=vector.tolist(),
            limit=k,
            query_filter=filters.to_qdrant() if filters else None,
            search_params=search_params,
            with_payload=with_payload,
        )
        if not with_payload:
            return [
                ScoredChunk(
                    str(pt.id),
                    int(pt.id) // MAX_CHUNKS_PER_DOC,
                    pt.score,
                    "",
                    "",
                    similarity=pt.score,
                )
                for pt in response.points
            ]
        out = [ScoredChunk.from_payload(pt.score, pt.payload or {}) for pt in response.points]
        for chunk, pt in zip(out, response.points, strict=True):
            chunk.similarity = pt.score
        return out


def build_dense_retriever(settings: Settings, device: str | None = None) -> DenseRetriever:
    """The configured dense retriever: query encoder + Qdrant collection + search settings."""
    from medrag.index.embed import Embedder
    from medrag.index.store import connect

    s = settings.index
    encoder = Embedder(s.embed_model, device or s.query_device, s.query_prefix, s.max_tokens)
    params = SearchParams(ef=s.search_ef, rescore=s.rescore, oversampling=s.oversampling)
    return DenseRetriever(connect(s.qdrant_url, index=s), s.collection, encoder, params)
