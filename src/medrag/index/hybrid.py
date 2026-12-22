"""Hybrid search: run dense and keyword (BM25) search, then merge the two ranked lists into one.

Two ways to merge ("fuse"):

- **Reciprocal rank fusion (RRF).** Each list gives a chunk ``1 / (c + rank)``; the sums are sorted. Only
  ranks are used, so the two systems' scores never have to be comparable. ``c`` (usually 60) controls how
  much the top ranks dominate: with c = 60, rank 1 gives 1/61 = 0.0164 and rank 10 gives 1/70 = 0.0143, so a
  chunk found by both systems at rank 10 (0.0286) beats one found by only one system at rank 1.
- **Weighted score fusion.** Each list's scores are min-max normalised to 0..1 *within that query's
  candidates*, then ``alpha * dense + (1 - alpha) * bm25`` (missing = 0). Needed because raw scores live on
  different scales: cosine similarity is about 0.6-0.9 here, BM25 is unbounded (5 to 60+) and grows with
  query length.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from medrag.index.retriever import ScoredChunk, SearchFilter
from medrag.index.sparse import fetch_chunks

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from medrag.config import Settings

Hit = tuple[int, float]
FusionMethod = Literal["rrf", "weighted"]


class IdRetriever(Protocol):
    def search_ids(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[Hit]: ...


def rrf(
    lists: Sequence[Sequence[Hit]], c: float = 60.0, weights: Sequence[float] | None = None
) -> list[Hit]:
    """Reciprocal rank fusion of ranked (id, score) lists. Ties keep the order of first appearance."""
    weights = weights or [1.0] * len(lists)
    fused: dict[int, float] = {}
    for w, hits in zip(weights, lists, strict=True):
        for rank, (pid, _) in enumerate(hits, start=1):
            fused[pid] = fused.get(pid, 0.0) + w / (c + rank)
    return sorted(fused.items(), key=lambda kv: -kv[1])


def minmax(hits: Sequence[Hit]) -> dict[int, float]:
    """Scores scaled to 0..1 within this list (all equal → all 1.0)."""
    if not hits:
        return {}
    scores = [s for _, s in hits]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return {pid: 1.0 for pid, _ in hits}
    return {pid: (s - lo) / (hi - lo) for pid, s in hits}


def weighted(dense: Sequence[Hit], sparse: Sequence[Hit], alpha: float = 0.5) -> list[Hit]:
    """``alpha * normalised dense + (1 - alpha) * normalised BM25``; missing from a list = 0 there."""
    d, s = minmax(dense), minmax(sparse)
    fused = {pid: alpha * d.get(pid, 0.0) + (1 - alpha) * s.get(pid, 0.0) for pid in {*d, *s}}
    order = {pid: i for i, (pid, _) in enumerate([*dense, *sparse])}
    return sorted(fused.items(), key=lambda kv: (-kv[1], order[kv[0]]))


@dataclass
class HybridParams:
    method: FusionMethod = "rrf"
    dense_depth: int = 100
    """Candidates taken from dense search before fusion."""
    sparse_depth: int = 100
    """Candidates taken from BM25 before fusion."""
    rrf_c: float = 60.0
    alpha: float = 0.5
    """Weighted fusion only: share of the dense score."""


class HybridRetriever:
    """Dense + BM25, fused. Both searches run at the same time (two threads)."""

    def __init__(
        self,
        dense: IdRetriever,
        sparse: IdRetriever,
        params: HybridParams | None = None,
        client: QdrantClient | None = None,
        collection: str = "medrag_chunks",
    ) -> None:
        self.dense, self.sparse = dense, sparse
        self.params = params or HybridParams()
        self.client, self.collection = client, collection
        self._pool = ThreadPoolExecutor(max_workers=2)

    def candidates(
        self, query: str, filters: SearchFilter | None = None
    ) -> tuple[list[Hit], list[Hit]]:
        p = self.params
        fd = self._pool.submit(self.dense.search_ids, query, p.dense_depth, filters)
        fs = self._pool.submit(self.sparse.search_ids, query, p.sparse_depth, filters)
        return fd.result(), fs.result()

    def fuse(self, dense: Sequence[Hit], sparse: Sequence[Hit]) -> list[Hit]:
        p = self.params
        if p.method == "rrf":
            return rrf([dense, sparse], p.rrf_c)
        if p.method == "weighted":
            return weighted(dense, sparse, p.alpha)
        raise ValueError(f"unknown fusion method {p.method!r}")

    def search_ids(self, query: str, k: int = 10, filters: SearchFilter | None = None) -> list[Hit]:
        return self.fuse(*self.candidates(query, filters))[:k]

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        dense, sparse = self.candidates(query, filters)
        chunks = fetch_chunks(self.client, self.collection, self.fuse(dense, sparse)[:k])
        cosine = dict(dense)
        for (
            c
        ) in chunks:  # keep the dense similarity for the abstain rule; BM25-only chunks have none
            c.similarity = cosine.get(c.point_id)
        return chunks


def build_retriever(settings: Settings, device: str | None = None):
    """The retriever the settings ask for: first stage (``dense``, ``bm25`` or ``hybrid``), then, when
    switched on, query rewriting, the reranker (which reads the original question) and metadata ordering."""
    r = settings.retrieval
    retriever = _first_stage(settings, device)
    q = r.query
    if q.abbreviations or q.llm != "none":
        from medrag.query.rewrite import LLMQueryWriter, QueryRewritingRetriever

        abbreviations = writer = None
        if q.abbreviations:
            from medrag.query.abbrev import Abbreviations

            abbreviations = Abbreviations.load(q.abbreviations_path)
        if q.llm != "none":
            from medrag.llm import build_client

            writer = LLMQueryWriter(build_client(settings, q.llm_provider, with_fallback=False))
        retriever = QueryRewritingRetriever(retriever, abbreviations, writer, q.llm)
    if r.rerank.enabled:
        from medrag.rerank.reranker import RerankingRetriever, build_reranker

        retriever = RerankingRetriever(retriever, build_reranker(settings, device), r.rerank.depth)
    m = r.metadata
    if m.filters != "off" or m.evidence_boost:
        from medrag.query.filters import MetadataRetriever

        retriever = MetadataRetriever(retriever, m.filters, m.boost, m.evidence_boost, m.depth)
    return retriever


def _first_stage(settings: Settings, device: str | None = None):
    from medrag.index.retriever import build_dense_retriever
    from medrag.index.sparse import build_sparse_retriever

    kind = settings.retrieval.kind
    if kind == "dense":
        return build_dense_retriever(settings, device)
    if kind == "bm25":
        return build_sparse_retriever(settings)
    if kind == "hybrid":
        dense = build_dense_retriever(settings, device)
        sparse = build_sparse_retriever(settings, client=dense.client)
        h = settings.retrieval.hybrid
        return HybridRetriever(
            dense,
            sparse,
            HybridParams(h.method, h.dense_depth, h.sparse_depth, h.rrf_c, h.alpha),
            dense.client,
            settings.index.collection,
        )
    raise ValueError(f"unknown retriever {kind!r}")
