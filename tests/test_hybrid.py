"""Fusion arithmetic and the hybrid retriever, with fake retrievers."""

from __future__ import annotations

import pytest

from medrag.index.hybrid import HybridParams, HybridRetriever, minmax, rrf, weighted


def test_rrf_by_hand() -> None:
    dense = [(1, 0.9), (2, 0.8), (3, 0.7)]
    sparse = [(3, 30.0), (4, 20.0)]
    fused = dict(rrf([dense, sparse], c=60))
    assert fused[1] == pytest.approx(1 / 61)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)  # found by both: wins
    assert next(pid for pid, _ in rrf([dense, sparse], c=60)) == 3


def test_rrf_small_c_favours_top_ranks() -> None:
    # Chunk 1: rank 1 in one list only. Chunk 2: rank 3 in both lists.
    a = [(1, 0.0), (9, 0.0), (2, 0.0)]
    b = [(8, 0.0), (7, 0.0), (2, 0.0)]
    assert rrf([a, b], c=0.5)[0][0] == 1  # 1/1.5 = 0.667 > 2/3.5 = 0.571
    assert rrf([a, b], c=60)[0][0] == 2  # 2/63 = 0.0317 > 1/61 = 0.0164


def test_minmax_and_weighted() -> None:
    assert minmax([(1, 10.0), (2, 5.0), (3, 0.0)]) == {1: 1.0, 2: 0.5, 3: 0.0}
    assert minmax([(1, 3.0), (2, 3.0)]) == {1: 1.0, 2: 1.0}
    dense = [(1, 0.9), (2, 0.5)]
    sparse = [(2, 40.0), (3, 10.0)]
    fused = dict(weighted(dense, sparse, alpha=0.5))
    assert fused == {1: 0.5, 2: 0.5, 3: 0.0}
    assert dict(weighted(dense, sparse, alpha=1.0))[1] == 1.0


class FakeIds:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search_ids(self, query, k=10, filters=None):
        self.calls.append(k)
        return self.hits[:k]


def test_hybrid_retriever_uses_depths_and_fuses() -> None:
    dense = FakeIds([(1001, 0.9), (2001, 0.8)])
    sparse = FakeIds([(3001, 12.0), (1001, 9.0)])
    h = HybridRetriever(dense, sparse, HybridParams(dense_depth=7, sparse_depth=5))
    # 1001: 1/61 + 1/62 (both lists); 3001: 1/61; 2001: 1/62.
    assert [pid for pid, _ in h.search_ids("q", 3)] == [1001, 3001, 2001]
    assert dense.calls[-1] == 7 and sparse.calls[-1] == 5
    chunks = h.search("q", 2)  # no vector store: ids only, pmid = point id // 1000
    assert [c.pmid for c in chunks] == [1, 3]


def test_point_id_round_trip() -> None:
    from medrag.index.retriever import ScoredChunk

    assert ScoredChunk("40508859-3", 40508859, 1.0, "", "").point_id == 40508859003
    assert ScoredChunk("40508859003", 40508859, 1.0, "", "").point_id == 40508859003


def test_hybrid_search_keeps_dense_similarity() -> None:
    dense = FakeIds([(1001, 0.83), (2001, 0.71)])
    sparse = FakeIds([(3001, 12.0), (1001, 9.0)])
    chunks = HybridRetriever(dense, sparse).search("q", 3)
    sims = {c.pmid: c.similarity for c in chunks}
    assert sims == {1: 0.83, 2: 0.71, 3: None}  # chunk 3 came only from BM25


def test_build_retriever_stacks_wrappers_in_order(monkeypatch) -> None:
    import medrag.index.hybrid as hy
    import medrag.llm as llm_mod
    import medrag.query.abbrev as ab
    import medrag.rerank.reranker as rr
    from medrag.config import load_settings
    from medrag.query.filters import MetadataRetriever
    from medrag.query.rewrite import QueryRewritingRetriever

    class First:
        def search(self, query, k=10, filters=None):
            return []

    monkeypatch.setattr(hy, "_first_stage", lambda s, d=None: First())
    monkeypatch.setattr(rr, "build_reranker", lambda s, d=None: object())
    monkeypatch.setattr(llm_mod, "build_client", lambda *a, **kw: object())
    monkeypatch.setattr(ab.Abbreviations, "load", classmethod(lambda cls, p: cls({})))
    s = load_settings()
    assert isinstance(hy.build_retriever(s), First)  # everything off by default
    s.retrieval.query.abbreviations = True
    s.retrieval.query.llm = "multi"
    s.retrieval.rerank.enabled = True
    s.retrieval.metadata.evidence_boost = 3
    r = hy.build_retriever(s)
    assert isinstance(r, MetadataRetriever)
    assert isinstance(r.base, rr.RerankingRetriever)
    assert isinstance(r.base.base, QueryRewritingRetriever) and r.base.base.mode == "multi"
    assert isinstance(r.base.base.base, First)
