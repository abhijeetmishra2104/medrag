"""Reranking logic with a fake cross-encoder (no model download)."""

from __future__ import annotations

import numpy as np

from medrag.index.retriever import ScoredChunk
from medrag.rerank.reranker import RerankingRetriever, passage_text, rerank


def _chunk(pmid: int, score: float, text: str, sim: float | None = None) -> ScoredChunk:
    return ScoredChunk(f"{pmid}-0", pmid, score, f"T{pmid}", text, similarity=sim)


class FakeReranker:
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query, passages):
        self.calls.append((query, list(passages)))
        return np.array([float(p.count("knee")) for p in passages], dtype=np.float32)


class FakeBase:
    def __init__(self, chunks):
        self.chunks, self.asked = chunks, []
        self.client = "qdrant"

    def search(self, query, k=10, filters=None):
        self.asked.append(k)
        return self.chunks[:k]


CHUNKS = [
    _chunk(1, 0.9, "metformin and cancer", 0.81),
    _chunk(2, 0.8, "knee surgery", 0.75),
    _chunk(3, 0.7, "knee knee replacement", 0.70),
    _chunk(4, 0.6, "knee again", 0.65),
]


def test_rerank_reorders_head_and_keeps_tail() -> None:
    out = rerank("knee", CHUNKS, FakeReranker(), depth=3)
    assert [c.pmid for c in out] == [
        3,
        2,
        1,
        4,
    ]  # head re-scored (2, 1, 0 knees); chunk 4 stays after
    assert out[0].score == 2.0 and out[0].metadata["first_stage_rank"] == 3
    assert out[0].similarity == 0.70  # dense cosine survives for the abstain rule
    assert out[3].score == 0.6  # untouched tail


def test_rerank_ties_keep_first_stage_order() -> None:
    out = rerank("x", CHUNKS, FakeReranker())  # nobody mentions "x"? scores count "knee": 0,1,2,1
    assert [c.pmid for c in out] == [3, 2, 4, 1]


def test_reranking_retriever_fetches_depth_and_returns_k() -> None:
    base, rr = FakeBase(CHUNKS), FakeReranker()
    r = RerankingRetriever(base, rr, depth=4)
    out = r.search("knee", k=2)
    assert base.asked == [4] and len(rr.calls[0][1]) == 4
    assert [c.pmid for c in out] == [3, 2]
    assert set(r.last_timings_ms) == {"first_stage", "rerank"}
    assert r.client == "qdrant"  # attributes of the wrapped retriever pass through
    assert rr.calls[0][1][0] == passage_text(CHUNKS[0]) == "T1 metformin and cancer"


def test_cached_score_reranker_uses_cache_then_live_model() -> None:
    import numpy as np

    from medrag.rerank.reranker import CachedScoreReranker

    k = CachedScoreReranker.key
    calls = []

    class Live:
        def score(self, query, passages):
            calls.append(list(passages))
            return np.array([9.0] * len(passages), dtype=np.float32)

    r = CachedScoreReranker({k("q", "a"): 1.0, k("q", "b"): 2.0}, Live)
    assert r.score("q", ["b", "a"]).tolist() == [2.0, 1.0]
    assert calls == []  # nothing loaded while every pair is cached
    assert r.score("q", ["a", "new"]).tolist() == [1.0, 9.0]
    assert calls == [["new"]] and (r.hits, r.misses) == (3, 1)
