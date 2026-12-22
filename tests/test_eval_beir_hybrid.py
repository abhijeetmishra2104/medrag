"""BEIR scoring from rankings, and BM25 search over a tiny BEIR-shaped corpus."""

from __future__ import annotations

import pytest

from medrag.eval.beir import BeirData, bm25_hits, score_rankings
from medrag.index.sparse import BM25Index, BM25Params, Doc


def _data() -> BeirData:
    return BeirData(
        name="tiny",
        doc_ids=["d0", "d1", "d2"],
        doc_texts=["metformin and cancer", "knee surgery outcomes", "metformin in diabetes"],
        queries={"q1": "knee surgery", "q2": "metformin"},
        qrels={"q1": {"d1": 1}, "q2": {"d2": 2, "d0": 1}},
    )


def test_score_rankings_perfect_and_counts() -> None:
    data = _data()
    out = score_rankings(data, {"q1": [1, 0, 2], "q2": [2, 0, 1]})
    assert out["ndcg@10"] == pytest.approx(1.0)
    assert out["recall@10"] == pytest.approx(1.0)
    assert out["queries"] == 2.0 and out["docs"] == 3.0


def test_bm25_hits_use_document_positions() -> None:
    data = _data()
    index = BM25Index.build((Doc(i, t) for i, t in enumerate(data.doc_texts)), "bio")
    hits = bm25_hits(data, index, BM25Params(), depth=10)
    assert hits["q1"][0][0] == 1
    assert {i for i, _ in hits["q2"]} == {0, 2}
