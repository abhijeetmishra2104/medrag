"""BM25 index: scores match the bm25s reference implementation; filters; save/load."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from medrag.index.retriever import SearchFilter
from medrag.index.sparse import BM25Index, BM25Params, Doc, SparseRetriever
from medrag.index.tokenize import tokenize

TEXTS = [
    "Metformin lowers colorectal cancer risk in adults with type 2 diabetes.",
    "IL-6 and TNF-alpha levels rose after the infection; IL-6 stayed high.",
    "A randomized trial of metformin in breast cancer found no effect.",
    "Knee surgery outcomes in older adults: a cohort study of knee replacement.",
    "SARS-CoV-2 infection and IL6 signalling in severe COVID-19.",
]


def _docs() -> list[Doc]:
    return [
        Doc(point_id=(1000 + i) * 1000, text=t, year=2024 + (i % 2),
            publication_types=["Randomized Controlled Trial"] if i == 2 else ["Journal Article"],
            has_erratum=(i == 4))
        for i, t in enumerate(TEXTS)
    ]  # fmt: skip


@pytest.mark.parametrize(("k1", "b"), [(1.2, 0.75), (0.9, 0.4), (2.0, 1.0), (1.5, 0.0)])
def test_scores_match_bm25s_lucene(k1: float, b: float) -> None:
    import bm25s

    index = BM25Index.build(_docs(), "bio")
    ref = bm25s.BM25(k1=k1, b=b, method="lucene")
    ref.index([tokenize(t, "bio") for t in TEXTS], show_progress=False)
    for query in ["IL-6 infection", "metformin cancer", "knee adults surgery"]:
        mine = index.scores(index.query_terms(query), BM25Params(k1, b))
        theirs = ref.get_scores(list(dict.fromkeys(tokenize(query, "bio"))))
        np.testing.assert_allclose(mine, theirs, rtol=1e-5, atol=1e-6)


def test_top_ranks_best_first_and_skips_zero_scores() -> None:
    index = BM25Index.build(_docs(), "bio")
    hits = index.top("IL-6", k=10)
    assert [pid for pid, _ in hits][:2] == [1001000, 1004000]  # IL-6 twice, then IL6 (joined form)
    assert len(hits) == 2  # chunks without the term are not returned
    assert hits[0][1] > hits[1][1]
    assert index.top("zebrafish", k=10) == []


def test_k1_zero_counts_presence_only() -> None:
    index = BM25Index.build(_docs(), "bio")
    s = index.scores(index.query_terms("knee"), BM25Params(k1=0.0, b=0.75))
    assert s[3] == pytest.approx(
        float(index.idf[index.vocab["knee"]])
    )  # twice in the text, counted once


def test_filters() -> None:
    index = BM25Index.build(_docs(), "bio")
    q = "metformin cancer"
    assert {p for p, _ in index.top(q, 10)} == {1000000, 1002000}
    assert [
        p
        for p, _ in index.top(
            q, 10, filters=SearchFilter(publication_types=("Randomized Controlled Trial",))
        )
    ] == [1002000]
    assert [p for p, _ in index.top("IL6", 10, filters=SearchFilter(exclude_errata=True))] == [
        1001000
    ]
    years = {p: 2024 + ((p // 1000 - 1000) % 2) for p, _ in index.top(q, 10)}
    kept = [p for p, _ in index.top(q, 10, filters=SearchFilter(year_min=2025))]
    assert kept == [p for p, y in years.items() if y >= 2025]


def test_save_load_round_trip(tmp_path: Path) -> None:
    index = BM25Index.build(_docs(), "bio")
    index.save(tmp_path / "bm25")
    loaded = BM25Index.load(tmp_path / "bm25")
    assert loaded.top("IL-6 infection", 3) == index.top("IL-6 infection", 3)
    assert loaded.pubtypes == index.pubtypes
    with pytest.raises(FileNotFoundError):
        BM25Index.load(tmp_path / "missing")


def test_sparse_retriever_without_store_returns_ids() -> None:
    r = SparseRetriever(BM25Index.build(_docs(), "bio"))
    chunks = r.search("knee", 5)
    assert [c.pmid for c in chunks] == [1003]
    assert chunks[0].chunk_id == "1003-0"
