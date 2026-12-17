"""Retrieval and answer metrics against values worked out by hand."""

from __future__ import annotations

import math

import pytest

from medrag.eval.metrics import (
    SentenceJudgement,
    abstention_counts,
    citation_precision,
    citation_recall,
    dedupe,
    faithfulness,
    hit_at_k,
    judged_at_k,
    mean,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    retrieval_scores,
)

# Worked example used below. Ranking: 11, 22, 33, 44. Labels: 22 answers (grade 2), 44 and 55 partly
# relevant (grade 1), 11 judged not relevant (grade 0), 33 never judged.
RANKED = [11, 22, 33, 44]
GRADES = {11: 0, 22: 2, 44: 1, 55: 1}


def test_recall_by_hand() -> None:
    # Three relevant papers (22, 44, 55).
    assert recall_at_k(RANKED, GRADES, 1) == 0.0
    assert recall_at_k(RANKED, GRADES, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, GRADES, 4) == pytest.approx(2 / 3)
    # Only grade-2 papers count when the bar is raised.
    assert recall_at_k(RANKED, GRADES, 4, min_grade=2) == 1.0


def test_mrr_by_hand() -> None:
    assert mrr_at_k(RANKED, GRADES, 10) == 0.5  # first relevant at rank 2
    assert mrr_at_k(RANKED, GRADES, 1) == 0.0  # not in the top 1
    assert mrr_at_k([44, 22], GRADES) == 1.0


def test_ndcg_by_hand() -> None:
    # DCG  = 0/log2(2) + 2/log2(3) + 0/log2(4) + 1/log2(5) = 1.261860 + 0.430677 = 1.692537
    # IDCG = 2/log2(2) + 1/log2(3) + 1/log2(4)             = 2 + 0.630930 + 0.5   = 3.130930
    assert ndcg_at_k(RANKED, GRADES, 4) == pytest.approx(1.692537 / 3.130930, abs=1e-6)
    assert ndcg_at_k(RANKED, GRADES, 4) == pytest.approx(0.540586, abs=1e-6)
    # Binary case: one relevant paper at rank 3 -> 1/log2(4) = 0.5
    assert ndcg_at_k([1, 2, 3], {3: 1}, 3) == 0.5
    # The best possible order scores 1.
    assert ndcg_at_k([22, 44, 55], GRADES, 10) == pytest.approx(1.0)


def test_precision_hit_and_judged() -> None:
    assert precision_at_k(RANKED, GRADES, 4) == 0.5
    assert precision_at_k(RANKED, GRADES, 10) == 0.2  # empty positions count as misses
    assert hit_at_k(RANKED, GRADES, 1) == 0.0
    assert hit_at_k(RANKED, GRADES, 2) == 1.0
    assert judged_at_k(RANKED, GRADES, 4) == 0.75  # 33 has no label


def test_metrics_undefined_without_relevant_documents() -> None:
    with pytest.raises(ValueError):
        recall_at_k([1, 2], {1: 0}, 10)
    with pytest.raises(ValueError):
        ndcg_at_k([1, 2], {}, 10)


def test_retrieval_scores_bundle() -> None:
    scores = retrieval_scores(RANKED, GRADES)
    assert scores["recall@5"] == pytest.approx(2 / 3)
    assert scores["mrr@10"] == 0.5
    assert scores["hit@1"] == 0.0
    assert set(scores) == {
        "recall@5",
        "recall@10",
        "recall@20",
        "ndcg@10",
        "mrr@10",
        "hit@1",
        "judged@10",
    }


def test_dedupe_keeps_first_rank_of_each_paper() -> None:
    assert dedupe([5, 7, 5, 9, 7]) == [5, 7, 9]


def test_abstention_counts() -> None:
    # (should answer, did answer): 3 right answers, 1 wrong abstain, 1 right abstain, 1 wrong answer.
    c = abstention_counts(
        [(True, True), (True, True), (True, True), (True, False), (False, False), (False, True)]
    )
    assert c.accuracy == pytest.approx(4 / 6)
    assert c.abstain_recall == 0.5
    assert c.abstain_precision == 0.5
    assert c.false_abstain_rate == 0.25


def _s(supported: str, cited: list[int], cited_support: str, bad: list[int] | None = None):
    return SentenceJudgement(supported, cited, cited_support, bad or [])


def test_answer_metrics_by_hand() -> None:
    sentences = [
        _s("full", [1], "full"),
        _s("full", [1, 2], "full", bad=[2]),  # [2] says nothing about this sentence
        _s("partial", [3], "partial"),
        _s("full", [], "none"),  # true but uncited
        _s("none", [2], "none", bad=[2]),  # invented
    ]
    # (1 + 1 + 0.5 + 1 + 0) / 5
    assert faithfulness(sentences) == pytest.approx(0.7)
    # Only sentences 1 and 2 have citations that fully back them.
    assert citation_recall(sentences) == pytest.approx(0.4)
    # 5 citations, 2 of them irrelevant.
    assert citation_precision(sentences) == pytest.approx(0.6)
    assert faithfulness([]) == 1.0
    assert math.isnan(citation_precision([_s("full", [], "none")]))


def test_mean_skips_nan_and_percentile_is_nearest_rank() -> None:
    assert mean([1.0, float("nan"), 0.0]) == 0.5
    assert math.isnan(mean([float("nan")]))
    values = [float(v) for v in range(1, 21)]  # 1..20
    assert percentile(values, 95) == 19.0
    assert percentile(values, 50) == 10.0
