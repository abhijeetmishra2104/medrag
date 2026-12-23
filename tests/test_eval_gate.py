"""The CI evaluation gate's logic (no network, no models)."""

from __future__ import annotations

import pytest

from medrag.eval.gate import ReplayLLM, compare, flatten, retrieval_check
from medrag.eval.golden import GoldenItem
from medrag.llm.base import LLMError


def test_compare_fails_only_below_threshold():
    ok = compare({"a": 0.80, "b": 0.5}, {"a": 0.78, "b": 0.5})
    assert ok.passed
    bad = compare({"a": 0.70}, {"a": 0.78, "missing": 0.1})
    assert not bad.passed and len(bad.failures) == 2


def test_flatten_names():
    m = flatten({"recall@10": 0.9, "ndcg@10": 0.8, "mrr@10": 0.7, "per_question": {}}, None)
    assert m == {"retrieval.recall@10": 0.9, "retrieval.ndcg@10": 0.8, "retrieval.mrr@10": 0.7}


def test_replay_finds_the_reply_by_question_and_refuses_unknown_ones():
    llm = ReplayLLM({"q1": {"question": "Does X help?", "reply": "Yes [1].", "model": "m"}})
    msgs = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "...\nQuestion: Does X help?"},
    ]
    assert llm.generate(msgs).text == "Yes [1]."
    with pytest.raises(LLMError):
        llm.generate([{"role": "user", "content": "Question: something else"}])


class _Hit:
    def __init__(self, pmid: int) -> None:
        self.pmid = pmid


class _Retriever:
    def __init__(self, ranking: list[int]) -> None:
        self.ranking = ranking

    def search(self, question, k):
        return [_Hit(p) for p in self.ranking]


def _item(qid: str, expected: str = "answer") -> GoldenItem:
    return GoldenItem(
        id=qid,
        question=f"question {qid}",
        gold_answer="",
        qtype="single_fact",
        expected=expected,  # type: ignore[arg-type]
        source_pmids=[],
    )


def test_retrieval_check_scores_answerable_questions_only():
    qrels = {"q1": {1: 2, 2: 0}, "q2": {5: 1}}
    good = retrieval_check(_Retriever([1, 2, 3]), [_item("q1"), _item("q2", "abstain")], qrels)
    assert good["questions"] == 1 and good["recall@10"] == 1.0 and good["mrr@10"] == 1.0
    worse = retrieval_check(_Retriever([3, 2, 1]), [_item("q1")], qrels)
    assert worse["ndcg@10"] < good["ndcg@10"] and worse["mrr@10"] == pytest.approx(1 / 3, abs=1e-4)
