"""LLM judge parsing and relevance pooling, with a scripted fake model (no network)."""

from __future__ import annotations

import json
from pathlib import Path

from medrag.eval.draft import Doc
from medrag.eval.golden import GoldenItem
from medrag.eval.judge import Judge, split_sentences
from medrag.eval.pool import build_pool, label_missing
from medrag.llm import LLMClient
from medrag.llm.base import LLMError
from tests.fakes import FakeProvider


def _judge(*replies: object) -> tuple[Judge, FakeProvider]:
    provider = FakeProvider(list(replies), name="fakejudge")
    return Judge(LLMClient(provider)), provider


def test_split_sentences_keeps_citations_and_decimals() -> None:
    text = (
        "Metformin lowered risk by 0.62 times [1]. A trial (n = 120) found fewer adenomas [2][3]. "
        "Effects were seen vs. placebo, e.g. in adults. Data are limited."
    )
    assert split_sentences(text) == [
        "Metformin lowered risk by 0.62 times [1].",
        "A trial (n = 120) found fewer adenomas [2][3].",
        "Effects were seen vs. placebo, e.g. in adults.",
        "Data are limited.",
    ]
    assert split_sentences("") == []


def test_relevance_grades_are_filtered_to_known_papers_and_valid_grades() -> None:
    reply = {"grades": [{"pmid": 1, "grade": 2}, {"pmid": 2, "grade": 7}, {"pmid": 99, "grade": 1}]}
    judge, provider = _judge(json.dumps(reply))
    grades = judge.grade_relevance("Q?", [(1, "T1", "A1"), (2, "T2", "A2")])
    assert grades == {1: 2}
    messages, params = provider.calls[0]
    assert "PMID 1" in messages[1]["content"] and params["temperature"] == 0.0
    assert params["response_format"] == {"type": "json_object"}


def test_relevance_failure_returns_no_grades() -> None:
    judge, _ = _judge(LLMError("bad request"))
    assert judge.grade_relevance("Q?", [(1, "T", "A")]) == {}


def test_faithfulness_skips_non_claims_and_reads_citations_from_the_text() -> None:
    answer = "X lowers Y [1]. Z is common [2][3]. More research is needed."
    reply = {
        "sentences": [
            {"n": 1, "claim": True, "supported": "full", "cited_support": "full"},
            {
                "n": 2,
                "claim": True,
                "supported": "partial",
                "cited_support": "partial",
                "irrelevant_citations": [3, 9],
            },
            {"n": 3, "claim": False, "supported": "none", "cited_support": "none"},
        ]
    }
    judge, _ = _judge(json.dumps(reply))
    sentences, verdict = judge.judge_faithfulness("Q?", answer, "[1] ...")
    assert verdict.ok
    assert [s.cited for s in sentences] == [[1], [2, 3]]
    assert sentences[1].irrelevant_citations == [3]  # 9 was never cited
    assert sentences[1].supported == "partial"


def test_faithfulness_fails_when_the_judge_skips_a_sentence() -> None:
    judge, _ = _judge(json.dumps({"sentences": [{"n": 1, "claim": True, "supported": "full"}]}))
    sentences, verdict = judge.judge_faithfulness("Q?", "One [1]. Two [1].", "[1] ...")
    assert sentences == [] and not verdict.ok


def test_correctness_rejects_unknown_verdicts() -> None:
    good = {"facts": [], "contradicts_gold": False, "verdict": "partial", "reason": "r"}
    judge, _ = _judge(json.dumps(good), json.dumps(good | {"verdict": "great"}))
    assert judge.judge_correctness("Q?", "Gold.", ["f"], "Answer.").data["verdict"] == "partial"
    assert not judge.judge_correctness("Q?", "Gold.", ["f"], "Other answer.").ok


def _item(qid: str, sources: list[int], gold: str = "gold") -> GoldenItem:
    return GoldenItem(qid, f"question {qid}?", gold, "single_fact", "answer", sources)


def test_pool_merges_sources_and_searches_in_order() -> None:
    def search(query: str, depth: int) -> list[int]:
        return [5, 6, 7][:depth] if query.startswith("question") else [7, 8]

    pool = build_pool(
        [_item("q1", [9])],
        {"q": (search, lambda i: i.question), "a": (search, lambda i: i.gold_answer)},
        depth=2,
    )
    assert pool == {"q1": [9, 5, 6, 7, 8]}


def test_label_missing_judges_only_unlabelled_papers_in_batches(tmp_path: Path) -> None:
    docs = {p: Doc(p, f"T{p}", f"A{p}", "J", 2025, [], []) for p in (1, 2, 3, 4)}
    replies = [
        json.dumps({"grades": [{"pmid": 2, "grade": 1}, {"pmid": 3, "grade": 0}]}),
        json.dumps({"grades": [{"pmid": 4, "grade": 2}]}),
    ]
    judge, provider = _judge(*replies)
    saved = []
    labels, stats = label_missing(
        [_item("q1", [1])],
        {"q1": [1, 2, 3, 4]},
        {"q1": {1: 2}},  # paper 1 is labelled already
        judge,
        tmp_path,
        batch_size=2,
        on_labels=saved.append,
        docs=docs,
    )
    assert [(lb.pmid, lb.grade) for lb in labels] == [(2, 1), (3, 0), (4, 2)]
    assert labels[0].by == "judge:fakejudge/m1/judge_relevance_v1"
    assert (stats.already_labelled, stats.judge_calls, stats.judged) == (1, 2, 3)
    assert len(provider.calls) == 2 and len(saved) == 2
