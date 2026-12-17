"""Reply parsing (status markers, JSON) and citation validation."""

from __future__ import annotations

import pytest

from medrag.rag.citations import check_citations, citation_numbers, parse_reply
from medrag.rag.context import ContextConfig, build_context
from tests.fakes import chunk

PASSAGES = build_context([chunk(111, 0.9), chunk(222, 0.8), chunk(333, 0.7)], ContextConfig())


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("No citations here.", []),
        ("A [1]. B [2][3].", [1, 2, 3]),
        ("A [1, 3] and [2;1].", [1, 3, 2]),
        ("A [1-3].", [1, 2, 3]),
        ("A [2\u20133] (en dash).", [2, 3]),
        ("Not citations: [a], [...], [<5].", []),
        ("A silly range [1-500].", [1, 500]),
    ],
)
def test_citation_numbers(text: str, numbers: list[int]) -> None:
    assert citation_numbers(text) == numbers


def test_valid_citations_map_to_pmids_in_order_of_use() -> None:
    check = check_citations("X is true [2]. Y too [1][2].", PASSAGES, "answered")
    assert check.ok
    assert [(c.number, c.pmid) for c in check.citations] == [(2, 222), (1, 111)]
    assert check.citations[0].url == "https://pubmed.ncbi.nlm.nih.gov/222/"


def test_number_without_a_passage_fails_validation() -> None:
    check = check_citations("X [1]. Y [4]. Z [0].", PASSAGES, "answered")
    assert not check.ok
    assert check.invalid_numbers == [4, 0]
    assert [c.pmid for c in check.citations] == [111]
    assert "do not exist" in check.issues[0]


def test_pmid_not_among_passages_fails_validation() -> None:
    check = check_citations("X [1] (PMID 111). Y (PMID: 99999999).", PASSAGES, "answered")
    assert check.unknown_pmids == [99999999]
    assert not check.ok


def test_answer_without_citations_fails_but_abstention_does_not() -> None:
    assert check_citations("Statins work.", PASSAGES, "answered").uncited_answer
    abstain = check_citations("No passage studies children.", PASSAGES, "insufficient_evidence")
    assert abstain.ok


@pytest.mark.parametrize(
    ("raw", "status", "answer"),
    [
        ("Metformin lowered risk [1].", "answered", "Metformin lowered risk [1]."),
        (
            "INSUFFICIENT_EVIDENCE: no passage studies children.",
            "insufficient_evidence",
            "no passage studies children.",
        ),
        ("**INSUFFICIENT_EVIDENCE**: none", "insufficient_evidence", "none"),
        ("PERSONAL_ADVICE", "personal_advice", ""),
        ("Partly [1]. INSUFFICIENT_EVIDENCE for the rest.", "insufficient_evidence", None),
        ("   ", "error", ""),
        (
            "Nausea was common\u30101\u3011\u30103\u2020L4-L9\u3011.",
            "answered",
            "Nausea was common[1][3].",
        ),
    ],
)
def test_parse_text_reply(raw: str, status: str, answer: str | None) -> None:
    reply = parse_reply(raw, "text")
    assert reply.status == status
    assert reply.answer == (raw.strip() if answer is None else answer)


def test_lenticular_citations_are_normalised_in_json_too() -> None:
    reply = parse_reply('{"status": "answered", "answer": "Yes\u30102\u3011."}', "json")
    assert reply.answer == "Yes[2]."


def test_parse_json_reply() -> None:
    reply = parse_reply('{"status": "answered", "answer": "Yes [1]."}', "json")
    assert (reply.status, reply.answer, reply.format_error) == ("answered", "Yes [1].", None)
    fenced = parse_reply('```json\n{"status": "insufficient_evidence", "answer": "x"}\n```', "json")
    assert fenced.status == "insufficient_evidence"


def test_broken_json_falls_back_to_text_and_records_the_format_error() -> None:
    reply = parse_reply("Yes it works [1].", "json")
    assert reply.status == "answered"
    assert reply.format_error and "JSON" in reply.format_error


def test_unknown_json_status_is_an_error() -> None:
    reply = parse_reply('{"status": "maybe", "answer": "x"}', "json")
    assert reply.status == "error" and reply.format_error
