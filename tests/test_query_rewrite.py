"""Query rewriting wrapper with a fake writer and a fake retriever."""

from __future__ import annotations

from medrag.index.retriever import ScoredChunk
from medrag.query.abbrev import Abbreviations
from medrag.query.rewrite import QueryRewritingRetriever, _one_line


class Writer:
    def rewrite(self, q):
        return "rewritten " + q

    def hyde(self, q):
        return "fake abstract"

    def multi(self, q):
        return ["v1", "v2"]


class Broken:
    def rewrite(self, q):
        raise RuntimeError("provider down")


class Base:
    def __init__(self):
        self.asked = []

    def search(self, query, k=10, filters=None):
        self.asked.append(query)
        pid = {"q CKD chronic kidney disease": 1, "v1": 2, "v2": 1}.get(query, 9)
        return [ScoredChunk(f"{pid}-0", pid, 1.0, "", "", similarity=0.5 + pid / 100)]


def test_modes_build_the_right_queries() -> None:
    ab = Abbreviations({"CKD": "chronic kidney disease"})
    assert QueryRewritingRetriever(Base(), ab).queries("q CKD") == ["q CKD chronic kidney disease"]
    assert QueryRewritingRetriever(Base(), None, Writer(), "rewrite").queries("q") == [
        "rewritten q"
    ]
    assert QueryRewritingRetriever(Base(), None, Writer(), "hyde").queries("q") == [
        "q fake abstract"
    ]
    assert QueryRewritingRetriever(Base(), None, Writer(), "multi").queries("q") == [
        "q",
        "v1",
        "v2",
    ]


def test_llm_failure_falls_back_to_the_question() -> None:
    assert QueryRewritingRetriever(Base(), None, Broken(), "rewrite").queries("q") == ["q"]


def test_multi_query_fuses_lists() -> None:
    base = Base()
    out = QueryRewritingRetriever(
        base, Abbreviations({"CKD": "chronic kidney disease"}), Writer(), "multi"
    ).search("q CKD", 5)
    assert base.asked == ["q CKD chronic kidney disease", "v1", "v2"]
    assert [c.pmid for c in out] == [1, 2]  # chunk 1 found by two queries
    assert out[0].similarity == 0.51


def test_one_line_cleans_llm_decoration() -> None:
    assert _one_line('1. "Query: metformin colorectal cancer"') == "metformin colorectal cancer"
