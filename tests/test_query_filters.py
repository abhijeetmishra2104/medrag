"""Filter rules from question wording, and ordering helpers."""

from __future__ import annotations

import pytest

from medrag.index.retriever import ScoredChunk, SearchFilter
from medrag.query.filters import Extracted, MetadataRetriever, extract, promote

RCT, MA, SR = "Randomized Controlled Trial", "Meta-Analysis", "Systematic Review"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (
            "What do randomized controlled trials show about statins?",
            Extracted(publication_types=(RCT,)),
        ),
        ("Evidence from RCTs on vitamin D and falls", Extracted(publication_types=(RCT,))),
        (
            "In a meta-analysis of randomised trials on varices, which drug won?",
            Extracted(publication_types=(RCT, MA)),
        ),
        ("What did systematic reviews conclude?", Extracted(publication_types=(SR,))),
        ("Studies published since 2020 on long COVID", Extracted(year_min=2020)),
        ("What research from 2023 onward covers GLP-1?", Extracted(year_min=2023)),
        (
            "trials published before 2021 on aspirin",
            Extracted(year_max=2020),
        ),
        ("papers published in 2024 about sepsis", Extracted(year_min=2024, year_max=2024)),
        # study-period years are not publication filters
        (
            "Did the 2022-2023 Korea National Health and Nutrition Examination Survey show X?",
            Extracted(),
        ),
        ("What share of patients treated in 2021 had infections?", Extracted()),
        ("What do recent studies say about sleep?", Extracted()),
        ("Is a randomized design better?", Extracted()),
    ],
)
def test_extract(question: str, expected: Extracted) -> None:
    assert extract(question) == expected


def _c(pmid: int, types: list[str], year: int = 2025) -> ScoredChunk:
    return ScoredChunk(f"{pmid}-0", pmid, 1.0, "", "", {"publication_types": types, "year": year})


CHUNKS = [
    _c(1, ["Journal Article"]),
    _c(2, ["Review"]),
    _c(3, [RCT]),
    _c(4, ["Journal Article"]),
    _c(5, [SR]),
]


def test_promote_moves_matches_up_by_places() -> None:
    out = promote(CHUNKS, lambda c: c.pmid in (3, 5), 2)
    assert [c.pmid for c in out] == [3, 1, 2, 5, 4]  # 3 passes 1 and 2; 5 passes 4 only


class Base:
    def __init__(self):
        self.calls = []

    def search(self, query, k=10, filters=None):
        self.calls.append((k, filters))
        return CHUNKS[:k]


def test_hard_soft_and_evidence_modes() -> None:
    q = "What do randomized controlled trials show?"
    b = Base()
    MetadataRetriever(b, "hard").search(q, 3)
    assert b.calls[-1] == (3, SearchFilter(publication_types=(RCT,)))
    b = Base()
    out = MetadataRetriever(b, "soft", boost=5, depth=5).search(q, 2)
    assert b.calls[-1] == (5, None) and [c.pmid for c in out] == [3, 1]
    b = Base()
    out = MetadataRetriever(b, "off", evidence_boost=4, depth=5).search("anything", 2)
    assert [c.pmid for c in out] == [3, 5]  # RCT (rank 3) and SR (rank 5) both move ahead of 1
    b = Base()
    MetadataRetriever(b, "hard").search("knee pain", 3)
    assert b.calls[-1] == (3, None)  # nothing extracted: plain search
