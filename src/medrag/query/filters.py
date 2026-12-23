"""Filters read from the question (publication year, study type) and evidence-aware ordering.

Rules, not an LLM: they are instant, free, testable, and they fire only on explicit wording. A wrong filter is
worse than none, so the rules are deliberately narrow:

- Years only with a publication cue: "published since 2020", "studies from 2023 onward", "after 2019". A bare
  year ("the 2022-2023 survey", "patients treated in 2021") is about the study period, not the paper, and is
  ignored.
- Study type only when the question asks for that kind of evidence: "randomized controlled trials",
  "meta-analyses", "systematic reviews", "RCTs".

How a filter is applied (``mode``):
- ``hard``: the search only returns matching papers (a wrong filter removes the right paper entirely).
- ``soft``: search as usual over more candidates, then move matching chunks up ``boost`` places (a wrong
  filter only reorders).

Evidence-aware ordering moves systematic reviews, meta-analyses and randomized trials up ``evidence_boost``
places whatever the question says: higher-evidence papers win when relevance is close.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from medrag.index.retriever import Retriever, ScoredChunk, SearchFilter

FilterMode = Literal["off", "hard", "soft"]

_YEAR = r"((?:19|20)\d\d)"
_PUB_CUE = (
    r"(?:published|publications?|papers?|studies|articles?|trials?|literature|evidence|research)"
)
_YEAR_MIN = [
    re.compile(rf"\b{_PUB_CUE}\b[^.?]{{0,40}}?\b(?:since|after|from)\s+{_YEAR}", re.I),
    re.compile(rf"\b(?:since|after)\s+{_YEAR}\b[^.?]{{0,20}}?\b{_PUB_CUE}", re.I),
    re.compile(rf"\bfrom\s+{_YEAR}\s+onwards?\b", re.I),
]
_YEAR_MAX = [re.compile(rf"\b{_PUB_CUE}\b[^.?]{{0,40}}?\b(?:before|until|up to)\s+{_YEAR}", re.I)]
_YEAR_EXACT = [re.compile(rf"\b(?:published|publications?)\s+in\s+{_YEAR}\b", re.I)]
STUDY_TYPES: dict[str, re.Pattern[str]] = {
    "Randomized Controlled Trial": re.compile(
        r"\brandomi[sz]ed (?:controlled )?(?:clinical )?trials?\b|\bRCTs?\b", re.I
    ),
    "Meta-Analysis": re.compile(r"\bmeta-?analys[ie]s\b", re.I),
    "Systematic Review": re.compile(r"\bsystematic reviews?\b", re.I),
}  # fmt: skip
EVIDENCE_TYPES = frozenset({"Systematic Review", "Meta-Analysis", "Randomized Controlled Trial"})


@dataclass(frozen=True)
class Extracted:
    year_min: int | None = None
    year_max: int | None = None
    publication_types: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return self.year_min is None and self.year_max is None and not self.publication_types

    def merged_with(self, f: SearchFilter | None) -> SearchFilter:
        f = f or SearchFilter()
        return replace(
            f,
            year_min=f.year_min if f.year_min is not None else self.year_min,
            year_max=f.year_max if f.year_max is not None else self.year_max,
            publication_types=f.publication_types or self.publication_types,
        )

    def matches(self, chunk: ScoredChunk) -> bool:
        year = chunk.metadata.get("year")
        if isinstance(year, int):
            if self.year_min is not None and year < self.year_min:
                return False
            if self.year_max is not None and year > self.year_max:
                return False
        types = set(chunk.metadata.get("publication_types") or [])  # type: ignore[call-overload]
        return not self.publication_types or bool(types & set(self.publication_types))


def extract(question: str) -> Extracted:
    year_min = year_max = None
    for p in _YEAR_EXACT:
        if m := p.search(question):
            year_min = year_max = int(m.group(1))
    for p in _YEAR_MIN:
        if m := p.search(question):
            year_min = int(m.group(1))
    for p in _YEAR_MAX:
        if m := p.search(question):
            year_max = int(m.group(1)) - 1
    types = tuple(t for t, p in STUDY_TYPES.items() if p.search(question))
    return Extracted(year_min, year_max, types)


def promote(
    chunks: list[ScoredChunk], wanted: Callable[[ScoredChunk], bool], places: int
) -> list[ScoredChunk]:
    """Let every chunk for which ``wanted`` is true compete as if it were ``places`` positions higher: it
    goes ahead of the chunk that was ``places`` above it. The rest keep their order."""
    if places <= 0:
        return chunks
    keyed = [(i - places - 0.5 if wanted(c) else i, i, c) for i, c in enumerate(chunks)]
    return [c for _, _, c in sorted(keyed, key=lambda t: (t[0], t[1]))]


def is_high_evidence(chunk: ScoredChunk) -> bool:
    return bool(set(chunk.metadata.get("publication_types") or []) & EVIDENCE_TYPES)  # type: ignore[call-overload]


class MetadataRetriever:
    """Question filters (hard or soft) and evidence-aware ordering around any retriever."""

    def __init__(
        self,
        base: Retriever,
        mode: FilterMode = "off",
        boost: int = 5,
        evidence_boost: int = 0,
        depth: int = 50,
    ) -> None:
        self.base, self.mode, self.boost, self.evidence_boost, self.depth = (
            base,
            mode,
            boost,
            evidence_boost,
            depth,
        )
        self.last_extracted = Extracted()

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        ex = extract(query) if self.mode != "off" else Extracted()
        self.last_extracted = ex
        if self.mode == "hard" and not ex.empty:
            chunks = self.base.search(query, k, ex.merged_with(filters))
        elif (self.mode == "soft" and not ex.empty) or self.evidence_boost:
            chunks = self.base.search(query, max(k, self.depth), filters)
        else:
            return self.base.search(query, k, filters)
        if self.mode == "soft" and not ex.empty:
            chunks = promote(chunks, ex.matches, self.boost)
        if self.evidence_boost:
            chunks = promote(chunks, is_high_evidence, self.evidence_boost)
        return chunks[:k]

    def __getattr__(self, name: str):
        return getattr(self.base, name)
