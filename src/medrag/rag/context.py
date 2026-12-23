"""Turn retrieved chunks into the numbered passages the model reads.

Three jobs:

1. **One passage per paper.** A long paper is stored as several chunks, and two of them can both be
   retrieved. They are merged into one passage (in their original order, with the repeated overlap
   sentence removed), so the model sees each paper once and cites it with one number.
2. **A token budget.** Passages are added best paper first until the budget or ``max_passages`` is
   reached. A merged passage that does not fit falls back to its best chunk alone.
3. **Order.** ``score`` keeps the best paper first. ``edges`` puts the best papers at the start and the
   end and the weakest in the middle, because models read the middle of a long prompt least carefully.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from medrag.index.retriever import ScoredChunk

CHARS_PER_TOKEN = 4
"""English text averages about 4 characters per token for modern tokenizers. Used only for budgeting."""


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


@dataclass
class Passage:
    """One paper as the model sees it. ``number`` is what the model cites: ``[number]``."""

    number: int
    pmid: int
    title: str
    text: str
    score: float
    """Best retrieval score among this paper's chunks."""
    chunk_ids: list[str]
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.title) + estimate_tokens(self.text)

    @property
    def journal(self) -> str:
        return str(self.metadata.get("journal") or "")

    @property
    def year(self) -> int | None:
        year = self.metadata.get("year")
        return int(year) if isinstance(year, int) else None

    @property
    def study_types(self) -> list[str]:
        """Publication types worth showing ("Randomized Controlled Trial", "Meta-Analysis", ...)."""
        types = self.metadata.get("publication_types") or []
        return [str(t) for t in types if t != "Journal Article"]  # type: ignore[attr-defined]

    @property
    def url(self) -> str:
        return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"


def merge_texts(first: str, second: str, max_overlap_words: int = 120) -> str:
    """Join two neighbouring chunks, dropping the words they share at the seam.

    Chunk ``i + 1`` starts with the last sentence of chunk ``i`` (the chunker's overlap), so a plain join
    would repeat that sentence.
    """
    a, b = first.split(), second.split()
    for n in range(min(len(a), len(b), max_overlap_words), 0, -1):
        if a[-n:] == b[:n]:
            return " ".join(a + b[n:])
    return " ".join(a + b)


def _paper_text(chunks: list[ScoredChunk]) -> str:
    """Text of one paper from its retrieved chunks, in reading order."""
    ordered = sorted(chunks, key=lambda c: int(c.metadata.get("chunk_index", 0)))  # type: ignore[call-overload]
    text = ordered[0].text
    previous = int(ordered[0].metadata.get("chunk_index", 0))  # type: ignore[call-overload]
    for chunk in ordered[1:]:
        index = int(chunk.metadata.get("chunk_index", 0))  # type: ignore[call-overload]
        # Neighbours share an overlap sentence; a gap means part of the paper was not retrieved.
        adjacent = index == previous + 1
        text = merge_texts(text, chunk.text) if adjacent else f"{text} [...] {chunk.text}"
        previous = index
    return text


def group_by_paper(chunks: Sequence[ScoredChunk]) -> list[list[ScoredChunk]]:
    """Chunks grouped by PMID. Groups keep the rank of their best chunk; inside, best chunk first."""
    groups: dict[int, list[ScoredChunk]] = {}
    for c in sorted(chunks, key=lambda c: c.score, reverse=True):
        groups.setdefault(c.pmid, []).append(c)
    return list(groups.values())


def order_edges(items: list[Passage]) -> list[Passage]:
    """Best items at both ends, weakest in the middle: ranks 1, 3, 5, ... then ..., 6, 4, 2."""
    return items[0::2] + items[1::2][::-1]


@dataclass(frozen=True)
class ContextConfig:
    max_passages: int = 6
    context_tokens: int = 2500
    order: str = "score"


def build_context(chunks: Sequence[ScoredChunk], cfg: ContextConfig) -> list[Passage]:
    """Numbered passages (1, 2, ...) that fit the budget, one per paper."""
    chosen: list[Passage] = []
    used = 0
    for group in group_by_paper(chunks):
        if len(chosen) == cfg.max_passages:
            break
        best = group[0]
        candidates = [group, [best]] if len(group) > 1 else [group]
        for option in candidates:
            p = Passage(
                number=0,
                pmid=best.pmid,
                title=best.title,
                text=_paper_text(option),
                score=best.score,
                chunk_ids=[c.chunk_id for c in option],
                metadata=dict(best.metadata),
            )
            if used + p.tokens <= cfg.context_tokens:
                chosen.append(p)
                used += p.tokens
                break
        else:
            continue  # this paper does not fit even as one chunk; a shorter one further down may
    if cfg.order == "edges":
        chosen = order_edges(chosen)
    for i, p in enumerate(chosen, 1):
        p.number = i
    return chosen
