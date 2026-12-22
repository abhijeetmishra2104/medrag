"""Query transformations before the first-stage search, as a ``Retriever`` wrapper.

- ``abbrev``: add the other form of known abbreviations (corpus dictionary, no model call).
- ``rewrite``: an LLM turns the question into a keyword-rich search query (synonyms, full names).
- ``hyde``: "Hypothetical Document Embeddings": an LLM writes a short fake abstract that would answer the
  question; we search with question + fake abstract, because it looks like the documents we want. Its facts
  may be wrong; only its vocabulary is used, never shown to the user.
- ``multi``: an LLM writes 3 differently worded queries; each is searched and the lists are merged by RRF.

The reranker (later stage) still reads the *original* question, so a bad rewrite can only change which
candidates are found, not how they are judged.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from medrag.index.hybrid import rrf
from medrag.index.retriever import Retriever, ScoredChunk, SearchFilter
from medrag.logs import get_logger

if TYPE_CHECKING:
    from medrag.llm.client import LLMClient
    from medrag.query.abbrev import Abbreviations

log = get_logger(__name__)

LLMMode = Literal["none", "rewrite", "hyde", "multi"]

SYSTEM = (
    "You help search a database of PubMed abstracts. You never answer medical questions for a person; you "
    "only produce search text."
)
PROMPTS = {
    "rewrite_v1": (
        "Rewrite this question as one search query for PubMed abstracts. Keep every specific term "
        "(drug, gene, disease, population, outcome, number). Add the most common synonyms and both the abbreviation "  # noqa: E501
        "and the full name of key terms. Output only the query on one line, no quotes, at most 40 words.\n\n"
        "Question: {question}"
    ),
    "hyde_v1": (
        "Write a short passage (about 100 words) in the style of a PubMed abstract that would answer this "
        "question. Use the technical vocabulary such an abstract would use. It is only used to find real "
        "abstracts, so plausible details are fine. Output only the passage.\n\nQuestion: {question}"
    ),
    "multi_v1": (
        "Write 3 different search queries for PubMed abstracts that would find papers answering this "
        "question. Vary the wording: one close to the question, one with synonyms and full names, one with "
        "the key terms only. Output exactly 3 lines, one query per line, no numbering.\n\nQuestion: {question}"  # noqa: E501
    ),
}


class LLMQueryWriter:
    """Calls the LLM (temperature 0, cached) for each transformation."""

    def __init__(self, client: LLMClient, max_tokens: int = 300) -> None:
        self.client, self.max_tokens = client, max_tokens

    def _ask(self, prompt_id: str, question: str) -> str:
        reply = self.client.generate(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPTS[prompt_id].format(question=question)},
            ],
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        return reply.text.strip()

    def rewrite(self, question: str) -> str:
        return _one_line(self._ask("rewrite_v1", question)) or question

    def hyde(self, question: str) -> str:
        return self._ask("hyde_v1", question)

    def multi(self, question: str) -> list[str]:
        lines = [_one_line(line) for line in self._ask("multi_v1", question).splitlines()]
        return [q for q in lines if q][:3]


def _one_line(text: str) -> str:
    text = text.strip().strip('"').strip()
    text = re.sub(r"^\s*(?:[-*\d.)]+\s*)?", "", text)
    text = text.strip().strip('"').strip()
    text = re.sub(r"^(?:search )?query:\s*", "", text, flags=re.I)
    return text.strip().strip('"').strip()


class QueryRewritingRetriever:
    """Transform the question, search with the result. ``search`` keeps the original question's meaning:
    on any LLM error it falls back to the plain question (logged), so the system still answers."""

    def __init__(
        self,
        base: Retriever,
        abbreviations: Abbreviations | None = None,
        writer: LLMQueryWriter | None = None,
        mode: LLMMode = "none",
        rrf_c: float = 60.0,
    ) -> None:
        self.base, self.abbreviations, self.writer, self.mode, self.rrf_c = (
            base,
            abbreviations,
            writer,
            mode,
            rrf_c,
        )
        self.last_queries: list[str] = []
        self.last_timings_ms: dict[str, float] = {}

    def queries(self, question: str) -> list[str]:
        """The search texts for this question (one, or several for ``multi``)."""
        out = [question]
        if self.writer is not None and self.mode != "none":
            try:
                if self.mode == "rewrite":
                    out = [self.writer.rewrite(question)]
                elif self.mode == "hyde":
                    out = [f"{question} {self.writer.hyde(question)}"]
                elif self.mode == "multi":
                    out = [question, *self.writer.multi(question)]
            except Exception as exc:  # an outage must not stop answering
                log.warning(
                    "query.rewrite_failed", extra={"fields": {"mode": self.mode, "error": str(exc)}}
                )
        if self.abbreviations is not None:
            out = [self.abbreviations.expand(q) for q in out]
        return out

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        t0 = time.perf_counter()
        qs = self.queries(query)
        t1 = time.perf_counter()
        self.last_queries = qs
        if len(qs) == 1:
            out = self.base.search(qs[0], k, filters)
        else:
            out = _fuse([self.base.search(q, k, filters) for q in qs], k, self.rrf_c)
        self.last_timings_ms = {
            "rewrite": round(1000 * (t1 - t0), 1),
            "first_stage": round(1000 * (time.perf_counter() - t1), 1),
        }
        return out

    def __getattr__(self, name: str):
        return getattr(self.base, name)


def _fuse(lists: Sequence[list[ScoredChunk]], k: int, c: float) -> list[ScoredChunk]:
    """RRF over several result lists of chunks; each chunk keeps its best dense similarity."""
    by_pid: dict[int, ScoredChunk] = {}
    for chunks in lists:
        for ch in chunks:
            prev = by_pid.get(ch.point_id)
            if prev is None or (ch.similarity or -1) > (prev.similarity or -1):
                by_pid[ch.point_id] = ch
    fused = rrf([[(ch.point_id, ch.score) for ch in chunks] for chunks in lists], c)[:k]
    import dataclasses

    return [dataclasses.replace(by_pid[pid], score=s) for pid, s in fused]
