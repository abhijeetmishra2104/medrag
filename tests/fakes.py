"""Test doubles."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from medrag.index.retriever import ScoredChunk, SearchFilter
from medrag.llm.base import LLMResponse, Message


class FakeProvider:
    """Provider that never touches the network. ``script`` lists what each call does:
    a string is returned as the reply, an ``LLMResponse`` is returned as it is, an exception is raised."""

    def __init__(self, script: list[Any] | None = None, name: str = "fake", model: str = "m1"):
        self.name = name
        self.model = model
        self.script = list(script or [])
        self.calls: list[tuple[list[Message], dict[str, Any]]] = []

    def _next(self) -> str | LLMResponse:
        item = self.script.pop(0) if self.script else "default reply"
        if isinstance(item, Exception):
            raise item
        return item

    def generate(self, messages: list[Message], params: dict[str, Any]) -> LLMResponse:
        self.calls.append((messages, params))
        item = self._next()
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(text=item, provider=self.name, model=self.model, finish_reason="stop")

    def stream(self, messages: list[Message], params: dict[str, Any]) -> Iterator[str]:
        self.calls.append((messages, params))
        item = self._next()
        words = (item.text if isinstance(item, LLMResponse) else item).split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "


def chunk(
    pmid: int,
    score: float,
    text: str = "",
    index: int = 0,
    n_chunks: int = 1,
    title: str | None = None,
    **meta: Any,
) -> ScoredChunk:
    """A retrieved chunk with sensible metadata, for tests."""
    metadata: dict[str, object] = {
        "journal": "J Test",
        "year": 2025,
        "publication_types": ["Journal Article"],
        "chunk_index": index,
        "n_chunks": n_chunks,
        **meta,
    }
    return ScoredChunk(
        chunk_id=f"{pmid}-{index}",
        pmid=pmid,
        score=score,
        title=title or f"Title of paper {pmid}",
        text=text or f"Abstract of paper {pmid}.",
        metadata=metadata,
    )


class FakeRetriever:
    """Returns a fixed list of chunks (best ``k``) and records every query."""

    def __init__(self, chunks: list[ScoredChunk] | None = None) -> None:
        self.chunks = list(chunks or [])
        self.queries: list[tuple[str, int, SearchFilter | None]] = []

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        self.queries.append((query, k, filters))
        return sorted(self.chunks, key=lambda c: c.score, reverse=True)[:k]
