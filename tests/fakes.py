"""Test doubles."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from medrag.llm.base import LLMResponse, Message


class FakeProvider:
    """Provider that never touches the network. ``script`` lists what each call does:
    a string is returned as the reply, an exception is raised."""

    def __init__(self, script: list[Any] | None = None, name: str = "fake", model: str = "m1"):
        self.name = name
        self.model = model
        self.script = list(script or [])
        self.calls: list[tuple[list[Message], dict[str, Any]]] = []

    def _next(self) -> str:
        item = self.script.pop(0) if self.script else "default reply"
        if isinstance(item, Exception):
            raise item
        return item

    def generate(self, messages: list[Message], params: dict[str, Any]) -> LLMResponse:
        self.calls.append((messages, params))
        return LLMResponse(text=self._next(), provider=self.name, model=self.model)

    def stream(self, messages: list[Message], params: dict[str, Any]) -> Iterator[str]:
        self.calls.append((messages, params))
        words = self._next().split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "
