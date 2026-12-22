"""Shared types for language-model calls.

A *provider* knows how to talk to one service (Groq, Ollama, ...). It does one thing: send a request and
return the reply. Everything else (cache, retries, rate limits, fallback) lives once in ``LLMClient``, so a
new provider is one small class.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    cached: bool = False
    finish_reason: str | None = None
    """Why the model stopped: "stop" (finished), "length" (hit ``max_tokens``), ... None if unknown."""


class LLMError(Exception):
    """A call failed and trying again will not help (bad key, bad request, unknown model)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status
        """HTTP status from the provider, when the failure came from an HTTP response."""


class RetryableError(LLMError):
    """A call failed in a way that may pass on a later try (rate limit, server error, timeout)."""

    def __init__(
        self, message: str, retry_after: float | None = None, status: int | None = None
    ) -> None:
        super().__init__(message, status=status)
        self.retry_after = retry_after
        """Seconds the provider asked us to wait, from its ``Retry-After`` header, if any."""


class Provider(Protocol):
    """One language-model service. Implementations make exactly one attempt per call."""

    name: str
    model: str

    def generate(self, messages: list[Message], params: dict[str, Any]) -> LLMResponse: ...

    def stream(self, messages: list[Message], params: dict[str, Any]) -> Iterator[str]: ...


def status_error(provider: str, status: int, body: str, retry_after: str | None) -> LLMError:
    """Turn an HTTP error status into the right error type.

    429 (too many requests), 408 (timeout) and 5xx (server trouble) are worth retrying; other 4xx are not.
    """
    message = f"{provider} returned HTTP {status}: {body[:300]}"
    if status in (408, 409, 429) or status >= 500:
        wait: float | None = None
        if retry_after:
            try:
                wait = float(retry_after)
            except ValueError:
                wait = None
        return RetryableError(message, retry_after=wait, status=status)
    return LLMError(message, status=status)
