"""Circuit breakers, the language-model fallback chain, and per-client rate limiting.

**Circuit breaker.** After ``failures`` consecutive failures a provider is skipped ("open") for
``reset_after_s`` seconds; then one trial request is let through ("half-open"): success closes the breaker,
failure opens it again. A provider that is down costs one fast skip instead of a timeout per request.

**Fallback chain.** Providers are tried in order (for example Groq → NVIDIA → Gemini), skipping open
breakers. A provider may fail only before its first token: once text has reached the user, switching
models mid-answer would mix two answers, so a failure after that ends the stream with an error. If every
provider fails, the service still returns the retrieved sources, without an answer (graceful degradation).

**Rate limiting.** A token bucket per client (API key or IP address) protects the free-tier LLM quota.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any

from medrag.llm.base import LLMError, Message


class CircuitBreaker:
    def __init__(
        self, failures: int = 3, reset_after_s: float = 60.0, clock=time.monotonic
    ) -> None:
        self.max_failures, self.reset_after_s, self.clock = failures, reset_after_s, clock
        self.failures = 0
        self.opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if self.clock() - self.opened_at >= self.reset_after_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        return self.state != "open"

    def success(self) -> None:
        with self._lock:
            self.failures, self.opened_at = 0, None

    def failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.max_failures or self.opened_at is not None:
                self.opened_at = self.clock()


class AllProvidersFailed(LLMError):
    """Every provider in the chain failed or was skipped."""


class ProviderChain:
    """Streams a reply from the first provider that works. ``clients`` have ``.name`` and ``.stream``."""

    def __init__(
        self,
        clients: Sequence[Any],
        breakers: dict[str, CircuitBreaker] | None = None,
        max_wait_s: float = 5.0,
    ):
        self.clients = list(clients)
        self.max_wait_s = max_wait_s
        self.breakers = breakers or {c.name: CircuitBreaker() for c in self.clients}
        self.last_provider: str | None = None
        self.errors: list[str] = []

    def stream(
        self, messages: list[Message], *, use_cache: bool = True, **params: Any
    ) -> Iterator[str]:
        self.errors = []
        for client in self._order(messages, params):
            breaker = self.breakers[client.name]
            if not breaker.allow():
                self.errors.append(f"{client.name}: skipped (circuit open)")
                continue
            pieces = client.stream(messages, use_cache=use_cache, **params)
            try:
                first = next(pieces, None)
            except LLMError as exc:
                breaker.failure()
                self.errors.append(f"{client.name}: {exc}")
                continue
            except Exception as exc:  # network or parsing failure in a provider
                breaker.failure()
                self.errors.append(f"{client.name}: {type(exc).__name__}: {exc}")
                continue
            self.last_provider = client.name
            if first is not None:
                yield first
            try:
                yield from pieces
            except Exception:
                breaker.failure()
                raise
            breaker.success()
            return
        raise AllProvidersFailed("; ".join(self.errors) or "no language model configured")

    def _order(self, messages: list[Message], params: dict[str, Any]) -> list[Any]:
        """Providers in configured order, except that one whose own rate limiter would make us wait more
        than ``max_wait_s`` (for example Groq's 8,000 tokens per minute after two answers) moves behind
        the providers that can start now. If all must wait, the shortest wait goes first."""
        waits = []
        for i, c in enumerate(self.clients):
            est = getattr(c, "expected_wait", None)
            try:
                w = float(est(messages, params)) if est is not None else 0.0
            except Exception:  # an estimate must never block an answer
                w = 0.0
            waits.append((w > self.max_wait_s, w if w > self.max_wait_s else 0.0, i, c))
        waits.sort(key=lambda t: (t[0], t[1], t[2]))
        for late, w, _, c in waits:
            if late:
                self.errors.append(f"{c.name}: moved back (own rate limit, about {w:.0f} s wait)")
        return [t[3] for t in waits]

    def states(self) -> dict[str, str]:
        return {name: b.state for name, b in self.breakers.items()}


class RateLimiter:
    """Token bucket per client: ``per_minute`` requests, refilled continuously, bursts up to ``burst``."""

    def __init__(self, per_minute: float, burst: int | None = None, clock=time.monotonic) -> None:
        self.rate = per_minute / 60.0
        self.burst = float(burst if burst is not None else max(1, int(per_minute)))
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, client: str) -> float:
        """0 if the request may go ahead (and takes a token), else the seconds to wait."""
        with self._lock:
            now = self.clock()
            tokens, last = self._buckets.get(client, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[client] = (tokens - 1, now)
                return 0.0
            self._buckets[client] = (tokens, now)
            return (1 - tokens) / self.rate if self.rate > 0 else float("inf")


class DailyCap:
    """At most ``limit`` uses per UTC day, for a public demo that lives on free language-model quotas.

    The count is in memory: a restart resets it, which is acceptable for a soft protection (the providers
    have their own hard limits behind it).
    """

    def __init__(self, limit: int, clock: Any = time.time) -> None:
        self.limit = limit
        self.clock = clock
        self._day = self._today()
        self.used = 0
        self._lock = threading.Lock()

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(self.clock()))

    def take(self) -> bool:
        """Use one unit if any is left today."""
        with self._lock:
            today = self._today()
            if today != self._day:
                self._day, self.used = today, 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True

    @property
    def remaining(self) -> int:
        with self._lock:
            return self.limit if self._today() != self._day else max(0, self.limit - self.used)
