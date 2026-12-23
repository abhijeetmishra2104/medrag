"""Retry with exponential backoff, and a client-side rate limiter.

Both take their clock and sleep function as arguments so tests run instantly and without a network.
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from medrag.llm.base import RetryableError
from medrag.logs import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0

    def delay(self, attempt: int, rng: random.Random | None = None) -> float:
        """Wait before try number ``attempt + 1`` (``attempt`` counts from 1).

        Exponential with "full jitter": a random value between 0 and base * 2**(attempt-1), capped. The
        randomness stops many clients that failed together from retrying together.
        """
        ceiling = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        return (rng or random).uniform(0, ceiling)


def call_with_retry[T](
    fn: Callable[[], T],
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    label: str = "llm",
) -> T:
    """Run ``fn``; on ``RetryableError`` wait and try again, up to ``policy.max_attempts`` tries.

    Errors that are not retryable (bad key, bad request) are raised at once. If the provider sent a
    ``Retry-After`` time, we wait at least that long.
    """
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except RetryableError as exc:
            if attempt == policy.max_attempts:
                raise
            wait = policy.delay(attempt, rng)
            if exc.retry_after is not None:
                wait = max(wait, min(exc.retry_after, policy.max_delay_s))
            log.warning(
                "llm.retry",
                extra={
                    "fields": {
                        "call": label,
                        "attempt": attempt,
                        "wait_s": round(wait, 2),
                        "error": str(exc)[:120],
                    }
                },
            )
            sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


class RateLimiter:
    """Token bucket: on average at most ``per_minute`` units per minute, with bursts up to ``burst``.

    The bucket holds tokens; each call takes ``cost`` of them (1 for a request; an estimated token count
    for a tokens-per-minute cap). Tokens refill at a steady rate. When the bucket is short, the caller
    sleeps until enough tokens have arrived. This keeps us under a provider's free-tier cap before the
    provider has to say no.
    """

    def __init__(
        self,
        per_minute: float,
        burst: float = 1,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rate = per_minute / 60.0
        self.capacity = float(max(1, burst))
        self._tokens = self.capacity
        self._clock = clock
        self._sleep = sleep
        self._last = clock()
        self._lock = threading.Lock()

    def expected_wait(self, cost: float = 1.0) -> float:
        """Seconds :meth:`acquire` would sleep for ``cost`` right now (takes nothing)."""
        cost = min(cost, self.capacity)
        with self._lock:
            tokens = min(self.capacity, self._tokens + (self._clock() - self._last) * self.rate)
            return 0.0 if tokens >= cost else (cost - tokens) / self.rate

    def acquire(self, cost: float = 1.0) -> float:
        """Take ``cost`` tokens, sleeping if needed. Returns how long we slept."""
        cost = min(cost, self.capacity)  # a single huge call must still be allowed through
        with self._lock:
            now = self._clock()
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
            self._last = now
            if self._tokens >= cost:
                self._tokens -= cost
                return 0.0
            wait = (cost - self._tokens) / self.rate
            self._sleep(wait)
            self._tokens = 0.0
            self._last = self._clock()
            return wait
