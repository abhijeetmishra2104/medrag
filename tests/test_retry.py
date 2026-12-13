from __future__ import annotations

import random

import pytest

from medrag.llm.base import LLMError, RetryableError
from medrag.llm.retry import RateLimiter, RetryPolicy, call_with_retry


def flaky(failures: list[Exception], result: str = "ok"):
    calls = {"n": 0}

    def fn() -> str:
        calls["n"] += 1
        if failures:
            raise failures.pop(0)
        return result

    return fn, calls


def test_retries_temporary_errors_then_succeeds(no_sleep: list[float]) -> None:
    fn, calls = flaky([RetryableError("429"), RetryableError("503")])
    policy = RetryPolicy(max_attempts=5, base_delay_s=1.0, max_delay_s=30.0)
    assert call_with_retry(fn, policy, sleep=no_sleep.append) == "ok"
    assert calls["n"] == 3
    assert len(no_sleep) == 2


def test_permanent_error_is_not_retried(no_sleep: list[float]) -> None:
    fn, calls = flaky([LLMError("401 bad key")])
    with pytest.raises(LLMError, match="bad key"):
        call_with_retry(fn, RetryPolicy(), sleep=no_sleep.append)
    assert calls["n"] == 1
    assert no_sleep == []


def test_gives_up_after_max_attempts(no_sleep: list[float]) -> None:
    fn, calls = flaky([RetryableError(f"fail {i}") for i in range(10)])
    with pytest.raises(RetryableError, match="fail 2"):
        call_with_retry(fn, RetryPolicy(max_attempts=3), sleep=no_sleep.append)
    assert calls["n"] == 3
    assert len(no_sleep) == 2  # no wait after the last failure


def test_backoff_grows_exponentially_and_is_capped() -> None:
    policy = RetryPolicy(base_delay_s=1.0, max_delay_s=5.0)

    class Top(random.Random):  # always picks the top of the jitter range
        def uniform(self, a: float, b: float) -> float:
            return b

    assert [policy.delay(n, Top()) for n in range(1, 6)] == [1.0, 2.0, 4.0, 5.0, 5.0]
    rng = random.Random(0)
    assert all(0 <= policy.delay(3, rng) <= 4.0 for _ in range(100))


def test_retry_after_header_is_respected(no_sleep: list[float]) -> None:
    fn, _ = flaky([RetryableError("429", retry_after=7.0)])
    call_with_retry(fn, RetryPolicy(base_delay_s=0.1), sleep=no_sleep.append)
    assert no_sleep[0] >= 7.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_rate_limiter_spaces_out_calls() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_minute=30, clock=clock, sleep=clock.sleep)  # one call per 2 s
    waits = [limiter.acquire() for _ in range(4)]
    assert waits[0] == 0.0
    assert waits[1:] == pytest.approx([2.0, 2.0, 2.0])
    assert clock.now == pytest.approx(6.0)


def test_rate_limiter_refills_while_idle() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_minute=60, burst=3, clock=clock, sleep=clock.sleep)
    assert [limiter.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]  # burst
    clock.now += 10  # idle long enough to refill fully
    assert [limiter.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]


def test_token_budget_waits_for_large_calls() -> None:
    clock = FakeClock()
    limiter = RateLimiter(per_minute=8000, burst=8000, clock=clock, sleep=clock.sleep)
    assert limiter.acquire(6000) == 0.0
    assert limiter.acquire(6000) == pytest.approx(4000 / (8000 / 60))  # 30 s
    assert limiter.acquire(50_000) > 0  # bigger than the whole budget: waits, never blocks forever
