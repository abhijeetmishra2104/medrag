from __future__ import annotations

from pathlib import Path

import pytest

from medrag.llm.base import LLMError, RetryableError
from medrag.llm.cache import LLMCache
from medrag.llm.client import LLMClient, build_client, estimate_tokens
from medrag.llm.retry import RetryPolicy
from tests.fakes import FakeProvider


def make(tmp_path: Path, provider: FakeProvider, **kw) -> LLMClient:
    kw.setdefault("cache", LLMCache(tmp_path / "c.sqlite"))
    kw.setdefault("retry", RetryPolicy(max_attempts=3))
    kw.setdefault("sleep", lambda s: None)
    return LLMClient(provider, **kw)


def test_same_prompt_twice_hits_cache_and_skips_network(tmp_path: Path) -> None:
    provider = FakeProvider(["first answer", "second answer"])
    client = make(tmp_path, provider, defaults={"temperature": 0.0})
    a = client.generate("Say hello")
    b = client.generate("Say hello")
    assert a.text == b.text == "first answer"
    assert b.cached is True
    assert len(provider.calls) == 1
    assert client.network_calls == 1
    assert (client.cache.stats.hits, client.cache.stats.misses) == (1, 1)


def test_cache_is_shared_across_client_instances(tmp_path: Path) -> None:
    cache_path = tmp_path / "shared.sqlite"
    make(tmp_path, FakeProvider(["stored"]), cache=LLMCache(cache_path)).generate("q")
    later_provider = FakeProvider(["should not be used"])
    later = make(tmp_path, later_provider, cache=LLMCache(cache_path))
    assert later.generate("q").text == "stored"
    assert later_provider.calls == []


def test_different_params_are_different_cache_entries(tmp_path: Path) -> None:
    provider = FakeProvider(["cold", "warm"])
    client = make(tmp_path, provider)
    assert client.generate("q", temperature=0.0).text == "cold"
    assert client.generate("q", temperature=0.9).text == "warm"
    assert len(provider.calls) == 2


def test_use_cache_false_forces_a_fresh_call(tmp_path: Path) -> None:
    provider = FakeProvider(["one", "two"])
    client = make(tmp_path, provider)
    client.generate("q")
    assert client.generate("q", use_cache=False).text == "two"
    assert len(provider.calls) == 2


def test_empty_reply_is_not_cached(tmp_path: Path) -> None:
    provider = FakeProvider(["", "real"])
    client = make(tmp_path, provider)
    client.generate("q")
    assert client.generate("q").text == "real"


def test_defaults_are_sent_and_call_params_win(tmp_path: Path) -> None:
    provider = FakeProvider()
    client = make(tmp_path, provider, defaults={"temperature": 0.0, "max_tokens": 100})
    client.generate("q", max_tokens=5)
    assert provider.calls[0][1] == {"temperature": 0.0, "max_tokens": 5}


def test_temporary_errors_are_retried(tmp_path: Path) -> None:
    provider = FakeProvider([RetryableError("429"), "ok"])
    assert make(tmp_path, provider).generate("q").text == "ok"
    assert len(provider.calls) == 2


def test_permanent_error_surfaces_without_fallback(tmp_path: Path) -> None:
    backup = FakeProvider(["backup"], name="backup")
    client = make(tmp_path, FakeProvider([LLMError("401")]), fallback=make(tmp_path, backup))
    with pytest.raises(LLMError, match="401"):
        client.generate("q")
    assert backup.calls == []  # a bad key is a bug to fix, not an outage to route around


def test_outage_falls_back_to_second_provider(tmp_path: Path) -> None:
    main = FakeProvider([RetryableError("503")] * 3, name="main")
    backup = FakeProvider(["from backup"], name="backup")
    client = make(tmp_path, main, fallback=make(tmp_path, backup))
    response = client.generate("q")
    assert response.text == "from backup"
    assert response.provider == "backup"
    assert len(main.calls) == 3
    assert client.total_network_calls == 4


def test_stream_yields_pieces_and_then_caches(tmp_path: Path) -> None:
    provider = FakeProvider(["one two three"])
    client = make(tmp_path, provider)
    assert list(client.stream("q")) == ["one ", "two ", "three"]
    assert list(client.stream("q")) == ["one two three"]  # cache hit comes back whole
    assert len(provider.calls) == 1
    assert client.generate("q").text == "one two three"  # stream and generate share entries


def test_stream_retries_before_first_piece(tmp_path: Path) -> None:
    provider = FakeProvider([RetryableError("429"), "ok then"])
    assert "".join(make(tmp_path, provider).stream("q")) == "ok then"
    assert len(provider.calls) == 2


def test_token_estimate_counts_prompt_and_reply_budget() -> None:
    msgs = [{"role": "user", "content": "x" * 400}]
    assert estimate_tokens(msgs, {"max_tokens": 100}) == 200


def test_build_client_from_settings(tmp_path: Path) -> None:
    from medrag.config import load_settings

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"llm:\n  provider: ollama\n  cache:\n    path: {tmp_path / 'x.sqlite'}\n")
    client = build_client(load_settings(config_path=cfg, env_file=None))
    assert client.name == "ollama/qwen3:4b-instruct"
    assert client.fallback is None  # fallback is ollama itself
    assert client.token_limiter is None


def test_build_client_needs_key_for_hosted_provider(tmp_path: Path) -> None:
    from medrag.config import load_settings

    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        build_client(load_settings(config_path=tmp_path / "none.yaml", env_file=None))


def test_time_spent_waiting_for_the_token_limiter_is_recorded(tmp_path: Path) -> None:
    from medrag.llm.retry import RateLimiter

    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    # 600 tokens a minute = 10 a second, bucket of 200. Each call costs about 100 + 50 = 150 tokens.
    limiter = RateLimiter(600, burst=200, clock=lambda: now[0], sleep=sleep)
    client = make(tmp_path, FakeProvider(["a", "b"]), cache=None, token_limiter=limiter)
    client.generate("x" * 400, max_tokens=50)
    assert client.last_wait_s == 0.0  # the bucket was full
    client.generate("y" * 400, max_tokens=50)
    assert client.last_wait_s == pytest.approx(10.0)  # 50 left, 100 more needed at 10 a second
    assert slept == [pytest.approx(10.0)]


def test_build_client_uses_all_groq_keys_and_scales_rate_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medrag.config import load_settings

    monkeypatch.setenv("GROQ_API_KEY", "k1")
    monkeypatch.setenv("GROQ_API_KEY_2", "k2")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"llm:\n  fallback: null\n  cache:\n    path: {tmp_path / 'x.sqlite'}\n")
    client = build_client(load_settings(config_path=cfg, env_file=None))
    assert client.provider.key_count == 2
    assert client.limiter.rate == pytest.approx(60 / 60)
    assert client.token_limiter is not None
    assert client.token_limiter.capacity == 16000
