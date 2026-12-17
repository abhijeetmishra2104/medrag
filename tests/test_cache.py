from __future__ import annotations

from pathlib import Path

from medrag.llm.base import LLMResponse
from medrag.llm.cache import LLMCache, cache_key

MSGS = [{"role": "user", "content": "hi"}]


def test_key_ignores_dict_order_and_none_params() -> None:
    a = cache_key("groq", "m", MSGS, {"temperature": 0.0, "max_tokens": 5})
    b = cache_key("groq", "m", MSGS, {"max_tokens": 5, "temperature": 0.0, "seed": None})
    assert a == b
    assert len(a) == 64  # SHA-256 in hex


def test_key_changes_with_every_input_that_changes_the_reply() -> None:
    base = cache_key("groq", "m", MSGS, {"temperature": 0.0})
    variants = [
        cache_key("ollama", "m", MSGS, {"temperature": 0.0}),
        cache_key("groq", "m2", MSGS, {"temperature": 0.0}),
        cache_key("groq", "m", [{"role": "user", "content": "hi!"}], {"temperature": 0.0}),
        cache_key("groq", "m", [{"role": "system", "content": "hi"}], {"temperature": 0.0}),
        cache_key("groq", "m", MSGS, {"temperature": 0.7}),
        cache_key("groq", "m", MSGS, {"temperature": 0.0}, extra={"reasoning_effort": "low"}),
    ]
    assert len({base, *variants}) == len(variants) + 1


def test_put_get_roundtrip_and_counters(tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "c.sqlite")
    key = cache_key("p", "m", MSGS, {})
    assert cache.get(key) is None
    reply = LLMResponse("hello", "p", "m", usage={"total_tokens": 3}, finish_reason="stop")
    cache.put(key, {"messages": MSGS}, reply)
    hit = cache.get(key)
    assert hit is not None and hit.text == "hello" and hit.cached is True
    assert hit.usage == {"total_tokens": 3}
    assert hit.finish_reason == "stop"
    assert (cache.stats.hits, cache.stats.misses) == (1, 1)
    assert cache.stats.hit_rate == 0.5


def test_cache_survives_reopening(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "c.sqlite"
    first = LLMCache(path)
    first.put("k", {}, LLMResponse("stored", "p", "m"))
    first.close()
    second = LLMCache(path)
    hit = second.get("k")
    assert hit is not None and hit.text == "stored"
    assert len(second) == 1
