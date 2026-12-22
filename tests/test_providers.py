"""Provider request/response handling, with HTTP mocked by httpx.MockTransport (no network)."""

from __future__ import annotations

import json

import httpx
import pytest

from medrag.config import ProviderSettings
from medrag.llm.base import LLMError, RetryableError
from medrag.llm.providers import OllamaProvider, OpenAICompatibleProvider, RotatingKeyProvider

MSGS = [{"role": "user", "content": "hi"}]


def openai_provider(handler, **settings) -> OpenAICompatibleProvider:
    ps = ProviderSettings(
        base_url="https://api.test/v1", model="m", api_key_name="groq_api_key", **settings
    )
    http = httpx.Client(base_url="https://api.test/v1/", transport=httpx.MockTransport(handler))
    return OpenAICompatibleProvider("test", ps, api_key="k", http=http)


def test_openai_generate_sends_standard_body_and_parses_reply() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "queue_time": 0.01},
            },
        )

    p = openai_provider(handler, extra_body={"reasoning_effort": "low"})
    r = p.generate(MSGS, {"temperature": 0.0, "max_tokens": 9, "unknown": 1, "seed": None})
    assert r.text == "hello"
    assert r.usage == {"prompt_tokens": 3, "completion_tokens": 1}
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["body"] == {
        "model": "m",
        "messages": MSGS,
        "stream": False,
        "temperature": 0.0,
        "max_tokens": 9,
        "reasoning_effort": "low",
    }


def test_openai_generate_keeps_finish_reason_reasoning_tokens_and_response_format() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "cut"}, "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 9,
                    "completion_tokens_details": {"reasoning_tokens": 7},
                },
            },
        )

    p = openai_provider(handler)
    r = p.generate(MSGS, {"response_format": {"type": "json_object"}})
    assert r.finish_reason == "length"
    assert r.usage == {"prompt_tokens": 3, "completion_tokens": 9, "reasoning_tokens": 7}
    assert seen["body"]["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    ("status", "error"),
    [(429, RetryableError), (503, RetryableError), (401, LLMError), (400, LLMError)],
)
def test_http_status_maps_to_error_type(status: int, error: type[Exception]) -> None:
    p = openai_provider(lambda r: httpx.Response(status, headers={"retry-after": "4"}, text="no"))
    with pytest.raises(error) as info:
        p.generate(MSGS, {})
    assert type(info.value) is error
    if error is RetryableError:
        assert info.value.retry_after == 4.0


def test_network_failure_is_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(RetryableError, match="network"):
        openai_provider(handler).generate(MSGS, {})


def test_openai_stream_parses_server_sent_events() -> None:
    events = [
        ": keep-alive comment",
        "",
        'data: {"choices":[{"delta":{"role":"assistant"}}]}',
        'data: {"choices":[{"delta":{"content":"Hel"}}]}',
        'data: {"choices":[{"delta":{"content":"lo"}}]}',
        'data: {"choices":[]}',
        "data: [DONE]",
    ]
    p = openai_provider(lambda r: httpx.Response(200, text="\n".join(events)))
    assert list(p.stream(MSGS, {})) == ["Hel", "lo"]


def test_missing_key_is_reported_clearly() -> None:
    ps = ProviderSettings(base_url="https://x", model="m", api_key_name="groq_api_key")
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        OpenAICompatibleProvider("groq", ps, api_key=None)


def ollama_provider(handler, **settings) -> OllamaProvider:
    ps = ProviderSettings(kind="ollama", base_url="http://ollama.test", model="qwen", **settings)
    http = httpx.Client(base_url="http://ollama.test/", transport=httpx.MockTransport(handler))
    return OllamaProvider("ollama", ps, http=http)


def test_ollama_maps_params_to_options_and_sends_keep_alive() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "message": {"content": "hi"},
                "done": True,
                "prompt_eval_count": 5,
                "eval_count": 2,
                "eval_duration": 100_000_000,
            },
        )

    p = ollama_provider(handler, keep_alive="5m")
    r = p.generate(MSGS, {"temperature": 0.0, "max_tokens": 7})
    assert r.text == "hi"
    assert r.usage == {"prompt_tokens": 5, "completion_tokens": 2}
    assert seen["body"]["options"] == {"temperature": 0.0, "num_predict": 7}
    assert seen["body"]["keep_alive"] == "5m"
    assert p.last_stats["eval_duration"] == 100_000_000


def test_ollama_stream_reads_json_lines() -> None:
    lines = [
        {"message": {"content": "a"}, "done": False},
        {"message": {"content": "b"}, "done": False},
        {"message": {"content": ""}, "done": True, "eval_count": 2},
    ]
    body = "\n".join(json.dumps(x) for x in lines)
    p = ollama_provider(lambda r: httpx.Response(200, text=body))
    assert list(p.stream(MSGS, {})) == ["a", "b"]
    assert p.last_stats == {"eval_count": 2}


def test_ollama_stream_error_line_raises() -> None:
    body = json.dumps({"error": "model not found"})
    p = ollama_provider(lambda r: httpx.Response(200, text=body))
    with pytest.raises(LLMError, match="model not found"):
        list(p.stream(MSGS, {}))


def make_keyed_provider(key: str, handler) -> OpenAICompatibleProvider:
    ps = ProviderSettings(base_url="https://api.test/v1", model="m", api_key_name="groq_api_key")
    http = httpx.Client(
        base_url="https://api.test/v1/",
        headers={"Authorization": f"Bearer {key}"},
        transport=httpx.MockTransport(handler),
    )
    return OpenAICompatibleProvider("groq", ps, api_key=key, http=http)


def test_rotating_key_provider_moves_to_next_key_after_a_daily_429() -> None:
    seen: list[str] = []
    now = [0.0]

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers["authorization"].removeprefix("Bearer ")
        seen.append(key)
        if key == "k1":
            return httpx.Response(
                429, text="Rate limit reached for model on requests per day (RPD)"
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    p = RotatingKeyProvider(
        [make_keyed_provider("k1", handler), make_keyed_provider("k2", handler)],
        clock=lambda: now[0],
    )
    assert p.generate(MSGS, {}).text == "ok"
    assert seen == ["k1", "k2"]
    # k1 is resting for the day: the next call goes straight to k2, then round-robin still skips k1
    assert p.generate(MSGS, {}).text == "ok"
    assert p.generate(MSGS, {}).text == "ok"
    assert seen == ["k1", "k2", "k2", "k2"]
    now[0] += 24 * 3600 + 1
    assert p.generate(MSGS, {}).text == "ok"
    assert p.generate(MSGS, {}).text == "ok"
    assert "k1" in seen[-2:]


def test_rotating_key_provider_raises_when_all_keys_hit_the_limit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate limit reached per day (RPD)")

    p = RotatingKeyProvider(
        [make_keyed_provider("k1", handler), make_keyed_provider("k2", handler)]
    )
    with pytest.raises(RetryableError) as info:
        p.generate(MSGS, {})
    assert "per day" in str(info.value)
