"""Provider implementations.

Two classes cover every provider we use:

* ``OpenAICompatibleProvider`` speaks the OpenAI chat-completions format, which Groq, Gemini (through its
  OpenAI-compatible endpoint), OpenRouter, Cerebras and many others accept. Adding one of those is a
  config entry, not code.
* ``OllamaProvider`` speaks Ollama's own ``/api/chat`` format, which exposes switches (``think``,
  ``keep_alive``) and timing numbers the OpenAI-style endpoint hides.

Both use plain ``httpx`` and make exactly one attempt per call; ``LLMClient`` adds retries.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from medrag.config import ProviderSettings
from medrag.llm.base import LLMError, LLMResponse, Message, RetryableError, status_error

# Standard parameters every provider understands, with each provider's own name for them.
_OPENAI_PARAMS = {"temperature", "max_tokens", "top_p", "seed", "stop", "response_format"}
_OLLAMA_OPTIONS = {
    "temperature": "temperature",
    "max_tokens": "num_predict",
    "top_p": "top_p",
    "seed": "seed",
    "stop": "stop",
}


def _raise_for_status(provider: str, response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        body = response.read().decode("utf-8", "replace")
    except httpx.HTTPError:
        body = ""
    raise status_error(provider, response.status_code, body, response.headers.get("retry-after"))


def _openai_usage(data: dict) -> dict[str, int]:
    """Token counts from an OpenAI-style ``usage`` object, with reasoning tokens lifted to the top.

    Reasoning models (gpt-oss) spend part of ``completion_tokens`` thinking before they answer; those
    tokens count against ``max_tokens`` even though they are not in the reply.
    """
    raw = data.get("usage") or {}
    usage = {k: v for k, v in raw.items() if isinstance(v, int)}
    details = raw.get("completion_tokens_details") or {}
    if isinstance(details.get("reasoning_tokens"), int):
        usage["reasoning_tokens"] = details["reasoning_tokens"]
    return usage


def _network_error(provider: str, exc: httpx.HTTPError) -> RetryableError:
    return RetryableError(f"{provider} network error: {type(exc).__name__}: {exc}")


class OpenAICompatibleProvider:
    def __init__(
        self,
        name: str,
        settings: ProviderSettings,
        api_key: str | None,
        http: httpx.Client | None = None,
    ) -> None:
        if settings.api_key_name and not api_key:
            raise LLMError(
                f"no API key for {name}: set {settings.api_key_name.upper()} in .env "
                "(see .env.example)"
            )
        self.name = name
        self.model = settings.model
        self.cache_extra = settings.extra_body
        self._settings = settings
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = http or httpx.Client(
            base_url=settings.base_url.rstrip("/") + "/",
            headers=headers,
            timeout=settings.timeout_s,
        )

    def _body(self, messages: list[Message], params: dict[str, Any], stream: bool) -> dict:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": stream}
        body.update({k: v for k, v in params.items() if k in _OPENAI_PARAMS and v is not None})
        body.update(self._settings.extra_body)
        return body

    def generate(self, messages: list[Message], params: dict[str, Any]) -> LLMResponse:
        try:
            response = self._http.post(
                "chat/completions", json=self._body(messages, params, stream=False)
            )
        except httpx.HTTPError as exc:
            raise _network_error(self.name, exc) from exc
        _raise_for_status(self.name, response)
        data = response.json()
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.name}: unexpected response shape: {str(data)[:300]}") from exc
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            usage=_openai_usage(data),
            finish_reason=choice.get("finish_reason"),
        )

    def stream(self, messages: list[Message], params: dict[str, Any]) -> Iterator[str]:
        try:
            with self._http.stream(
                "POST", "chat/completions", json=self._body(messages, params, stream=True)
            ) as response:
                _raise_for_status(self.name, response)
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue  # blank keep-alive lines and SSE comments
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        return
                    chunk = json.loads(payload)
                    choices = chunk.get("choices") or []
                    delta = (choices[0].get("delta") or {}).get("content") if choices else None
                    if delta:
                        yield delta
        except httpx.HTTPError as exc:
            raise _network_error(self.name, exc) from exc


class OllamaProvider:
    def __init__(
        self, name: str, settings: ProviderSettings, http: httpx.Client | None = None
    ) -> None:
        self.name = name
        self.model = settings.model
        self.cache_extra = settings.extra_body
        self._settings = settings
        self._http = http or httpx.Client(
            base_url=settings.base_url.rstrip("/") + "/", timeout=settings.timeout_s
        )
        self.last_stats: dict[str, int] = {}
        """Ollama's timing counters from the last finished call (nanoseconds and token counts)."""

    def _body(self, messages: list[Message], params: dict[str, Any], stream: bool) -> dict:
        options = {
            ollama_name: params[name]
            for name, ollama_name in _OLLAMA_OPTIONS.items()
            if params.get(name) is not None
        }
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "options": options,
        }
        if self._settings.keep_alive is not None:
            body["keep_alive"] = self._settings.keep_alive
        body.update(self._settings.extra_body)
        return body

    def _keep_stats(self, data: dict) -> dict[str, int]:
        keys = (
            "prompt_eval_count",
            "eval_count",
            "eval_duration",
            "prompt_eval_duration",
            "load_duration",
            "total_duration",
        )
        self.last_stats = {k: data[k] for k in keys if isinstance(data.get(k), int)}
        usage = {}
        if "prompt_eval_count" in self.last_stats:
            usage["prompt_tokens"] = self.last_stats["prompt_eval_count"]
        if "eval_count" in self.last_stats:
            usage["completion_tokens"] = self.last_stats["eval_count"]
        return usage

    def generate(self, messages: list[Message], params: dict[str, Any]) -> LLMResponse:
        try:
            response = self._http.post("api/chat", json=self._body(messages, params, stream=False))
        except httpx.HTTPError as exc:
            raise _network_error(self.name, exc) from exc
        _raise_for_status(self.name, response)
        data = response.json()
        text = (data.get("message") or {}).get("content", "")
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            usage=self._keep_stats(data),
            finish_reason=data.get("done_reason"),
        )

    def stream(self, messages: list[Message], params: dict[str, Any]) -> Iterator[str]:
        try:
            with self._http.stream(
                "POST", "api/chat", json=self._body(messages, params, stream=True)
            ) as response:
                _raise_for_status(self.name, response)
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise LLMError(f"{self.name}: {chunk['error']}")
                    piece = (chunk.get("message") or {}).get("content")
                    if piece:
                        yield piece
                    if chunk.get("done"):
                        self._keep_stats(chunk)
                        return
        except httpx.HTTPError as exc:
            raise _network_error(self.name, exc) from exc


def build_provider(name: str, settings: ProviderSettings, api_key: str | None) -> Any:
    if settings.kind == "ollama":
        return OllamaProvider(name, settings)
    return OpenAICompatibleProvider(name, settings, api_key)
