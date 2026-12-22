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
import threading
import time
from collections.abc import Callable, Iterator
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


_DAILY_LIMIT_HINTS = (
    "per day",
    "(rpd)",
    "requests per day",
    "tokens per day",
    "(tpd)",
)


class RotatingKeyProvider:
    """Use several API keys for one provider, round-robin, resting keys that hit a limit.

    A 429 response rests that key until its ``Retry-After`` time (or 24 hours when the message says
    the daily limit is used; 60 seconds otherwise). A 401/403 key is rested for 24 hours. Other
    errors are raised as they are. When every key is resting the last error is raised again.
    """

    def __init__(
        self,
        providers: list[Any],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is needed")
        self._providers = providers
        self._clock = clock
        self._rest_until = [0.0] * len(providers)
        self._last_errors: list[LLMError | None] = [None] * len(providers)
        self._next = 0
        self._lock = threading.Lock()
        self.key_count = len(providers)
        self.name = providers[0].name
        self.model = providers[0].model
        self.cache_extra = getattr(providers[0], "cache_extra", None) or {}

    def _order(self) -> list[int]:
        with self._lock:
            start = self._next
            self._next = (self._next + 1) % len(self._providers)
        n = len(self._providers)
        return [(start + i) % n for i in range(n)]

    def _note_failure(self, index: int, exc: LLMError, now: float) -> None:
        self._last_errors[index] = exc
        if exc.status == 429 and isinstance(exc, RetryableError):
            message = str(exc).lower()
            if any(hint in message for hint in _DAILY_LIMIT_HINTS):
                self._rest_until[index] = now + 24 * 3600
            else:
                wait = exc.retry_after if exc.retry_after is not None else 60.0
                self._rest_until[index] = now + max(wait, 1.0)
        elif exc.status in (401, 403):
            self._rest_until[index] = now + 24 * 3600

    def _all_resting_error(self, now: float) -> LLMError:
        index = min(range(len(self._providers)), key=lambda i: self._rest_until[i])
        stored = self._last_errors[index]
        if stored is not None:
            return stored
        return RetryableError(
            f"{self.name}: all {self.key_count} API keys are cooling down until "
            f"{round(self._rest_until[index] - now)} s from now"
        )

    def generate(self, messages: list[Any], params: dict[str, Any]) -> Any:
        now = self._clock()
        errors: list[LLMError] = []
        for index in self._order():
            if self._rest_until[index] > now:
                continue
            try:
                return self._providers[index].generate(messages, params)
            except RetryableError as exc:
                if exc.status != 429:
                    raise
                self._note_failure(index, exc, now)
                errors.append(exc)
            except LLMError as exc:
                if exc.status not in (401, 403):
                    raise
                self._note_failure(index, exc, now)
                errors.append(exc)
        if errors:
            raise errors[-1]
        raise self._all_resting_error(now)

    def stream(self, messages: list[Any], params: dict[str, Any]) -> Iterator[str]:
        now = self._clock()
        errors: list[LLMError] = []
        for index in self._order():
            if self._rest_until[index] > now:
                continue
            try:
                pieces = self._providers[index].stream(messages, params)
                first = next(pieces, None)
            except RetryableError as exc:
                if exc.status != 429:
                    raise
                self._note_failure(index, exc, now)
                errors.append(exc)
                continue
            except LLMError as exc:
                if exc.status not in (401, 403):
                    raise
                self._note_failure(index, exc, now)
                errors.append(exc)
                continue
            if first is not None:
                yield first
                yield from pieces
            return
        if errors:
            raise errors[-1]
        raise self._all_resting_error(now)


def build_provider(name: str, settings: ProviderSettings, api_key: str | list[str] | None) -> Any:
    if settings.kind == "ollama":
        return OllamaProvider(name, settings)
    if isinstance(api_key, list):
        keys = [key for key in api_key if key]
        if len(keys) > 1:
            return RotatingKeyProvider(
                [OpenAICompatibleProvider(name, settings, key) for key in keys]
            )
        api_key = keys[0] if keys else None
    return OpenAICompatibleProvider(name, settings, api_key)
