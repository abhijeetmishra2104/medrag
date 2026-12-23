"""``LLMClient``: the one entry point for every language-model call in the project.

Order of work for one call:

1. merge default parameters (from config) with the call's own parameters;
2. look the request up in the disk cache; on a hit, return at once with no network call;
3. otherwise wait for the rate limiter, call the provider, and retry with backoff on temporary errors;
4. if the provider still fails and a fallback client is set, ask the fallback instead;
5. store the reply in the cache and return it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any

from medrag.config import Settings
from medrag.llm.base import LLMError, LLMResponse, Message, Provider, RetryableError
from medrag.llm.cache import LLMCache, cache_key
from medrag.llm.providers import build_provider
from medrag.llm.retry import RateLimiter, RetryPolicy, call_with_retry
from medrag.logs import get_logger

log = get_logger(__name__)


def as_messages(prompt: str | list[Message]) -> list[Message]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return prompt


def estimate_tokens(messages: list[Message], params: dict[str, Any]) -> int:
    """Rough upper estimate of the tokens one call uses, for a tokens-per-minute budget.

    About 4 characters per token for English, plus the most the reply may use. Overestimating is safe:
    we wait a little longer than needed instead of being refused.
    """
    prompt_chars = sum(len(m["content"]) for m in messages)
    return prompt_chars // 4 + int(params.get("max_tokens") or 0)


class LLMClient:
    def __init__(
        self,
        provider: Provider,
        *,
        cache: LLMCache | None = None,
        retry: RetryPolicy | None = None,
        limiter: RateLimiter | None = None,
        token_limiter: RateLimiter | None = None,
        defaults: dict[str, Any] | None = None,
        fallback: LLMClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = provider
        self.cache = cache
        self.retry = retry or RetryPolicy()
        self.limiter = limiter
        self.token_limiter = token_limiter
        self.defaults = defaults or {}
        self.fallback = fallback
        self._sleep = sleep
        self.network_calls = 0
        """Requests actually sent to the provider (cache hits do not count)."""
        self.last_wait_s = 0.0
        """Seconds the last ``generate`` call spent waiting for the rate limiters (not the network)."""

    @property
    def total_network_calls(self) -> int:
        """Network calls made by this client and its fallback together."""
        return self.network_calls + (self.fallback.total_network_calls if self.fallback else 0)

    @property
    def name(self) -> str:
        return f"{self.provider.name}/{self.provider.model}"

    def _key(self, messages: list[Message], params: dict[str, Any]) -> str:
        extra = getattr(self.provider, "cache_extra", None) or {}
        return cache_key(self.provider.name, self.provider.model, messages, params, extra)

    def _request_record(self, messages: list[Message], params: dict[str, Any]) -> dict:
        return {
            "provider": self.provider.name,
            "model": self.provider.model,
            "messages": messages,
            "params": params,
        }

    def _wait_for_slot(self, messages: list[Message], params: dict[str, Any]) -> None:
        if self.limiter is not None:
            self.last_wait_s += self.limiter.acquire()
        if self.token_limiter is not None:
            self.last_wait_s += self.token_limiter.acquire(estimate_tokens(messages, params))
        self.network_calls += 1

    def generate(
        self, prompt: str | list[Message], *, use_cache: bool = True, **params: Any
    ) -> LLMResponse:
        """Return the full reply. ``use_cache=False`` forces a fresh call (the result is still stored)."""
        messages = as_messages(prompt)
        merged = {**self.defaults, **params}
        key = self._key(messages, merged)
        self.last_wait_s = 0.0
        if self.cache is not None and use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                log.info("llm.call", extra={"fields": {"client": self.name, "cache": "hit"}})
                return hit

        def attempt() -> LLMResponse:
            self._wait_for_slot(messages, merged)
            return self.provider.generate(messages, merged)

        start = time.perf_counter()
        try:
            response = call_with_retry(attempt, self.retry, sleep=self._sleep, label=self.name)
        except RetryableError as exc:
            if self.fallback is None:
                raise
            log.warning(
                "llm.fallback",
                extra={"fields": {"from": self.name, "to": self.fallback.name, "error": str(exc)}},
            )
            response = self.fallback.generate(messages, use_cache=use_cache, **params)
            self.last_wait_s += self.fallback.last_wait_s
            return response
        latency_ms = round((time.perf_counter() - start) * 1000)
        log.info(
            "llm.call",
            extra={
                "fields": {
                    "client": self.name,
                    "cache": "miss",
                    "latency_ms": latency_ms,
                    "rate_limit_wait_ms": round(self.last_wait_s * 1000),
                    **response.usage,
                }
            },
        )
        if self.cache is not None and response.text:
            self.cache.put(key, self._request_record(messages, merged), response)
        return response

    def expected_wait(self, messages: list[Message], params: dict[str, Any]) -> float:
        """Seconds our own rate limiters would make the next call wait (0 when free to go)."""
        wait = self.limiter.expected_wait() if self.limiter is not None else 0.0
        if self.token_limiter is not None:
            wait = max(wait, self.token_limiter.expected_wait(estimate_tokens(messages, params)))
        return wait

    def stream(
        self, prompt: str | list[Message], *, use_cache: bool = True, **params: Any
    ) -> Iterator[str]:
        """Yield the reply in pieces as they arrive.

        A cache hit yields the stored text as one piece. Retries happen only before the first piece
        arrives: once text has been shown to the user, restarting would repeat it.
        """
        messages = as_messages(prompt)
        merged = {**self.defaults, **params}
        key = self._key(messages, merged)
        if self.cache is not None and use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                yield hit.text
                return

        def open_stream() -> tuple[str | None, Iterator[str]]:
            self._wait_for_slot(messages, merged)
            pieces = self.provider.stream(messages, merged)
            return next(pieces, None), pieces

        try:
            first, rest = call_with_retry(
                open_stream, self.retry, sleep=self._sleep, label=self.name
            )
        except RetryableError as exc:
            if self.fallback is None:
                raise
            log.warning(
                "llm.fallback",
                extra={"fields": {"from": self.name, "to": self.fallback.name, "error": str(exc)}},
            )
            yield from self.fallback.stream(messages, use_cache=use_cache, **params)
            return

        parts: list[str] = []
        if first is not None:
            parts.append(first)
            yield first
        for piece in rest:
            parts.append(piece)
            yield piece
        text = "".join(parts)
        if self.cache is not None and text:
            response = LLMResponse(
                text=text, provider=self.provider.name, model=self.provider.model
            )
            self.cache.put(key, self._request_record(messages, merged), response)


def build_client(
    settings: Settings,
    provider: str | None = None,
    *,
    with_fallback: bool = True,
    cache: LLMCache | None = None,
) -> LLMClient:
    """Build the client the config asks for. ``provider`` overrides ``settings.llm.provider``."""
    llm = settings.llm
    name = provider or llm.provider
    provider_settings = llm.providers[name]
    impl = build_provider(name, provider_settings, settings.api_key_for(name))
    if cache is None and llm.cache.enabled:
        cache = LLMCache(llm.cache.path)
    fallback = None
    if with_fallback and llm.fallback and llm.fallback != name:
        try:
            fallback = build_client(settings, llm.fallback, with_fallback=False, cache=cache)
        except LLMError as exc:  # for example the fallback's API key is missing
            log.warning("llm.fallback_unavailable", extra={"fields": {"error": str(exc)}})
    return LLMClient(
        impl,
        cache=cache,
        retry=RetryPolicy(**llm.retry.model_dump()),
        limiter=RateLimiter(provider_settings.requests_per_minute),
        token_limiter=(
            RateLimiter(
                provider_settings.tokens_per_minute, burst=provider_settings.tokens_per_minute
            )
            if provider_settings.tokens_per_minute
            else None
        ),
        defaults={"temperature": llm.temperature, "max_tokens": llm.max_tokens},
        fallback=fallback,
    )
