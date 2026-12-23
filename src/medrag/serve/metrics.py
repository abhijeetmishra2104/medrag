"""Prometheus metrics for the service (served at ``GET /metrics``).

What a dashboard and alerts would watch: request rate and errors per endpoint and status, latency per
pipeline stage, cache hit rates, language-model failures and fallbacks, circuit-breaker states, abstentions
and refusals (a sudden change means retrieval or the model changed), tokens used against the free quota.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

STAGE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "medrag_requests_total",
            "Requests by endpoint and outcome",
            ["endpoint", "outcome"],
            registry=r,
        )
        self.stage_seconds = Histogram(
            "medrag_stage_seconds",
            "Time per pipeline stage",
            ["stage"],
            buckets=STAGE_BUCKETS,
            registry=r,
        )
        self.first_token_seconds = Histogram(
            "medrag_first_token_seconds",
            "Request start to first answer token",
            buckets=STAGE_BUCKETS,
            registry=r,
        )
        self.cache = Counter("medrag_cache_total", "Cache lookups", ["cache", "result"], registry=r)
        self.llm_failures = Counter(
            "medrag_llm_failures_total",
            "Language-model failures by provider",
            ["provider"],
            registry=r,
        )
        self.answers = Counter(
            "medrag_answers_total",
            "Finished answers by status and provider",
            ["status", "provider"],
            registry=r,
        )
        self.tokens = Counter(
            "medrag_llm_tokens_total", "Tokens reported by providers", ["kind"], registry=r
        )
        self.breaker_open = Gauge(
            "medrag_circuit_open",
            "1 when a provider's circuit breaker is open",
            ["provider"],
            registry=r,
        )
        self.in_flight = Gauge("medrag_in_flight_requests", "Requests being served", registry=r)
        self.guard = Counter("medrag_guardrail_total", "Guardrail actions", ["rule"], registry=r)
        self.feedback = Counter("medrag_feedback_total", "User feedback", ["rating"], registry=r)

    def observe_timings(self, timings_ms: dict[str, float]) -> None:
        for stage, ms in timings_ms.items():
            self.stage_seconds.labels(stage).observe(ms / 1000)
