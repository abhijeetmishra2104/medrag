"""FastAPI service: ``POST /ask`` (streamed with server-sent events), ``POST /search``, ``POST /feedback``,
``GET /healthz``, ``GET /metrics`` and the demo page at ``/``.

Models (embedder, BM25 index, reranker) load once at start-up. Retrieval and reranking are CPU-bound
and synchronous, so they run in a worker thread (``run_in_threadpool``) and never block the event loop;
the language model's reply is read from a worker thread too and forwarded piece by piece.

``/ask`` events, in order: ``meta`` (run id, cache status), ``sources`` (the numbered passages),
``token`` (pieces of the reply, as they arrive), then ``done`` (the checked answer: status, final text,
citations, issues, timings) or ``error``. A cached answer sends ``meta``, ``sources`` and ``done``.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from medrag.llm.base import LLMResponse
from medrag.logs import get_logger
from medrag.rag.pipeline import RAGPipeline, RAGResult
from medrag.serve.cache import SemanticCache, TTLCache, cache_key, wrap_query_encoders
from medrag.serve.guard import (
    INJECTION_REFUSAL,
    NOTICE,
    SanitisingRetriever,
    check_injection,
    unsupported_sentences,
)
from medrag.serve.metrics import Metrics
from medrag.serve.resilience import (
    AllProvidersFailed,
    CircuitBreaker,
    DailyCap,
    ProviderChain,
    RateLimiter,
)

log = get_logger(__name__)

DEGRADED = (
    "The language models are unavailable right now, so no answer was written. The papers below are the "
    "most relevant ones found for your question."
)
RATE_LIMITED = (
    "The free language models are at their rate limit right now, so no answer was written. The papers "
    "below are the most relevant ones found for your question. Please try again in a minute."
)
QUOTA_USED = (
    "Today's free language-model quota for this demo is used up, so no answer was written. The papers "
    "below are the most relevant ones found for your question. The quota resets at 00:00 UTC."
)
WAKING_UP = "The demo is waking up (loading its models and index). Please retry in a few seconds."


def _rate_limited(errors: list[str]) -> bool:
    """Every provider failed because of a rate limit or quota (not an outage or a bad key)."""
    marks = ("429", "rate limit", "ratelimit", "quota", "moved back", "too many requests")
    return bool(errors) and all(any(m in e.lower() for m in marks) for e in errors)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    stream: bool = True


class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=10, ge=1, le=50)


class FeedbackRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=64)
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=2000)


@dataclass
class Service:
    """Everything a request needs, built once at start-up."""

    pipeline: RAGPipeline
    chain: ProviderChain
    version: str
    limiter: RateLimiter
    answers: TTLCache
    semantic: SemanticCache | None = None
    metrics: Metrics = field(default_factory=Metrics)
    feedback_path: Path = Path("artifacts/feedback/feedback.jsonl")
    token_timeout_s: float = 60.0
    health: Callable[[], dict[str, Any]] = lambda: {}
    retrieval_slots: int = 1
    queue_timeout_s: float = 20.0
    llm_disk_cache: bool = True
    daily: DailyCap | None = None
    versions: dict[str, str] = field(default_factory=dict)
    startup_s: float | None = None
    _slots: asyncio.Semaphore | None = None

    async def run_model_work(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run CPU/GPU-heavy retrieval in a worker thread, at most ``retrieval_slots`` at a time.

        A request first waits for a free slot (up to ``queue_timeout_s``, else :class:`Busy`). Once its work
        starts it is never abandoned: a thread cannot be stopped, so timing out a running job would only
        leave it running while the next one starts, and under load the machine would drown in orphaned work.
        """
        if self._slots is None:
            self._slots = asyncio.Semaphore(self.retrieval_slots)
        try:
            await asyncio.wait_for(self._slots.acquire(), timeout=self.queue_timeout_s)
        except TimeoutError:
            raise Busy(self.queue_timeout_s) from None
        try:
            return await run_in_threadpool(fn, *args)
        finally:
            self._slots.release()


class Busy(Exception):
    """Every retrieval slot stayed taken for the whole queue timeout."""


def passages_payload(result: RAGResult) -> list[dict[str, Any]]:
    return [
        {
            "number": p.number,
            "pmid": p.pmid,
            "title": p.title,
            "journal": p.journal,
            "year": p.year,
            "study_types": p.study_types,
            "url": p.url,
            "score": round(float(p.score), 4),
            "text": p.text,
        }
        for p in result.passages
    ]


def done_payload(
    result: RAGResult, cached: str = "miss", degraded: bool = False, message: str | None = None
) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "status": result.status,
        "answer": (message or DEGRADED) if degraded else result.answer,
        "degraded": degraded,
        "citations": [{"number": c.number, "pmid": c.pmid} for c in result.citations],
        "issues": result.issues,
        "warnings": result.warnings,
        "model": result.model,
        "usage": result.usage,
        "timings_ms": result.timings_ms,
        "cache": cached,
        "notice": NOTICE,
    }


def support_check(result: RAGResult) -> list[str]:
    """Output guardrail: cited sentences sharing few content words with the passages they cite."""
    if result.status != "answered":
        return []
    texts = {p.number: f"{p.title} {p.text}" for p in result.passages}
    return [
        f"weakly supported: {w['sentence']!r} cites {w['cited']}, word overlap {w['overlap']}"
        for w in unsupported_sentences(result.answer, texts)
    ]


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n".encode()


def _client_id(request: Request) -> str:
    key = request.headers.get("x-api-key")
    if key:
        return f"key:{key[:32]}"
    fwd = request.headers.get("x-forwarded-for")
    return f"ip:{fwd.split(',')[0].strip() if fwd else (request.client.host if request.client else '?')}"


async def answer_events(svc: Service, question: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """The whole ``/ask`` flow as a sequence of (event, data) pairs."""
    m = svc.metrics
    t0 = time.perf_counter()
    run_id = uuid.uuid4().hex[:12]

    inj = check_injection(question)
    if inj.flagged:
        m.guard.labels("prompt_injection").inc()
        yield "meta", {"run_id": run_id, "cache": "skip"}
        yield "sources", {"passages": []}
        yield (
            "done",
            {
                "run_id": run_id,
                "status": "refused_injection",
                "answer": INJECTION_REFUSAL,
                "degraded": False,
                "citations": [],
                "issues": [f"prompt injection in the question: {inj.matched!r}"],
                "warnings": [],
                "model": None,
                "usage": {},
                "timings_ms": {"total": round((time.perf_counter() - t0) * 1000, 1)},
                "cache": "skip",
                "notice": NOTICE,
            },
        )
        m.answers.labels("refused_injection", "none").inc()
        return

    key = cache_key(question, svc.version)
    hit = svc.answers.get(key)
    kind = "exact"
    if hit is None and svc.semantic is not None:
        found = await run_in_threadpool(svc.semantic.get, question, svc.version)
        if found is not None:
            hit, kind = found[0], f"semantic:{found[1]:.3f}"
    m.cache.labels("answer", "hit" if hit else "miss").inc()
    if hit is not None:
        yield "meta", {"run_id": hit["done"]["run_id"], "cache": kind}
        yield "sources", {"passages": hit["passages"]}
        served = round((time.perf_counter() - t0) * 1000, 1)
        yield "done", {**hit["done"], "cache": kind, "served_ms": served}
        m.answers.labels(hit["done"]["status"], "cache").inc()
        return

    yield "meta", {"run_id": run_id, "cache": "miss"}
    pipe = svc.pipeline
    prep = await svc.run_model_work(pipe.prepare, question)
    result = prep.result
    result.run_id = run_id
    removed = [
        c.chunk_id
        for c in result.retrieved
        if "[text removed:" in c.text or "[text removed:" in c.title
    ]
    if removed:
        m.guard.labels("passage_injection_removed").inc()
        result.issues.append(f"instruction-like text removed from retrieved chunks {removed}")
    if result.scope is not None and not result.scope.allowed:
        m.guard.labels("personal_advice").inc()
    passages = passages_payload(result)
    yield "sources", {"passages": passages}

    if prep.messages is not None and svc.daily is not None and not svc.daily.take():
        m.guard.labels("daily_cap").inc()
        result = await run_in_threadpool(
            lambda: pipe.complete(prep, error="daily answer cap reached")
        )
        done = done_payload(result, degraded=True, message=QUOTA_USED)
    elif prep.messages is None:
        result = await run_in_threadpool(pipe.complete, prep)
        done = done_payload(result)
    else:
        parts: list[str] = []
        first_at: float | None = None
        t_gen = time.perf_counter()
        pieces = iterate_in_threadpool(
            svc.chain.stream(
                prep.messages, use_cache=svc.llm_disk_cache, **pipe.generation_params()
            )
        )
        degraded = False
        message: str | None = None
        try:
            while True:
                try:
                    piece = await asyncio.wait_for(anext(pieces), timeout=svc.token_timeout_s)
                except StopAsyncIteration:
                    break
                if first_at is None:
                    first_at = time.perf_counter()
                    m.first_token_seconds.observe(first_at - t0)
                parts.append(piece)
                yield "token", {"text": piece}
        except AllProvidersFailed as exc:
            err = str(exc)
            for e in svc.chain.errors:
                m.llm_failures.labels(e.split(":")[0]).inc()
            degraded = True
            message = RATE_LIMITED if _rate_limited(svc.chain.errors) else None
            result.timings_ms["generate"] = round((time.perf_counter() - t_gen) * 1000, 1)
            result = await run_in_threadpool(lambda: pipe.complete(prep, error=err))
        if not degraded:
            if not parts:
                raise RuntimeError("the language model returned an empty reply")
            result.timings_ms["generate"] = round((time.perf_counter() - t_gen) * 1000, 1)
            if first_at is not None:
                result.timings_ms["first_token"] = round((first_at - t_gen) * 1000, 1)
            name = svc.chain.last_provider or "?"
            provider, _, model = name.partition("/")
            response = LLMResponse(text="".join(parts), provider=provider, model=model or "?")
            result = await run_in_threadpool(
                lambda: pipe.complete(prep, response, checks=(support_check,))
            )
            weak = sum(w.startswith("weakly supported") for w in result.warnings)
            if weak:
                m.guard.labels("weakly_supported_sentence").inc(weak)
        done = done_payload(result, degraded=degraded, message=message)
        cacheable = ("answered", "insufficient_evidence", "personal_advice")
        if not degraded and result.status in cacheable and result.ok:
            entry = {"passages": passages, "done": done}
            svc.answers.put(key, entry)
            if svc.semantic is not None:
                await run_in_threadpool(svc.semantic.put, question, svc.version, entry)
    m.observe_timings(result.timings_ms)
    m.answers.labels(done["status"], (result.model or "none").split("/")[0]).inc()
    for k, v in (result.usage or {}).items():
        if isinstance(v, int):
            m.tokens.labels(k).inc(v)
    yield "done", done


def _start_wait(settings) -> float:
    from medrag.config import load_settings

    return float((settings or load_settings()).serve.start_wait_s)


def create_app(settings=None, service: Service | None = None) -> FastAPI:
    """The app. Without ``service`` the real pipeline is built from ``settings`` at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started = time.time()
        app.state.svc = service
        app.state.start_error = None
        if service is not None:
            yield
            return

        async def load() -> None:
            # Built in the background so the port opens at once: a host that has just woken the app sees
            # it answer (``/healthz`` says "starting", the page says "waking up") instead of timing out.
            t = time.perf_counter()
            wait = _start_wait(settings)
            svc: Service | None = None
            while True:
                try:
                    if svc is None:  # fails while the index files are still arriving
                        svc = await run_in_threadpool(build_service, settings)
                    if wait and not (await run_in_threadpool(svc.health)).get("store", True):
                        raise RuntimeError("the vector store is not ready")
                    break
                except Exception as exc:
                    if time.perf_counter() - t < wait:
                        log.info("serve.waiting", extra={"fields": {"reason": str(exc)[:200]}})
                        await asyncio.sleep(5)
                        continue
                    app.state.start_error = f"{type(exc).__name__}: {exc}"[:300]
                    log.exception("serve.start_failed")
                    return
            svc.startup_s = round(time.perf_counter() - t, 1)
            app.state.svc = svc
            log.info(
                "serve.ready",
                extra={"fields": {"version": svc.version, "startup_s": svc.startup_s}},
            )

        app.state.loader = asyncio.create_task(load())
        yield

    app = FastAPI(title="MedRAG", version="0.1.0", lifespan=lifespan)

    def svc_of(request: Request) -> Service:
        svc = request.app.state.svc
        if svc is None:
            if request.app.state.start_error:
                raise HTTPException(500, "The service failed to start; see its logs.")
            raise HTTPException(503, WAKING_UP, headers={"Retry-After": "10"})
        return svc

    def limit(request: Request, svc: Service, endpoint: str) -> None:
        wait = svc.limiter.check(_client_id(request))
        if wait > 0:
            svc.metrics.requests.labels(endpoint, "rate_limited").inc()
            raise HTTPException(
                429,
                "Too many requests: the free language-model quota is shared, please wait.",
                headers={"Retry-After": str(int(wait) + 1)},
            )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html = resources.files("medrag.serve").joinpath("static/index.html").read_text("utf-8")
        return HTMLResponse(html)

    @app.get("/healthz")
    async def healthz(request: Request) -> JSONResponse:
        if request.app.state.svc is None:
            failed = request.app.state.start_error
            return JSONResponse(
                {
                    "status": "failed" if failed else "starting",
                    "uptime_s": round(time.time() - request.app.state.started, 1),
                    **({"error": failed} if failed else {}),
                },
                status_code=503,
            )
        svc = svc_of(request)
        states = svc.chain.states()
        for name, state in states.items():
            svc.metrics.breaker_open.labels(name).set(1 if state == "open" else 0)
        extra = await run_in_threadpool(svc.health)
        ok = extra.get("store", True) and any(s != "open" for s in states.values())
        body = {
            "status": "ok" if ok else "degraded",
            "version": svc.version,
            "versions": svc.versions,
            "providers": states,
            "startup_s": svc.startup_s,
            "daily_answers_left": svc.daily.remaining if svc.daily is not None else None,
            **extra,
        }
        return JSONResponse(body, status_code=200 if extra.get("store", True) else 503)

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        return Response(
            generate_latest(svc_of(request).metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    @app.post("/search")
    async def search(body: SearchRequest, request: Request) -> JSONResponse:
        svc = svc_of(request)
        limit(request, svc, "search")
        t0 = time.perf_counter()
        try:
            chunks = await svc.run_model_work(svc.pipeline.retriever.search, body.question, body.k)
        except Busy:
            svc.metrics.requests.labels("search", "busy").inc()
            raise HTTPException(
                503, "The server is busy, please retry.", headers={"Retry-After": "5"}
            ) from None
        ms = round((time.perf_counter() - t0) * 1000, 1)
        svc.metrics.stage_seconds.labels("search").observe(ms / 1000)
        svc.metrics.requests.labels("search", "ok").inc()
        return JSONResponse(
            {
                "results": [
                    {
                        "chunk_id": c.chunk_id,
                        "pmid": c.pmid,
                        "title": c.title,
                        "score": round(float(c.score), 4),
                        "journal": c.metadata.get("journal"),
                        "year": c.metadata.get("year"),
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{c.pmid}/",
                        "text": c.text,
                    }
                    for c in chunks
                ],
                "timings_ms": {"search": ms},
                "version": svc.version,
            }
        )

    @app.post("/ask")
    async def ask(body: AskRequest, request: Request):
        svc = svc_of(request)
        limit(request, svc, "ask")
        events = answer_events(svc, body.question)
        if not body.stream:
            out: dict[str, Any] = {}
            try:
                async for event, data in events:
                    if event == "sources":
                        out["passages"] = data["passages"]
                    elif event == "done":
                        out.update(data)
            except Busy:
                svc.metrics.requests.labels("ask", "busy").inc()
                raise HTTPException(
                    503, "The server is busy, please retry.", headers={"Retry-After": "5"}
                ) from None
            except TimeoutError:
                svc.metrics.requests.labels("ask", "timeout").inc()
                raise HTTPException(504, "The language model took too long.") from None
            svc.metrics.requests.labels("ask", "ok").inc()
            return JSONResponse(out)

        async def stream() -> AsyncIterator[bytes]:
            svc.metrics.in_flight.inc()
            try:
                async for event, data in events:
                    if await request.is_disconnected():
                        svc.metrics.requests.labels("ask", "cancelled").inc()
                        return
                    yield _sse(event, data)
                svc.metrics.requests.labels("ask", "ok").inc()
            except Busy:
                svc.metrics.requests.labels("ask", "busy").inc()
                yield _sse(
                    "error", {"message": "The server is busy, please retry in a few seconds."}
                )
            except TimeoutError:
                svc.metrics.requests.labels("ask", "timeout").inc()
                yield _sse("error", {"message": "The language model took too long."})
            except Exception as exc:  # report, do not drop the connection silently
                log.exception("serve.ask_failed")
                svc.metrics.requests.labels("ask", "error").inc()
                yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"})
            finally:
                svc.metrics.in_flight.dec()

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/feedback")
    async def feedback(body: FeedbackRequest, request: Request) -> JSONResponse:
        svc = svc_of(request)
        record = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "run_id": body.run_id,
            "rating": body.rating,
            "comment": body.comment,
            "version": svc.version,
        }

        def write() -> None:
            svc.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with svc.feedback_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        await run_in_threadpool(write)
        svc.metrics.feedback.labels(body.rating).inc()
        return JSONResponse({"ok": True})

    return app


def build_service(settings=None) -> Service:
    """The real service: configured retriever (with sanitising and a query-vector cache), the provider
    chain from ``serve.providers`` (providers without an API key are left out), caches and limits."""
    from medrag.config import load_settings
    from medrag.index.hybrid import build_retriever
    from medrag.llm import build_client
    from medrag.llm.base import LLMError
    from medrag.llm.retry import RetryPolicy
    from medrag.rag.pipeline import build_pipeline

    s = settings or load_settings()
    sv = s.serve
    retriever = build_retriever(s)
    wrap_query_encoders(retriever, sv.query_vector_cache_items)
    clients, names = [], {}
    for name in sv.providers:
        try:
            c = build_client(s, name, with_fallback=False)
        except LLMError as exc:  # for example a missing API key
            log.warning(
                "serve.provider_skipped", extra={"fields": {"provider": name, "error": str(exc)}}
            )
            continue
        c.retry = RetryPolicy(max_attempts=sv.llm_attempts, base_delay_s=0.5, max_delay_s=2.0)
        clients.append(c)
        names[c.provider.name] = c.provider.model
    chain = ProviderChain(
        clients,
        {c.name: CircuitBreaker(sv.breaker_failures, sv.breaker_reset_s) for c in clients},
        max_wait_s=sv.max_llm_wait_s,
    )
    pipeline = build_pipeline(
        s, retriever=SanitisingRetriever(retriever), llm=clients[0] if clients else None
    )
    rr = s.retrieval.rerank
    version = "|".join(
        [
            s.index.collection,
            s.index.embed_model,
            s.retrieval.kind,
            rr.model if rr.enabled else "no-rerank",
            pipeline.prompt.id + ":" + pipeline.prompt.sha,
            ",".join(f"{k}:{v}" for k, v in names.items()),
        ]
    )
    from medrag import __version__

    versions = {
        "app": __version__,
        "commit": os.environ.get("MEDRAG_COMMIT", "local")[:12],
        "index": s.index.collection,
        "embedder": s.index.embed_model,
        "retrieval": s.retrieval.kind,
        "reranker": (
            f"{rr.model}@{rr.depth}{' int8' if rr.quantize else ''}" if rr.enabled else "none"
        ),
        "prompt": f"{pipeline.prompt.id}:{pipeline.prompt.sha}",
        "llm": ",".join(f"{k}:{v}" for k, v in names.items()),
    }
    semantic = None
    if sv.semantic_cache_threshold is not None:
        from medrag.index.embed import Embedder

        enc = Embedder(s.index.embed_model, s.index.query_device, s.index.query_prefix)
        semantic = SemanticCache(enc.encode_queries, sv.semantic_cache_threshold)

    def health() -> dict[str, Any]:
        try:
            from medrag.index.store import connect

            connect(s.index.qdrant_url, index=s.index).get_collection(s.index.collection)
            return {"store": True, "collection": s.index.collection}
        except Exception as exc:  # store down: report, do not raise
            return {"store": False, "store_error": f"{type(exc).__name__}: {exc}"[:200]}

    return Service(
        pipeline=pipeline,
        chain=chain,
        version=version,
        limiter=RateLimiter(sv.rate_per_minute, sv.rate_burst),
        answers=TTLCache(sv.answer_cache_items, sv.answer_cache_ttl_s),
        semantic=semantic,
        feedback_path=sv.feedback_path,
        token_timeout_s=sv.token_timeout_s,
        retrieval_slots=sv.retrieval_slots,
        llm_disk_cache=sv.llm_disk_cache,
        queue_timeout_s=sv.queue_timeout_s,
        health=health,
        daily=DailyCap(sv.daily_answer_cap) if sv.daily_answer_cap is not None else None,
        versions=versions,
    )
