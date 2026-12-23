"""``RAGPipeline``: question in, answer with checked citations out.

Stages, each timed:

1. **guard**    - personal medical advice? Then return the fixed safe reply (no retrieval, no model).
2. **retrieve** - ask the retriever for ``retrieve_k`` chunks.
3. **select**   - merge chunks of the same paper, keep the best papers that fit the token budget,
                  number them 1..n. No passages (or a best score under ``min_score``) -> abstain.
4. **prompt**   - render the versioned template with the passages and the question.
5. **generate** - one call through ``LLMClient`` (cache, retries, rate limits, fallback).
6. **parse**    - read the status (answered / insufficient evidence / personal advice) and check that
                  every cited number is a passage that was given.

Every run is written as one JSON line to the trace file.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

from medrag.index.retriever import Retriever, ScoredChunk, SearchFilter
from medrag.llm.base import LLMError, LLMResponse, Message
from medrag.logs import get_logger
from medrag.rag.citations import Citation, CitationCheck, Status, check_citations, parse_reply
from medrag.rag.context import ContextConfig, Passage, build_context
from medrag.rag.guardrail import SAFE_RESPONSE, ScopeDecision, check_scope
from medrag.rag.templates import PromptTemplate, load_prompt
from medrag.rag.trace import TraceWriter

if TYPE_CHECKING:
    from medrag.config import Settings

log = get_logger(__name__)

NO_EVIDENCE = "The retrieved research papers do not answer this question."


class Generator(Protocol):
    """What the pipeline needs from a language-model client (``LLMClient`` fits)."""

    @property
    def name(self) -> str: ...

    def generate(
        self, prompt: str | list[Message], *, use_cache: bool = True, **params: Any
    ) -> LLMResponse: ...


@dataclass(frozen=True)
class RAGConfig:
    retrieve_k: int = 20
    max_passages: int = 6
    context_tokens: int = 2500
    order: str = "score"
    temperature: float = 0.0
    max_tokens: int = 1024
    min_score: float | None = 0.60

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGConfig:
        r = settings.rag
        return cls(
            retrieve_k=r.retrieve_k,
            max_passages=r.max_passages,
            context_tokens=r.context_tokens,
            order=r.order,
            temperature=r.temperature,
            max_tokens=r.max_tokens,
            min_score=r.min_score,
        )


@dataclass
class RAGResult:
    run_id: str
    question: str
    status: Status
    answer: str
    """What the user sees: the answer, the "not answered" message, or the safe reply."""
    citations: list[Citation] = field(default_factory=list)
    check: CitationCheck | None = None
    abstain_reason: str | None = None
    passages: list[Passage] = field(default_factory=list)
    retrieved: list[ScoredChunk] = field(default_factory=list)
    prompt_id: str = ""
    prompt_sha: str = ""
    model: str | None = None
    """``provider/model`` that actually answered (the fallback, if the main provider failed)."""
    finish_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    context_tokens: int = 0
    """Estimated tokens of passage text given to the model."""
    prompt_chars: int = 0
    """Characters in the whole prompt (system + user), to compare with the provider's token count."""
    timings_ms: dict[str, float] = field(default_factory=dict)
    cached: bool = False
    raw_output: str = ""
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    """Things worth a look that do not make the answer invalid (for example a weakly supported sentence)."""
    """Everything that went wrong: invalid citations, format errors, a reply cut off, an LLM error."""
    scope: ScopeDecision | None = None
    created_at: str = ""

    @property
    def ok(self) -> bool:
        return not self.issues and self.status != "error"

    def to_trace(self, config: RAGConfig) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "question": self.question,
            "config": config.__dict__,
            "scope": None
            if self.scope is None
            else {
                "allowed": self.scope.allowed,
                "rule": self.scope.rule,
                "matched": self.scope.matched,
            },
            "retrieved": [
                {"chunk_id": c.chunk_id, "pmid": c.pmid, "score": round(c.score, 4)}
                for c in self.retrieved
            ],
            "passages": [
                {"number": p.number, "pmid": p.pmid, "chunk_ids": p.chunk_ids, "tokens": p.tokens}
                for p in self.passages
            ],
            "context_tokens": self.context_tokens,
            "prompt_chars": self.prompt_chars,
            "prompt_id": self.prompt_id,
            "prompt_sha": self.prompt_sha,
            "model": self.model,
            "cached": self.cached,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "raw_output": self.raw_output,
            "status": self.status,
            "answer": self.answer,
            "abstain_reason": self.abstain_reason,
            "citations": [{"number": c.number, "pmid": c.pmid} for c in self.citations],
            "citation_check": None
            if self.check is None
            else {
                "ok": self.check.ok,
                "invalid_numbers": self.check.invalid_numbers,
                "unknown_pmids": self.check.unknown_pmids,
                "uncited_answer": self.check.uncited_answer,
            },
            "issues": self.issues,
            "warnings": self.warnings,
            "ok": self.ok,
            "timings_ms": self.timings_ms,
        }


@dataclass
class Prepared:
    """A run after the guard, retrieval, selection and prompt stages, before the model is called."""

    result: RAGResult
    messages: list[Message] | None
    start: float


@contextmanager
def _timed(timings: dict[str, float], name: str) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = round((time.perf_counter() - t0) * 1000, 1)


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: Generator,
        prompt: PromptTemplate,
        config: RAGConfig | None = None,
        tracer: TraceWriter | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.prompt = prompt
        self.config = config or RAGConfig()
        self.tracer = tracer

    def answer(
        self, question: str, filters: SearchFilter | None = None, *, use_cache: bool = True
    ) -> RAGResult:
        prep = self.prepare(question, filters)
        if prep.messages is None:
            return self.complete(prep)
        try:
            with _timed(prep.result.timings_ms, "generate"):
                response = self._generate(prep.messages, use_cache)
        except LLMError as exc:
            return self.complete(prep, error=str(exc))
        wait_s = getattr(self.llm, "last_wait_s", 0.0)
        if wait_s:
            # Part of "generate" spent waiting for our own rate limiter, not for the model.
            prep.result.timings_ms["rate_limit_wait"] = round(wait_s * 1000, 1)
        return self.complete(prep, response)

    def prepare(self, question: str, filters: SearchFilter | None = None) -> Prepared:
        """Stages 1-4 (guard, retrieve, select, prompt). ``messages`` is None when the run ends here
        (refused, or not enough evidence): then call :meth:`complete` without a response."""
        cfg = self.config
        result = RAGResult(
            run_id=uuid.uuid4().hex[:12],
            question=question,
            status="error",
            answer="",
            prompt_id=self.prompt.id,
            prompt_sha=self.prompt.sha,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        prep = Prepared(result, None, time.perf_counter())
        timings = result.timings_ms
        with _timed(timings, "guard"):
            result.scope = check_scope(question)
        if not result.scope.allowed:
            result.status, result.answer = "refused_scope", SAFE_RESPONSE
            return prep
        with _timed(timings, "retrieve"):
            result.retrieved = self.retriever.search(question, cfg.retrieve_k, filters)
        with _timed(timings, "select"):
            ctx = ContextConfig(cfg.max_passages, cfg.context_tokens, cfg.order)
            result.passages = build_context(result.retrieved, ctx)
            result.context_tokens = sum(p.tokens for p in result.passages)
        reason = self._skip_reason(result)
        if reason:
            result.status, result.answer, result.abstain_reason = (
                "insufficient_evidence",
                NO_EVIDENCE,
                reason,
            )
            return prep
        with _timed(timings, "prompt"):
            prep.messages = self.prompt.render(question, result.passages)
            result.prompt_chars = sum(len(m["content"]) for m in prep.messages)
        return prep

    def generation_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.prompt.output == "json":
            params["response_format"] = {"type": "json_object"}
        return params

    def complete(
        self,
        prep: Prepared,
        response: LLMResponse | None = None,
        *,
        error: str | None = None,
        checks: Sequence[Callable[[RAGResult], list[str]]] = (),
    ) -> RAGResult:
        """Stage 6 (parse and check citations) on the model's reply, then log and trace the run.
        ``checks`` run on the parsed result before the trace is written; what they return is added to
        ``warnings``."""
        result = prep.result
        try:
            if error is not None:
                result.status = "error"
                result.issues.append(f"language model call failed: {error}")
            elif response is not None:
                self._read_response(result, response)
                for check in checks:
                    result.warnings.extend(check(result))
        finally:
            result.timings_ms["total"] = round((time.perf_counter() - prep.start) * 1000, 1)
            self._finish(result)
        return result

    def _skip_reason(self, result: RAGResult) -> str | None:
        if not result.passages:
            return "retrieval returned no passages"
        # The threshold is a dense cosine similarity. Hybrid and reranked results carry other scores, so
        # read each chunk's ``similarity`` (dense cosine) when the retriever provides it.
        sims = [c.similarity for c in result.retrieved if c.similarity is not None]
        best = max(sims) if sims else max(p.score for p in result.passages)
        if self.config.min_score is not None and best < self.config.min_score:
            return f"best retrieval score {best:.3f} is below the threshold {self.config.min_score}"
        return None

    def _generate(self, messages: list[Message], use_cache: bool) -> LLMResponse:
        return self.llm.generate(messages, use_cache=use_cache, **self.generation_params())

    def _read_response(self, result: RAGResult, response: LLMResponse) -> None:
        result.model = f"{response.provider}/{response.model}"
        result.cached = response.cached
        result.finish_reason = response.finish_reason
        result.usage = dict(response.usage)
        result.raw_output = response.text

        t0 = time.perf_counter()
        reply = parse_reply(response.text, self.prompt.output)
        if reply.format_error:
            result.issues.append(reply.format_error)
        if response.finish_reason == "length":
            result.issues.append("reply was cut off at max_tokens")

        result.status = reply.status
        if reply.status == "answered":
            result.answer = reply.answer
        elif reply.status == "insufficient_evidence":
            result.answer = NO_EVIDENCE
            result.abstain_reason = reply.answer or None
        elif reply.status == "personal_advice":
            result.answer = SAFE_RESPONSE
        else:
            result.answer = reply.answer

        if reply.status in ("answered", "insufficient_evidence"):
            result.check = check_citations(reply.answer, result.passages, reply.status)
            result.citations = result.check.citations
            result.issues.extend(result.check.issues)
        result.timings_ms["parse"] = round((time.perf_counter() - t0) * 1000, 1)

    def _finish(self, result: RAGResult) -> None:
        if result.issues:
            log.warning(
                "rag.check_failed",
                extra={"fields": {"run_id": result.run_id, "issues": "; ".join(result.issues)}},
            )
        log.info(
            "rag.answer",
            extra={
                "fields": {
                    "run_id": result.run_id,
                    "status": result.status,
                    "passages": len(result.passages),
                    "citations": len(result.citations),
                    "total_ms": result.timings_ms.get("total"),
                }
            },
        )
        if self.tracer is not None:
            self.tracer.write(result.to_trace(self.config))


def build_pipeline(
    settings: Settings,
    *,
    retriever: Retriever | None = None,
    llm: Generator | None = None,
    provider: str | None = None,
    prompt: str | None = None,
    device: str | None = None,
    config: RAGConfig | None = None,
) -> RAGPipeline:
    """The configured pipeline: retriever (``retrieval.kind``), ``LLMClient``, prompt and trace file."""
    from medrag.index.hybrid import build_retriever
    from medrag.llm import build_client

    trace_path = settings.rag.trace_path
    return RAGPipeline(
        retriever=retriever or build_retriever(settings, device),
        llm=llm or build_client(settings, provider),
        prompt=load_prompt(prompt or settings.rag.prompt),
        config=config or RAGConfig.from_settings(settings),
        tracer=TraceWriter(trace_path) if trace_path else None,
    )
