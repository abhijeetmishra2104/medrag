"""RAGPipeline end to end with a fake retriever and a fake language model (no network, no index)."""

from __future__ import annotations

from pathlib import Path

import pytest

from medrag.config import load_settings
from medrag.index.retriever import SearchFilter
from medrag.llm.base import LLMError, LLMResponse, RetryableError
from medrag.llm.client import LLMClient
from medrag.llm.retry import RetryPolicy
from medrag.rag.guardrail import SAFE_RESPONSE
from medrag.rag.pipeline import NO_EVIDENCE, RAGConfig, RAGPipeline, build_pipeline
from medrag.rag.templates import load_prompt
from medrag.rag.trace import TraceWriter, read_traces
from tests.fakes import FakeProvider, FakeRetriever, chunk

CHUNKS = [
    chunk(111, 0.82, "Metformin lowered colorectal cancer risk in a cohort of 5,000 adults."),
    chunk(222, 0.80, "A trial found no effect of metformin on breast cancer.", index=0, n_chunks=2),
    chunk(222, 0.75, "Second half of paper 222.", index=1, n_chunks=2),
    chunk(333, 0.60, "Unrelated paper about knee surgery."),
]


def make(
    script: list, tmp_path: Path, prompt: str = "answer_v1", chunks=None, **cfg
) -> tuple[RAGPipeline, FakeProvider, FakeRetriever]:
    provider = FakeProvider(script)
    retriever = FakeRetriever(CHUNKS if chunks is None else chunks)
    pipeline = RAGPipeline(
        retriever,
        LLMClient(provider, retry=RetryPolicy(max_attempts=1)),
        load_prompt(prompt),
        RAGConfig(**cfg),
        TraceWriter(tmp_path / "trace.jsonl"),
    )
    return pipeline, provider, retriever


def test_answer_with_valid_citations(tmp_path: Path) -> None:
    reply = "Metformin was linked to lower colorectal cancer risk [1], but not breast cancer [2]."
    pipeline, provider, retriever = make([reply], tmp_path, max_tokens=700)
    result = pipeline.answer("Does metformin lower cancer risk?")

    assert result.status == "answered" and result.ok
    assert result.answer == reply
    assert [(c.number, c.pmid) for c in result.citations] == [(1, 111), (2, 222)]
    # Two chunks of paper 222 became one passage; three papers in total.
    assert [p.pmid for p in result.passages] == [111, 222, 333]
    assert result.passages[1].chunk_ids == ["222-0", "222-1"]
    assert retriever.queries == [("Does metformin lower cancer risk?", 20, None)]
    messages, params = provider.calls[0]
    assert params["max_tokens"] == 700 and params["temperature"] == 0.0
    assert "[2] Title of paper 222" in messages[1]["content"]
    for stage in ("guard", "retrieve", "select", "prompt", "generate", "parse", "total"):
        assert stage in result.timings_ms
    assert result.model == "fake/m1" and result.finish_reason == "stop"


def test_trace_line_has_inputs_ids_prompt_output_and_timings(tmp_path: Path) -> None:
    pipeline, _, _ = make(["Yes [1]."], tmp_path)
    result = pipeline.answer("Q?", SearchFilter(year_min=2025))
    [line] = read_traces(tmp_path / "trace.jsonl")
    assert line["run_id"] == result.run_id
    assert line["question"] == "Q?"
    assert line["prompt_id"] == "answer_v1" and len(line["prompt_sha"]) == 12
    assert [r["chunk_id"] for r in line["retrieved"]] == ["111-0", "222-0", "222-1", "333-0"]
    assert line["passages"][1] == {
        "number": 2,
        "pmid": 222,
        "chunk_ids": ["222-0", "222-1"],
        "tokens": line["passages"][1]["tokens"],
    }
    assert line["raw_output"] == "Yes [1]." and line["status"] == "answered"
    assert line["citations"] == [{"number": 1, "pmid": 111}]
    assert line["ok"] is True and line["citation_check"]["ok"] is True
    assert set(line["timings_ms"]) >= {"retrieve", "generate", "total"}
    assert line["prompt_chars"] > line["context_tokens"] > 0
    assert line["config"]["retrieve_k"] == 20


def test_invented_citation_fails_validation_and_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline, _, _ = make(["True [1]. Also true [9]."], tmp_path)
    result = pipeline.answer("Q?")
    assert result.status == "answered" and not result.ok
    assert result.check is not None and result.check.invalid_numbers == [9]
    assert any("do not exist" in i for i in result.issues)
    assert any(r.message == "rag.check_failed" for r in caplog.records)
    [line] = read_traces(tmp_path / "trace.jsonl")
    assert line["ok"] is False and line["citation_check"]["invalid_numbers"] == [9]


def test_model_abstains_with_marker(tmp_path: Path) -> None:
    pipeline, _, _ = make(["INSUFFICIENT_EVIDENCE: no passage is about children."], tmp_path)
    result = pipeline.answer("Does metformin help children?")
    assert result.status == "insufficient_evidence" and result.ok
    assert result.answer == NO_EVIDENCE
    assert result.abstain_reason == "no passage is about children."
    assert result.citations == []


def test_personal_advice_is_refused_before_retrieval(tmp_path: Path) -> None:
    pipeline, provider, retriever = make(["should not be called"], tmp_path)
    result = pipeline.answer("Should I stop taking my metformin?")
    assert result.status == "refused_scope" and result.answer == SAFE_RESPONSE
    assert retriever.queries == [] and provider.calls == []
    assert result.scope is not None and result.scope.rule == "first-person decision"
    [line] = read_traces(tmp_path / "trace.jsonl")
    assert line["scope"]["allowed"] is False


def test_model_flags_personal_advice_the_rules_missed(tmp_path: Path) -> None:
    pipeline, _, _ = make(["PERSONAL_ADVICE"], tmp_path)
    result = pipeline.answer("Metformin for a 70 kg man with eGFR 40, what dose?")
    assert result.status == "personal_advice" and result.answer == SAFE_RESPONSE


def test_no_passages_abstains_without_calling_the_model(tmp_path: Path) -> None:
    pipeline, provider, _ = make(["unused"], tmp_path, chunks=[])
    result = pipeline.answer("Q?")
    assert result.status == "insufficient_evidence"
    assert result.abstain_reason == "retrieval returned no passages"
    assert provider.calls == []


def test_score_threshold_abstains_without_calling_the_model(tmp_path: Path) -> None:
    pipeline, provider, _ = make(["unused"], tmp_path, min_score=0.9)
    result = pipeline.answer("Q?")
    assert result.status == "insufficient_evidence"
    assert "below the threshold" in (result.abstain_reason or "")
    assert provider.calls == []


def test_threshold_reads_dense_similarity_not_fused_score(tmp_path: Path) -> None:
    import dataclasses

    # A hybrid/reranked retriever: ranking scores near 1.0, but the dense cosine is low -> still abstain.
    fused = [dataclasses.replace(c, score=0.99, similarity=0.41) for c in CHUNKS]
    pipeline, provider, _ = make(["unused"], tmp_path, chunks=fused, min_score=0.6)
    result = pipeline.answer("Q?")
    assert result.status == "insufficient_evidence"
    assert "0.410" in (result.abstain_reason or "") and provider.calls == []


def test_reply_cut_off_at_max_tokens_is_an_issue(tmp_path: Path) -> None:
    cut = LLMResponse("Metformin lowered [1", "fake", "m1", finish_reason="length")
    pipeline, _, _ = make([cut], tmp_path)
    result = pipeline.answer("Q?")
    assert "reply was cut off at max_tokens" in result.issues
    assert not result.ok


def test_llm_failure_gives_error_result_and_trace(tmp_path: Path) -> None:
    pipeline, _, _ = make([RetryableError("429")], tmp_path)
    result = pipeline.answer("Q?")
    assert result.status == "error" and not result.ok
    assert "language model call failed" in result.issues[0]
    assert read_traces(tmp_path / "trace.jsonl")[0]["status"] == "error"

    pipeline, _, _ = make([LLMError("401 bad key")], tmp_path)
    assert pipeline.answer("Q?").status == "error"


def test_json_prompt_asks_for_json_and_parses_status(tmp_path: Path) -> None:
    pipeline, provider, _ = make(
        ['{"status": "answered", "answer": "Lower risk [1]."}'], tmp_path, prompt="answer_json_v1"
    )
    result = pipeline.answer("Q?")
    assert result.status == "answered" and result.ok
    assert provider.calls[0][1]["response_format"] == {"type": "json_object"}
    assert [c.pmid for c in result.citations] == [111]


def test_cache_hit_is_reported(tmp_path: Path) -> None:
    from medrag.llm.cache import LLMCache

    provider = FakeProvider(["Yes [1]."])
    client = LLMClient(provider, cache=LLMCache(tmp_path / "c.sqlite"))
    pipeline = RAGPipeline(FakeRetriever(CHUNKS), client, load_prompt("answer_v1"))
    assert pipeline.answer("Q?").cached is False
    again = pipeline.answer("Q?")
    assert again.cached is True and again.answer == "Yes [1]." and len(provider.calls) == 1


def test_build_pipeline_uses_settings(tmp_path: Path) -> None:
    settings = load_settings(
        env_file=None,
        rag={"prompt": "answer_v2_question_first", "max_passages": 2, "trace_path": None},
    )
    pipeline = build_pipeline(
        settings, retriever=FakeRetriever(CHUNKS), llm=LLMClient(FakeProvider(["Yes [1]."]))
    )
    assert pipeline.prompt.id == "answer_v2_question_first"
    assert pipeline.config.max_passages == 2 and pipeline.tracer is None
    assert len(pipeline.answer("Q?").passages) == 2
