"""Run one evaluation: a configuration over a split of the golden set, scored on retrieval and answers.

For each question:

1. **Retrieve** ``chunk_k`` chunks, turn them into a ranked list of papers, and score the ranking against
   the relevance labels (answerable questions only: unanswerable ones have no relevant papers).
2. **Answer** with the full pipeline (guardrail, retrieval, context, prompt, model, citation check).
3. **Judge** the answer: faithfulness and citation support for every answer given, and correctness
   against the gold answer for answerable questions.

Everything is written to a run folder as it happens (``results.jsonl``), so a stopped run can simply be
started again: cached model and judge calls cost nothing the second time. When the answering model's
daily quota runs out, the remaining questions are scored on retrieval only and the run is marked
incomplete; so is a run where any judge call failed. An incomplete run is not recorded in
``docs/RESULTS.md`` unless asked.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from medrag.config import Settings, load_settings
from medrag.eval.golden import GoldenItem, Qrels, load_golden, load_qrels, select
from medrag.eval.judge import Judge
from medrag.eval.metrics import (
    CORRECTNESS_SCORE,
    citation_precision,
    citation_recall,
    dedupe,
    faithfulness,
    retrieval_scores,
)
from medrag.logs import get_logger
from medrag.rag.pipeline import RAGPipeline, RAGResult

log = get_logger(__name__)

CONFIG_DIR = Path("configs/eval")
RUNS_DIR = Path("artifacts/eval/runs")
DAILY_LIMIT_HINTS = ("per day", "(RPD)", "(TPD)", "requests per day", "tokens per day")


@dataclass
class EvalConfig:
    name: str
    description: str = ""
    golden: Path = Path("eval/golden/golden_v1.jsonl")
    qrels: Path = Path("eval/golden/qrels_v1.jsonl")
    split: str = "test"
    retriever: str = "dense"
    chunk_k: int = 50
    """Chunks fetched to build the paper ranking that retrieval metrics score."""
    depth: int = 20
    """Papers kept in that ranking (recall@20 needs 20)."""
    judge_provider: str = "nvidia"
    settings: dict[str, Any] = field(default_factory=dict)
    """Overrides of the normal configuration for this run, e.g. ``{"rag": {"max_passages": 10}}``."""

    @classmethod
    def load(cls, name_or_path: str) -> EvalConfig:
        path = Path(name_or_path)
        if not path.suffix:
            path = CONFIG_DIR / f"{name_or_path}.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        judge = data.pop("judge", {}) or {}
        cfg = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        cfg.golden, cfg.qrels = Path(cfg.golden), Path(cfg.qrels)
        if judge.get("provider"):
            cfg.judge_provider = judge["provider"]
        return cfg


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def stage_timings(retriever: Any) -> dict[str, float]:
    """Per-stage times of the last search, collected from each wrapper (rewrite, rerank, ...)."""
    out: dict[str, float] = {}
    r = retriever
    while r is not None:
        own = getattr(r, "__dict__", {})
        for k, v in (own.get("last_timings_ms") or {}).items():
            out[k] = v  # walking inward: the innermost "first_stage" is the search itself
        r = own.get("base")
    return out


def settings_for(cfg: EvalConfig, base: Settings | None = None) -> Settings:
    """The normal settings with the run's overrides merged in (nested keys merge, they do not replace)."""
    base = base or load_settings()
    merged = deep_merge(base.model_dump(), cfg.settings)
    # The config's ``retriever`` names the search; ``settings.retrieval`` can tune it further.
    merged.setdefault("retrieval", {})["kind"] = cfg.retriever
    return type(base).model_validate(merged)


def public_settings(settings: Settings) -> dict[str, Any]:
    """Settings without secrets, for the run record."""
    data = settings.model_dump(mode="json")
    return {k: v for k, v in data.items() if not k.endswith("_key") and k != "hf_token"}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def passages_text(pipeline: RAGPipeline, result: RAGResult) -> str:
    """The passages exactly as the answering model saw them."""
    return "\n\n".join(pipeline.prompt.format_passage(p) for p in result.passages)


def is_daily_limit(result: RAGResult) -> bool:
    text = " ".join(result.issues)
    return result.status == "error" and "429" in text and any(h in text for h in DAILY_LIMIT_HINTS)


def evaluate_question(
    item: GoldenItem,
    grades: dict[int, int],
    pipeline: RAGPipeline,
    judge: Judge | None,
    cfg: EvalConfig,
    *,
    generate: bool = True,
) -> dict[str, Any]:
    """Everything measured for one question, as a JSON-ready record."""
    rec: dict[str, Any] = {
        "id": item.id,
        "qtype": item.qtype,
        "difficulty": item.difficulty,
        "expected": item.expected,
        "question": item.question,
        "review": item.review.status,
        "screen": item.review.screen,
        "second": item.review.second,
    }
    # 1. retrieval, scored at the paper level
    t0 = time.perf_counter()
    chunks = pipeline.retriever.search(item.question, cfg.chunk_k)
    rec["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    stages = stage_timings(pipeline.retriever)
    if stages:
        rec["stage_ms"] = stages
    ranked = [int(p) for p in dedupe(c.pmid for c in chunks)][: cfg.depth]
    rec["ranked"] = ranked
    rec["top_score"] = round(chunks[0].score, 4) if chunks else None
    relevant = {p: g for p, g in grades.items() if g > 0}
    if item.answerable and relevant:
        rec["retrieval"] = retrieval_scores(ranked, grades)
    if not generate:
        rec["generation"] = "skipped"
        return rec

    # 2. answer
    result = pipeline.answer(item.question)
    rec.update(
        status=result.status,
        answer=result.answer,
        abstain_reason=result.abstain_reason,
        passages=[p.pmid for p in result.passages],
        citations=[c.pmid for c in result.citations],
        citation_check_ok=None if result.check is None else result.check.ok,
        issues=result.issues,
        model=result.model,
        cached=result.cached,
        usage=result.usage,
        timings_ms=result.timings_ms,
        prompt_id=result.prompt_id,
    )
    if is_daily_limit(result):
        rec["generation"] = "quota"
        return rec
    rec["generation"] = "done"
    did_answer = result.status == "answered"
    rec["did_answer"] = did_answer
    rec["refused"] = result.status in ("personal_advice", "refused_scope")
    if relevant:
        in_context = [p for p in rec["passages"] if p in relevant]
        rec["context_recall"] = len(in_context) / len(relevant)
        rec["context_has_answer"] = any(grades.get(p) == 2 for p in rec["passages"])

    # 3. judge
    if judge is None or not did_answer:
        return rec
    sentences, verdict = judge.judge_faithfulness(
        item.question, result.answer, passages_text(pipeline, result)
    )
    if verdict.ok:
        rec["faithfulness"] = faithfulness(sentences)
        rec["citation_precision"] = citation_precision(sentences)
        rec["citation_recall"] = citation_recall(sentences)
        rec["claims"] = len(sentences)
        rec["unsupported"] = [i for i, s in enumerate(sentences, start=1) if s.supported != "full"]
    else:
        rec["judge_error"] = verdict.error
    rec["judge"] = verdict.judge
    if item.answerable:
        cv = judge.judge_correctness(item.question, item.gold_answer, item.key_facts, result.answer)
        if cv.ok:
            rec["correctness"] = cv.data["verdict"]
            rec["correctness_reason"] = cv.data.get("reason", "")
            rec["contradicts_gold"] = bool(cv.data.get("contradicts_gold"))
        else:
            rec["judge_error"] = cv.error
    return rec


def correctness_value(rec: dict[str, Any]) -> float | None:
    """End-to-end correctness of an answerable question: abstaining or refusing scores 0."""
    if rec.get("expected") != "answer" or rec.get("generation") != "done":
        return None
    if not rec.get("did_answer"):
        return 0.0
    verdict = rec.get("correctness")
    return CORRECTNESS_SCORE.get(verdict) if isinstance(verdict, str) else None


@dataclass
class RunResult:
    run_dir: Path
    records: list[dict[str, Any]]
    complete: bool
    quota_hit: bool


def run(
    cfg: EvalConfig,
    *,
    split: str | None = None,
    smoke: bool = False,
    limit: int | None = None,
    generate: bool = True,
    use_judge: bool = True,
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
    judge: Judge | None = None,
    run_dir: Path | None = None,
    progress: Callable[[str], None] = print,
) -> RunResult:
    from medrag.llm import build_client
    from medrag.rag.pipeline import build_pipeline

    settings = settings or settings_for(cfg)
    # Smoke questions are picked from dev; without an explicit split, take them from every split.
    split = split or ("all" if smoke else cfg.split)
    items = select(load_golden(cfg.golden), split, smoke)
    if limit:
        items = items[:limit]
    qrels: Qrels = load_qrels(cfg.qrels)
    if pipeline is None:
        pipeline = build_pipeline(settings)
    if judge is None and use_judge and generate:
        judge = Judge(build_client(settings, cfg.judge_provider, with_fallback=False))
    if not use_judge:
        judge = None

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    label = f"{cfg.name}_{split}{'_smoke' if smoke else ''}"
    run_dir = run_dir or RUNS_DIR / f"{stamp}_{label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    from medrag.eval.results import git_commit

    meta = {
        "name": cfg.name,
        "description": cfg.description,
        "split": split,
        "smoke": smoke,
        "limit": limit,
        "questions": len(items),
        "generate": generate,
        "judge": None if judge is None else judge.name,
        "golden": str(cfg.golden),
        "golden_sha": file_sha(cfg.golden),
        "qrels_sha": file_sha(cfg.qrels) if cfg.qrels.exists() else None,
        "answer_model": getattr(pipeline.llm, "name", None),
        "prompt": f"{pipeline.prompt.id}@{pipeline.prompt.sha}",
        "commit": git_commit(),
        "started": stamp,
        "eval_config": {k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items()},
        "settings": public_settings(settings),
    }
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2, default=str))

    records: list[dict[str, Any]] = []
    quota_hit = False
    start = time.perf_counter()
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as out:
        for n, item in enumerate(items, start=1):
            rec = evaluate_question(
                item,
                qrels.get(item.id, {}),
                pipeline,
                judge,
                cfg,
                generate=generate and not quota_hit,
            )
            if rec.get("generation") == "quota":
                quota_hit = True
                progress(
                    f"  answer model's daily limit reached at question {n}: "
                    "the rest is scored on retrieval only"
                )
            records.append(rec)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if n % 10 == 0 or n == len(items):
                progress(f"  {n}/{len(items)} questions ({time.perf_counter() - start:.0f} s)")
    # A run is complete only if every question was answered and, when judging, every judgement worked:
    # metrics computed on a judged subset are biased towards whatever the judge managed to grade.
    complete = not generate or all(r.get("generation") == "done" for r in records)
    if generate and judge is not None:
        complete = complete and not any(r.get("judge_error") for r in records)
    cache = rerank_cache_counts(pipeline.retriever)
    if cache:  # how many reranker scores came from the cache vs the live model
        meta["rerank_score_cache"] = cache
        (run_dir / "config.json").write_text(json.dumps(meta, indent=2, default=str))
        progress(f"  reranker scores: {cache['hits']} from cache, {cache['misses']} computed live")
    return RunResult(run_dir, records, complete, quota_hit)


def rerank_cache_counts(retriever: Any) -> dict[str, int] | None:
    r = retriever
    while r is not None:
        own = getattr(r, "__dict__", {})
        rr = own.get("reranker")
        if rr is not None and hasattr(rr, "hits"):
            return {"hits": rr.hits, "misses": rr.misses}
        r = own.get("base")
    return None
