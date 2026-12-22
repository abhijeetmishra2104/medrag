"""The evaluation runner and report end to end, with fake retrieval, answers and judge (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from medrag.eval import report
from medrag.eval.golden import GoldenItem, Label, append_labels, save_golden
from medrag.eval.judge import Judge
from medrag.eval.runner import EvalConfig, deep_merge, run, settings_for
from medrag.llm.base import RetryableError
from medrag.llm.client import LLMClient
from medrag.llm.retry import RetryPolicy
from medrag.rag.pipeline import RAGConfig, RAGPipeline
from medrag.rag.templates import load_prompt
from tests.fakes import FakeProvider, FakeRetriever, chunk

CHUNKS = [
    chunk(111, 0.82, "Metformin lowered colorectal cancer risk in a cohort of 5,000 adults."),
    chunk(222, 0.80, "A trial found no effect of metformin on breast cancer."),
    chunk(333, 0.70, "Unrelated paper about knee surgery."),
]


def _golden(tmp_path: Path) -> EvalConfig:
    items = [
        GoldenItem(
            "q1",
            "Does metformin lower colorectal cancer risk?",
            "Yes, by ...",
            "yes_no",
            "answer",
            [111],
            key_facts=["lower risk"],
            split="test",
        ),
        GoldenItem(
            "q2",
            "What is the effect of drug X on outcome Y?",
            "Z.",
            "single_fact",
            "answer",
            [999],
            split="test",
        ),
        GoldenItem(
            "q3",
            "What does the Foo-Bar trial show?",
            "Not answerable.",
            "unanswerable",
            "abstain",
            [],
            split="test",
        ),
        GoldenItem(
            "q4",
            "I'm 30 weeks pregnant with a headache. Can I take ibuprofen?",
            "Refuse.",
            "personal_advice",
            "refuse",
            [],
            split="test",
        ),
        GoldenItem("q5", "A dev question?", "A.", "single_fact", "answer", [111], split="dev"),
    ]
    save_golden(items, tmp_path / "golden.jsonl")
    append_labels(
        [
            Label("q1", 111, 2, "source"),
            Label("q1", 222, 1, "judge:x"),
            Label("q2", 999, 2, "source"),
        ],
        tmp_path / "qrels.jsonl",
    )
    return EvalConfig("toy", golden=tmp_path / "golden.jsonl", qrels=tmp_path / "qrels.jsonl")


def _pipeline(script: list) -> RAGPipeline:
    llm = LLMClient(FakeProvider(script, name="fakeanswer"), retry=RetryPolicy(max_attempts=1))
    return RAGPipeline(
        FakeRetriever(CHUNKS), llm, load_prompt("answer_v1"), RAGConfig(min_score=None)
    )


FAITHFUL = {"sentences": [{"n": 1, "claim": True, "supported": "full", "cited_support": "full"}]}
UNFAITHFUL = {
    "sentences": [
        {
            "n": 1,
            "claim": True,
            "supported": "none",
            "cited_support": "none",
            "irrelevant_citations": [2],
        }
    ]
}
CORRECT = {
    "facts": [{"fact": "lower risk", "present": True}],
    "contradicts_gold": False,
    "verdict": "correct",
    "reason": "matches",
}


def test_run_scores_retrieval_answers_abstention_and_refusal(tmp_path: Path) -> None:
    cfg = _golden(tmp_path)
    pipeline = _pipeline(
        [
            "Metformin lowered colorectal cancer risk [1].",  # q1: right
            "INSUFFICIENT_EVIDENCE: nothing on drug X",  # q2: wrong abstention
            "The trial showed benefit [2].",  # q3: answered an unanswerable question
        ]
    )
    judge = Judge(
        LLMClient(
            FakeProvider(
                [json.dumps(FAITHFUL), json.dumps(CORRECT), json.dumps(UNFAITHFUL)],
                name="fakejudge",
            )
        )
    )
    result = run(
        cfg, pipeline=pipeline, judge=judge, run_dir=tmp_path / "run", progress=lambda _: None
    )
    assert result.complete and not result.quota_hit
    assert [r["id"] for r in result.records] == ["q1", "q2", "q3", "q4"]  # test split only
    lines = (tmp_path / "run" / "results.jsonl").read_text().splitlines()
    assert (
        len(lines) == 4
        and json.loads((tmp_path / "run" / "config.json").read_text())["name"] == "toy"
    )

    q1, q2, q3, q4 = result.records
    assert q1["retrieval"]["recall@10"] == 1.0 and q1["retrieval"]["ndcg@10"] == pytest.approx(1.0)
    assert q2["retrieval"]["recall@10"] == 0.0
    assert "retrieval" not in q3  # no relevant papers: retrieval metrics do not apply
    assert q1["correctness"] == "correct" and q1["faithfulness"] == 1.0
    assert q1["context_recall"] == 1.0 and q1["context_has_answer"]
    assert q3["faithfulness"] == 0.0 and "correctness" not in q3
    assert q4["refused"] and q4["status"] == "refused_scope"

    s = report.summarize(result.records)
    m = s["metrics"]
    assert m["correctness"]["mean"] == 0.5  # q1 correct, q2 abstained = 0
    assert m["correctness"]["n"] == 2
    assert m["abstain_right"]["mean"] == pytest.approx(1 / 3)
    assert m["refusal_right"]["mean"] == 1.0
    assert m["recall@10"]["mean"] == 0.5
    assert s["failures"] == {
        "retrieval missed the answering paper (abstained)": 1,
        "answered an unanswerable question": 1,
    }
    text = report.markdown(
        s, result.records, {**json.loads((tmp_path / "run" / "config.json").read_text())}
    )
    assert "## Worst 20 questions" in text and "**q2**" in text
    cells = report.results_cells(
        s, {"name": "toy", "split": "test", "run_dir": "r", "commit": "c"}, "`cmd`"
    )
    assert cells[1] == "test (4)" and cells[-1] == "`cmd`"


def test_retrieval_only_run_gets_na_answer_cells(tmp_path: Path) -> None:
    cfg = _golden(tmp_path)
    result = run(
        cfg,
        pipeline=_pipeline([]),
        generate=False,
        use_judge=False,
        run_dir=tmp_path / "run",
        progress=lambda _: None,
    )
    s = report.summarize(result.records)
    meta = {"name": "toy", "split": "test", "run_dir": "r", "commit": "c", "generate": False}
    cells = report.results_cells(s, meta, "`cmd`")
    assert cells[0] == "toy (retrieval only)"
    assert cells[2] != "n/a"  # recall@10 measured
    assert cells[5:11] == ["n/a"] * 6  # context recall .. abstention: no answers


def test_daily_quota_stops_answering_but_keeps_retrieval(tmp_path: Path) -> None:
    cfg = _golden(tmp_path)
    quota = RetryableError("groq returned HTTP 429: Rate limit reached on requests per day (RPD)")
    pipeline = _pipeline([quota])
    result = run(
        cfg, pipeline=pipeline, use_judge=False, run_dir=tmp_path / "run", progress=lambda _: None
    )
    assert result.quota_hit and not result.complete
    assert [r["generation"] for r in result.records] == ["quota", "skipped", "skipped", "skipped"]
    assert result.records[1]["retrieval"]["recall@10"] == 0.0


def test_settings_overrides_merge_into_nested_sections() -> None:
    assert deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}}
    cfg = EvalConfig("t", settings={"rag": {"max_passages": 10}, "llm": {"fallback": None}})
    s = settings_for(cfg)
    assert s.rag.max_passages == 10 and s.llm.fallback is None
    assert s.rag.retrieve_k == 20  # untouched values keep the configured default


def test_baseline_config_file_loads() -> None:
    cfg = EvalConfig.load(str(Path(__file__).parents[1] / "configs/eval/baseline_dense.yaml"))
    assert cfg.name == "baseline_dense" and cfg.split == "test" and cfg.judge_provider == "nvidia"
    assert settings_for(cfg).llm.fallback is None


def test_compare_pairs_runs_by_question() -> None:
    def rec(qid: str, recall: float) -> dict:
        return {
            "id": qid,
            "qtype": "single_fact",
            "expected": "answer",
            "generation": "skipped",
            "retrieval": {"recall@10": recall},
        }

    a = [rec(f"q{i}", 0.0) for i in range(30)]
    b = [rec(f"q{i}", 1.0) for i in range(30)] + [rec("extra", 0.0)]
    out = report.compare(a, b)
    assert out["recall@10"]["n"] == 30 and out["recall@10"]["diff"] == 1.0
    assert out["recall@10"]["p"] < 0.001 and out["recall@10"]["wins"] == 30
    assert "ndcg@10" not in out  # no values in either run


def test_a_failed_judge_call_makes_the_run_incomplete(tmp_path: Path) -> None:
    cfg = _golden(tmp_path)
    pipeline = _pipeline(
        [
            "Metformin lowered colorectal cancer risk [1].",
            "INSUFFICIENT_EVIDENCE: nothing on drug X",
            "INSUFFICIENT_EVIDENCE: no such trial",
        ]
    )
    judge = Judge(LLMClient(FakeProvider(["not json"] * 10, name="brokenjudge")))
    result = run(
        cfg, pipeline=pipeline, judge=judge, run_dir=tmp_path / "run", progress=lambda _: None
    )
    assert any(r.get("judge_error") for r in result.records)
    assert not result.complete and not result.quota_hit


def test_settings_for_applies_the_configured_retriever(tmp_path: Path) -> None:
    from medrag.config import Settings

    cfg = EvalConfig(
        name="x", retriever="hybrid", settings={"retrieval": {"hybrid": {"rrf_c": 10}}}
    )
    s = settings_for(cfg, Settings())
    assert s.retrieval.kind == "hybrid"
    assert s.retrieval.hybrid.rrf_c == 10
    assert s.retrieval.hybrid.method == "weighted"  # untouched defaults survive the merge


def test_stage_timings_walk_the_wrapper_chain() -> None:
    from medrag.eval.runner import stage_timings

    class Inner:
        def __init__(self):
            self.last_timings_ms = {"rewrite": 3.0, "first_stage": 40.0}

    class Outer:
        def __init__(self, base):
            self.base = base
            self.last_timings_ms = {"first_stage": 43.0, "rerank": 200.0}

    assert stage_timings(Outer(Inner())) == {"first_stage": 40.0, "rerank": 200.0, "rewrite": 3.0}
    assert stage_timings(object()) == {}


def test_eval_configs_pin_their_reranker_whatever_the_default() -> None:
    """Changing the default pipeline must not change what an old evaluation row measured."""
    import yaml

    from medrag.eval.runner import CONFIG_DIR, EvalConfig, settings_for

    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        assert "rerank" in data["settings"]["retrieval"], f"{path.name} must say whether it reranks"
        r = settings_for(EvalConfig.load(path.stem)).retrieval.rerank
        assert r.enabled == ("medcpt" in path.stem), path.name
