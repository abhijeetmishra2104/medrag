"""PubMedQA loading, scoring and the quota stop, with a fake model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from medrag.eval import pubmedqa as pq
from medrag.llm.base import RetryableError
from medrag.llm.client import LLMClient
from medrag.llm.retry import RetryPolicy
from tests.fakes import FakeProvider


def test_macro_f1_by_hand() -> None:
    gold = ["yes", "yes", "no", "maybe"]
    pred = ["yes", "no", "no", "yes"]
    # yes: P 1/2, R 1/2 -> F1 0.5; no: P 1/2, R 1 -> 2/3; maybe: 0 -> mean (0.5 + 0.6667 + 0) / 3
    assert pq.macro_f1(gold, pred) == pytest.approx((0.5 + 2 / 3) / 3)


def _write(root: Path) -> None:
    root.mkdir()
    data = {
        str(p): {
            "QUESTION": f"Q{p}?",
            "CONTEXTS": ["Background.", "Results."],
            "LABELS": ["BACKGROUND", "RESULTS"],
            "final_decision": lbl,
        }
        for p, lbl in ((1, "yes"), (2, "no"), (3, "maybe"))
    }
    (root / "ori_pqal.json").write_text(json.dumps(data))
    (root / "test_ground_truth.json").write_text(json.dumps({"1": "yes", "2": "no", "3": "maybe"}))


def test_load_sample_answer_and_score(tmp_path: Path) -> None:
    _write(tmp_path / "pq")
    items = pq.load_test(tmp_path / "pq")
    assert [i.pmid for i in items] == ["1", "2", "3"]
    assert items[0].context == "BACKGROUND: Background.\nRESULTS: Results."
    assert len(pq.load_test(tmp_path / "pq", sample=2, seed=1)) == 2
    llm = LLMClient(FakeProvider(['{"decision": "yes"}', '{"decision": "Yes"}', "garbage"]))
    records = pq.answer_all(items, llm)
    s = pq.score(records)
    assert [r["prediction"] for r in records] == ["yes", "yes", None]
    assert s["accuracy"] == pytest.approx(1 / 3) and s["invalid"] == 1 and s["skipped"] == 0


def test_daily_limit_skips_the_rest(tmp_path: Path) -> None:
    _write(tmp_path / "pq")
    items = pq.load_test(tmp_path / "pq")
    err = RetryableError("groq returned HTTP 429: limit on requests per day (RPD)")
    llm = LLMClient(FakeProvider([err]), retry=RetryPolicy(max_attempts=1))
    s = pq.score(pq.answer_all(items, llm))
    assert s["n"] == 1 and s["skipped"] == 2
