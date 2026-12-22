"""Hand labels, label picking, Cohen's kappa against hand-worked values, and agreement."""

from __future__ import annotations

from pathlib import Path

import pytest

from medrag.eval import human


def test_kappa_by_hand() -> None:
    a = ["correct", "correct", "partial", "incorrect"]
    b = ["correct", "partial", "partial", "incorrect"]
    # observed disagreement 1/4; chance disagreement 1 - (.5*.25 + .25*.5 + .25*.25) = 0.6875
    assert human.cohen_kappa(a, b, human.CORRECTNESS) == pytest.approx(1 - 0.25 / 0.6875)
    # linear weights (near miss = 0.5): observed 0.5 / 4 = 0.125; chance, rater a (.5, .25, .25) and
    # rater b (.25, .5, .25): c-p .125 + c-i .125 + p-c .03125 + p-i .03125 + i-c .0625 + i-p .0625 = 0.4375
    assert human.cohen_kappa(a, b, human.CORRECTNESS, weighted=True) == pytest.approx(
        1 - 0.125 / 0.4375
    )
    assert human.cohen_kappa(a, a, human.CORRECTNESS) == 1.0
    with pytest.raises(ValueError):
        human.cohen_kappa([], [], human.CORRECTNESS)


def test_pick_spreads_over_verdicts() -> None:
    recs = [
        {"id": f"q{i}", "did_answer": True, "correctness": "correct", "faithfulness": 1.0}
        for i in range(10)
    ]
    recs.append({"id": "qp", "did_answer": True, "correctness": "partial", "faithfulness": 1.0})
    recs.append({"id": "qi", "did_answer": True, "correctness": "incorrect", "faithfulness": 0.0})
    recs.append({"id": "qx", "did_answer": False})
    picked = human.pick_for_labelling(recs, 4, seed=1)
    ids = [r["id"] for r in picked]
    assert len(ids) == 4 and "qp" in ids and "qi" in ids and "qx" not in ids


def test_agreement_joins_on_exact_answer(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    recs = [
        {
            "id": "q1",
            "did_answer": True,
            "answer": "A [1].",
            "correctness": "correct",
            "faithfulness": 1.0,
        },
        {
            "id": "q2",
            "did_answer": True,
            "answer": "B [1].",
            "correctness": "partial",
            "faithfulness": 0.5,
        },
        {
            "id": "q3",
            "did_answer": True,
            "answer": "C [1].",
            "correctness": "correct",
            "faithfulness": 1.0,
        },
    ]
    for qid, ans, c, f in (
        ("q1", "A [1].", "correct", "yes"),
        ("q2", "B [1].", "incorrect", "partial"),
        ("q3", "a different answer", "correct", "yes"),
    ):
        human.save_human(
            human.HumanLabel(qid, human.answer_sha(ans), c, f, "t", "2026-12-17"), path
        )
    labels = human.load_human(path)
    out = human.agreement(recs, labels)
    assert out["correctness"]["n"] == 2  # q3's label is for a different answer
    assert out["correctness"]["exact_agreement"] == 0.5
    assert out["faithfulness"]["exact_agreement"] == 1.0
    assert out["correctness"]["confusion"] == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]


def test_judge_faithful_class() -> None:
    assert human.judge_faithful_class({"faithfulness": 1.0}) == "yes"
    assert human.judge_faithful_class({"faithfulness": 0.75}) == "partial"
    assert human.judge_faithful_class({"faithfulness": 0.25}) == "no"
    assert human.judge_faithful_class({}) is None


def test_labels_can_be_filtered_by_labeller(tmp_path: Path) -> None:
    from medrag.eval.human import HumanLabel, labellers, load_human, save_human

    path = tmp_path / "labels.jsonl"
    save_human(HumanLabel("q1", "abc", "correct", "yes", "owner", "2026-12-22"), path)
    save_human(HumanLabel("q1", "abc", "partial", "yes", "model:fable-5.2", "2026-12-22"), path)
    assert load_human(path, labeller="owner")[("q1", "abc")].correctness == "correct"
    assert load_human(path, labeller="model:fable-5.2")[("q1", "abc")].correctness == "partial"
    assert labellers(path) == ["owner", "model:fable-5.2"]
