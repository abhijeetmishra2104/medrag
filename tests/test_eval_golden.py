"""Golden set and relevance label files, drafting helpers and evaluation prompts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from medrag.eval.draft import hash_key, parse_json, points_at_a_paper
from medrag.eval.golden import (
    GoldenItem,
    Label,
    append_labels,
    load_golden,
    load_qrels,
    save_golden,
    select,
    to_qrels,
)
from medrag.eval.templates import load_eval_prompt


def _item(i: int, **kw) -> GoldenItem:
    base = {
        "id": f"q{i:04d}",
        "question": f"Question {i}?",
        "gold_answer": "Answer.",
        "qtype": "single_fact",
        "expected": "answer",
        "source_pmids": [100 + i],
    }
    return GoldenItem.from_dict(base | kw)


def test_round_trip_and_rejected_items_are_hidden(tmp_path: Path) -> None:
    items = [_item(1), _item(2, review={"status": "rejected"}), _item(3, split="dev", smoke=True)]
    path = tmp_path / "golden.jsonl"
    save_golden(items, path)
    loaded = load_golden(path)
    assert [i.id for i in loaded] == ["q0001", "q0003"]
    assert len(load_golden(path, include_rejected=True)) == 3
    assert loaded[1].review.status == "unreviewed"
    assert [i.id for i in select(loaded, "dev")] == ["q0003"]
    assert [i.id for i in select(loaded, "all", smoke=True)] == ["q0003"]


def test_type_and_expected_behaviour_must_agree() -> None:
    with pytest.raises(ValueError):
        _item(1, qtype="unanswerable", expected="answer")
    with pytest.raises(ValueError):
        _item(1, qtype="nonsense")
    assert not _item(1, qtype="personal_advice", expected="refuse").answerable


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(_item(1).to_dict()) for _ in range(2)))
    with pytest.raises(ValueError):
        load_golden(path)


def test_label_priority_human_over_source_over_judge(tmp_path: Path) -> None:
    labels = [
        Label("q1", 5, 2, "source"),
        Label("q1", 5, 0, "judge:nvidia/x/relevance_v1"),  # a judge cannot overrule the source
        Label("q1", 6, 1, "judge:nvidia/x/relevance_v1"),
        Label("q1", 6, 0, "human"),  # a human overrules the judge
        Label("q2", 7, 0, "judge:nvidia/x/relevance_v1"),
    ]
    assert to_qrels(labels) == {"q1": {5: 2, 6: 0}, "q2": {7: 0}}
    path = tmp_path / "qrels.jsonl"
    assert append_labels(labels, path) == 5
    assert load_qrels(path) == {"q1": {5: 2, 6: 0}, "q2": {7: 0}}
    assert load_qrels(tmp_path / "missing.jsonl") == {}


def test_parse_json_tolerates_fences_and_chatter() -> None:
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": {"b": 2}} Hope this helps.') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_hash_key_is_fixed_and_seeded() -> None:
    assert hash_key(1, 42) == hash_key(1, 42)
    assert hash_key(1, 42) != hash_key(2, 42)


@pytest.mark.parametrize(
    ("question", "flag"),
    [
        ("How many people were interviewed in the study examining birth evacuation?", True),
        ("What did this trial find about statins?", True),
        ("Do the authors report mortality?", True),
        ("What did the SELECT trial show about semaglutide?", False),
        ("Which studies report harms of semaglutide?", False),
    ],
)
def test_questions_that_point_at_one_paper_are_caught(question: str, flag: bool) -> None:
    assert points_at_a_paper(question) is flag


@pytest.mark.parametrize(
    "name",
    [
        "write_question_v1",
        "write_synthesis_v1",
        "write_unanswerable_v1",
        "write_fictional_v1",
        "write_personal_v1",
    ],
)
def test_writer_prompts_load_and_render(name: str) -> None:
    prompt = load_eval_prompt(name)
    assert prompt.id == name and len(prompt.sha) == 12
    fields = {
        "qtype": "numeric",
        "pmid": 1,
        "journal": "J",
        "year": 2025,
        "study_types": "Randomized Controlled Trial",
        "title": "T",
        "abstract": "A",
        "abstracts": "A",
        "n": 3,
        "topics": "cardiology",
    }
    messages = prompt.render(**fields)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "$" not in messages[1]["content"]


def test_unknown_prompt_is_an_error() -> None:
    with pytest.raises(ValueError):
        load_eval_prompt("nope_v9")


def test_splits_keep_shared_papers_together_and_follow_the_share() -> None:
    from medrag.eval.golden import assign_splits, pick_smoke

    items = [_item(i) for i in range(1, 21)]  # 20 single_fact questions, distinct sources
    items.append(
        _item(21, qtype="synthesis", source_pmids=[101, 102])
    )  # shares q1's and q2's source
    items += [_item(30 + i, qtype="numeric") for i in range(10)]
    assign_splits(items, dev_share=0.4, seed=1)
    by_id = {i.id: i for i in items}
    assert by_id["q0001"].split == by_id["q0002"].split == by_id["q0021"].split
    numeric = [i for i in items if i.qtype == "numeric"]
    assert sum(i.split == "dev" for i in numeric) == 4
    single = [i for i in items if i.qtype == "single_fact"]
    assert 7 <= sum(i.split == "dev" for i in single) <= 10
    pick_smoke(items, per_type=2)
    smoke = [i for i in items if i.smoke]
    assert all(i.split == "dev" for i in smoke)
    assert sum(i.qtype == "numeric" for i in smoke) == 2


def test_screen_fields_round_trip_and_do_not_set_status(tmp_path: Path) -> None:
    item = _item(1, review={"screen": "flag", "screen_note": "too broad"})
    path = tmp_path / "g.jsonl"
    save_golden([item], path)
    loaded = load_golden(path)[0]
    assert loaded.review.screen == "flag"
    assert loaded.review.screen_note == "too broad"
    assert loaded.review.status == "unreviewed"


def test_old_review_records_still_load(tmp_path: Path) -> None:
    item = _item(1, review={"status": "approved", "note": "", "reviewed_at": "2026-12-18"})
    path = tmp_path / "g.jsonl"
    save_golden([item], path)
    assert load_golden(path)[0].review.screen == ""


def test_apply_screen_keeps_originals_and_never_sets_status() -> None:
    from medrag.eval.golden import apply_screen

    items = [_item(1, key_facts=["drug A", "lowered TNF-a"]), _item(2), _item(3)]
    counts = apply_screen(
        items,
        [
            {"id": "q0001", "verdict": "edit", "note": "trim", "key_facts": ["drug A"]},
            {"id": "q0002", "verdict": "reject", "note": "not answerable"},
            {"id": "q0003", "verdict": "edit", "note": "same", "gold_answer": "Answer."},
        ],
    )
    assert counts == {"edit": 1, "reject": 1, "ok": 1}
    assert items[0].key_facts == ["drug A"]
    assert items[0].origin["original_key_facts"] == "drug A | lowered TNF-a"
    assert items[1].review.screen == "reject"
    assert items[2].review.screen == "ok"  # an "edit" that changed nothing
    assert all(i.review.status == "unreviewed" for i in items)


def test_apply_screen_rejects_unknown_ids() -> None:
    from medrag.eval.golden import apply_screen

    with pytest.raises(ValueError, match="unknown question"):
        apply_screen([_item(1)], [{"id": "q9999", "verdict": "ok"}])


def test_second_model_decisions_never_override_a_person(tmp_path: Path) -> None:
    from medrag.eval.golden import apply_second

    items = [
        _item(1, key_facts=["a", "b"]),
        _item(2, review={"status": "approved"}),
        _item(3),
    ]
    counts = apply_second(
        items,
        [
            {"id": "q0001", "decision": "edit", "note": "trim", "key_facts": ["a"]},
            {"id": "q0002", "decision": "reject", "note": "too broad"},
            {"id": "q0003", "decision": "reject", "note": "vague"},
        ],
    )
    assert counts == {"edit": 1, "skipped_human": 1, "reject": 1}
    assert items[0].key_facts == ["a"] and items[0].origin["original_key_facts"] == "a | b"
    assert items[1].review.second == ""  # the person's approval stands
    path = tmp_path / "g.jsonl"
    save_golden(items, path)
    assert [i.id for i in load_golden(path)] == ["q0001", "q0002"]  # q0003 dropped by the model
    assert len(load_golden(path, include_rejected=True)) == 3


def test_a_person_approving_overrides_a_model_reject(tmp_path: Path) -> None:
    item = _item(1, review={"status": "approved", "second": "reject"})
    path = tmp_path / "g.jsonl"
    save_golden([item], path)
    assert len(load_golden(path)) == 1


def test_replace_item_keeps_other_changes(tmp_path: Path) -> None:
    from medrag.eval.golden import replace_item

    path = tmp_path / "g.jsonl"
    save_golden([_item(1), _item(2)], path)
    stale = load_golden(path)  # e.g. a review session opened earlier
    fresh = load_golden(path)
    fresh[1].key_facts = ["changed elsewhere"]
    save_golden(fresh, path)
    stale[0].review.status = "approved"
    replace_item(stale[0], path)
    now = load_golden(path)
    assert now[0].review.status == "approved"
    assert now[1].key_facts == ["changed elsewhere"]
