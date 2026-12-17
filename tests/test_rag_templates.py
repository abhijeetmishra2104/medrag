"""Prompt templates: every packaged file loads, renders numbered passages and the question."""

from __future__ import annotations

import pytest

from medrag.rag.context import ContextConfig, build_context
from medrag.rag.templates import available_prompts, load_prompt, parse_template
from tests.fakes import chunk

PASSAGES = build_context(
    [
        chunk(111, 0.9, "Metformin {braces} are fine.", publication_types=["Meta-Analysis"]),
        chunk(222, 0.8, journal=None, year=None),
    ],
    ContextConfig(),
)


def test_packaged_prompts_include_the_default_and_two_variants() -> None:
    names = available_prompts()
    assert {"answer_v1", "answer_v2_question_first", "answer_json_v1"} <= set(names)


@pytest.mark.parametrize("name", available_prompts())
def test_every_prompt_renders_passages_and_question(name: str) -> None:
    t = load_prompt(name)
    assert t.id == name and len(t.sha) == 12
    system, user = t.render("Does metformin help?", PASSAGES)
    assert system["role"] == "system" and "[2]" in system["content"]
    text = user["content"]
    assert "Does metformin help?" in text
    assert "[1] Title of paper 111 (J Test, 2025; Meta-Analysis)" in text
    assert "Metformin {braces} are fine." in text
    assert "[2] Title of paper 222 (journal unknown, year unknown)" in text
    assert text.index("[1]") < text.index("[2]")


def test_default_prompt_puts_question_after_passages() -> None:
    _, user = load_prompt("answer_v1").render("QQQ", PASSAGES)
    assert user["content"].index("[1]") < user["content"].index("QQQ")


def test_hash_changes_when_the_file_changes() -> None:
    raw = "id: x\nsystem: s\npassage: '[{number}] {text}'\nuser: '{passages} {question}'\n"
    assert parse_template(raw).sha != parse_template(raw.replace("system: s", "system: t")).sha


def test_unknown_prompt_and_bad_output_are_errors(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown prompt"):
        load_prompt("nope")
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: b\noutput: xml\nsystem: s\npassage: p\nuser: u\n")
    with pytest.raises(ValueError, match="text or json"):
        load_prompt(str(bad))
