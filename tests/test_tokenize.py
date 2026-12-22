# ruff: noqa: RUF001  (Greek letters are the point of these tests)
"""Search-term rules for biomedical text (BM25 tokeniser)."""

from __future__ import annotations

import pytest

from medrag.index.tokenize import normalise, tokenize


def test_plain_drops_stop_words_and_single_characters() -> None:
    assert tokenize("The effect of IL-6 on the heart", "plain") == ["effect", "il", "heart"]


def test_stem_merges_word_forms() -> None:
    assert tokenize("infections infection", "stem") == ["infect", "infect"]


def test_greek_letters_become_names_and_micro_becomes_u() -> None:
    assert normalise("TNF-α 5 µg") == "tnf-alpha 5 ug"
    assert tokenize("TNF-α", "bio_nostem") == tokenize("TNF-alpha", "bio_nostem")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("IL-6", ["il", "6", "il6"]),
        ("IL6", ["il6"]),
        ("SARS-CoV-2", ["sars", "cov", "2", "sarscov2"]),
        ("anti-inflammatory", ["anti", "inflammatory"]),
        ("0.5 mg", ["0.5", "mg"]),
        ("5mg/kg", ["5", "mg", "kg"]),
        ("e.coli", ["coli"]),
        ("5mg", ["5", "mg"]),
        ("HbA1c not reduced", ["hba1c", "not", "reduced"]),
    ],
)
def test_bio_rules(text: str, expected: list[str]) -> None:
    assert tokenize(text, "bio_nostem") == expected


def test_bio_stems_words_but_not_terms_with_digits() -> None:
    assert tokenize("Patients with COVID-19 infections", "bio") == [
        "patient",
        "covid",
        "19",
        "covid19",
        "infect",
    ]


def test_negation_is_kept() -> None:
    assert "not" in tokenize("did not improve", "plain")


def test_unknown_variant() -> None:
    with pytest.raises(ValueError, match="unknown tokenizer variant"):
        tokenize("x", "nope")  # type: ignore[arg-type]
