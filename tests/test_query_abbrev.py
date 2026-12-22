"""Abbreviation pairs from text, and query expansion."""

from __future__ import annotations

from medrag.query.abbrev import Abbreviations, find_pairs, learn


def test_find_pairs_schwartz_hearst() -> None:
    text = "We studied insulin-like growth factor-binding protein (IGFBP) genes. Body mass index (BMI) rose."
    assert find_pairs(text) == [
        ("IGFBP", "insulin-like growth factor-binding protein"),
        ("BMI", "Body mass index"),
    ]


def test_find_pairs_rejects_non_abbreviations() -> None:
    assert find_pairs("Patients (n = 50) improved (p < 0.05) over 12 weeks (range).") == []
    assert find_pairs("Mean age was high (SD).") == []  # letters cannot be spelled from the words


def test_learn_keeps_frequent_unambiguous_pairs() -> None:
    texts = ["chronic kidney disease (CKD) was common"] * 3 + ["body mass index (BMI)"] * 2
    assert learn(texts, min_count=3) == {"CKD": "chronic kidney disease"}


def test_expand_both_directions() -> None:
    ab = Abbreviations(
        {"IGFBP": "insulin-like growth factor-binding protein", "CKD": "chronic kidney disease"}
    )
    assert (
        ab.expand("Role of IGFBP genes")
        == "Role of IGFBP genes insulin-like growth factor-binding protein"
    )
    assert ab.expand("diet in chronic kidney disease") == "diet in chronic kidney disease CKD"
    assert ab.expand("knee surgery") == "knee surgery"
    assert (
        ab.expand("CKD (chronic kidney disease)") == "CKD (chronic kidney disease)"
    )  # nothing new


def test_learn_merges_hyphen_spelling_variants() -> None:
    texts = ["sodium-glucose cotransporter 2 (SGLT2) x"] * 2 + [
        "sodium-glucose cotransporter-2 (SGLT2) y"
    ] * 2
    assert learn(texts, min_count=3) == {"SGLT2": "sodium glucose cotransporter 2"}


def test_expand_matches_long_form_despite_hyphens() -> None:
    ab = Abbreviations({"SGLT2": "sodium glucose cotransporter 2"})
    assert ab.expand("effect of sodium-glucose cotransporter-2 inhibitors") == (
        "effect of sodium-glucose cotransporter-2 inhibitors SGLT2"
    )
