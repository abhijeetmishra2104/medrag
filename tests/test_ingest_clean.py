from __future__ import annotations

from pathlib import Path

import pytest

from medrag.ingest.clean import (
    CLEAN_RULES,
    CleanConfig,
    Document,
    clean_title,
    english_ratio,
    normalize_text,
    strip_copyright,
    to_document,
)
from medrag.ingest.parse import Citation, Section, iter_pubmed

FIXTURES = Path(__file__).parent / "fixtures"


def _citations() -> dict[int, Citation]:
    return {
        r.pmid: r for r in iter_pubmed(FIXTURES / "pubmed_older.xml") if isinstance(r, Citation)
    }


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("p &lt; 0.05 and &AMP; more", "p < 0.05 and & more"),
        ("<sec><title>Aim</title>To test.</sec>", "Aim To test."),
        ("p<0.05 and a < b > c", "p<0.05 and a < b > c"),  # not tags: left alone
        (
            "5\u2009\u00b5m and 10\u00a0cm",
            "5 \u03bcm and 10 cm",
        ),  # thin and no-break spaces, micro sign
        ("m\u00b2 and H\u2082O", "m2 and H2O"),  # superscript and subscript digits
        ("Under the goal\uff0c we", "Under the goal, we"),  # full-width comma
        ("zero\u200bwidth soft\u00adhyphen", "zerowidth softhyphen"),  # invisible characters
        ("  many   spaces \n\n  and lines  ", "many spaces\nand lines"),
    ],
)
def test_normalize_text(raw: str, clean: str) -> None:
    assert normalize_text(raw) == clean


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("We found X. © 2025 Society of Chemical Industry.", "We found X."),
        ("We found X. © RSNA, 2025.", "We found X."),
        ("Done. Copyright © 2025 Elsevier Inc. All rights reserved.", "Done."),
        ("Done. Copyright 2024 The Authors.", "Done."),
        ("Done. (c) 2025 Wiley.", "Done."),
        # Not a copyright line: a product name with a © sign in the middle of the text.
        ("Data were analysed in STATA© Version 16.0. Mean age was 37.", None),
        ("The image's copyright is protected by a watermark.", None),
    ],
)
def test_strip_copyright(raw: str, clean: str | None) -> None:
    assert strip_copyright(raw) == (clean if clean is not None else raw)


def test_clean_title_drops_translation_brackets() -> None:
    assert (
        clean_title("[Airborne microbes in hospital wards].")
        == "Airborne microbes in hospital wards."
    )
    assert clean_title("Effect of [11C]PiB on amyloid.") == "Effect of [11C]PiB on amyloid."


def test_english_ratio_separates_languages() -> None:
    english = "We measured the level of vitamin D in children and found that it was low in winter."
    french = "Nous avons mesure le niveau de vitamine D chez les enfants pendant l'hiver."
    assert english_ratio(english) > 0.25
    assert english_ratio(french) < 0.05
    assert english_ratio("") == 0.0


def test_each_fixture_citation_meets_the_expected_rule() -> None:
    cfg = CleanConfig()
    outcome = {
        pmid: (r if isinstance(r := to_document(c, cfg), str) else "kept")
        for pmid, c in _citations().items()
    }
    assert outcome == {
        9000001: "kept",
        9000002: "kept",
        9000003: "no_abstract",
        9000004: "notice",
        9000005: "retracted_or_replaced",
        9000006: "too_short",
        9000007: "not_english",
        9000008: "truncated",
        9000009: "kept",  # near-duplicates are found later, across the whole corpus
        9000010: "kept",  # superseded preprints too
        9000011: "kept",
        9000012: "kept",
        9000013: "kept",
    }
    assert set(outcome.values()) - {"kept"} == set(CLEAN_RULES)


def test_document_fields() -> None:
    doc = to_document(_citations()[9000001], CleanConfig(), source_file="f.xml.gz")
    assert isinstance(doc, Document)
    assert doc.abstract.splitlines()[0] == (
        "BACKGROUND: High blood pressure is common in older adults and walking is a cheap way to be "
        "active."
    )
    assert len(doc.abstract.splitlines()) == 4
    assert doc.has_erratum
    assert not doc.has_expression_of_concern
    assert doc.n_words == len(doc.abstract.split())
    assert doc.source_file == "f.xml.gz"


def test_markup_spaces_and_copyright_are_cleaned_in_documents() -> None:
    doc = to_document(_citations()[9000002], CleanConfig())
    assert isinstance(doc, Document)
    assert doc.title == "Airborne microbes in hospital wards."
    assert doc.journal == "Chinese Journal of Tests"
    assert "<" not in doc.abstract
    assert "Note Counts were taken with a 5 μm filter" in doc.abstract
    assert doc.abstract.endswith("from the bed.")
    assert "©" not in doc.abstract


def test_thresholds_come_from_config() -> None:
    c = _citations()[9000006]
    long_enough = Citation(**{**c.__dict__, "sections": [Section(None, None, "word " * 40)]})
    assert to_document(long_enough, CleanConfig(min_words=30, min_english_ratio=0)) != "too_short"
    assert to_document(long_enough, CleanConfig(min_words=50, min_english_ratio=0)) == "too_short"
    truncated = _citations()[9000008]
    assert to_document(truncated, CleanConfig(drop_truncated=False)) == "too_short"
