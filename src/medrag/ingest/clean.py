"""Cleaning and filtering: turn a parsed ``Citation`` into a corpus document, or say why it is dropped.

Every rule has a name, so the ingest run can count how many citations each rule removed. Rules run in a
fixed order and the first one that matches wins, so each dropped citation is counted once.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass

from medrag.ingest.parse import Citation, Section

# Publication types that are notices about another paper, not research. Their "abstract" is usually one
# line such as "[This corrects the article DOI: 10.3389/...]".
NOTICE_TYPES = frozenset(
    {
        "Published Erratum",
        "Retraction Notice",
        "Retraction of Publication",
        "Expression of Concern",
        "Retraction and Republication",
    }
)
# Names returned by ``to_document`` when it drops a citation, in the order the checks run.
CLEAN_RULES = (
    "no_abstract",
    "notice",
    "retracted_or_replaced",
    "truncated",
    "too_short",
    "not_english",
)
# Links that mean this citation was withdrawn or replaced by a newer one.
WITHDRAWN_LINKS = frozenset({"RetractionIn", "CorrectedandRepublishedIn"})

# Escaped HTML/JATS tags that publishers leave inside the text, e.g. "&lt;sec&gt;&lt;title&gt;...". Only
# these names are stripped, so "p<0.05" or "a < b > c" are never touched.
_TAG = re.compile(
    r"</?(?:sec|title|p|br|strong|b|i|u|em|italic|bold|sup|sub|inf|sc|h\d?|list|list-item|span|div)"
    r"(?:\s[^<>]{0,200})?\s*/?>",
    re.IGNORECASE,
)
_SPACES = re.compile(r"[^\S\n]+")
_NEWLINES = re.compile(r"\s*\n\s*")
# A copyright line at the very end of an abstract: "© 2025 Society of Chemical Industry." The look-behind
# keeps "STATA© Version 16" (a product name) from counting as a copyright line.
_COPYRIGHT_TAIL = re.compile(
    r"\s*(?<!\w)(?:©|\(c\)\s*(?=\d{4})|copyright\s*(?:©|\(c\))?\s*(?=\d{4}|the author))[^©]{0,400}$",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W\d_]+")
# Short English function words. Real English prose is about 25-35% these words; in the sample I checked,
# 99.9% of English abstracts scored above 0.10, and French or German abstracts scored near 0.
_ENGLISH_STOPWORDS = frozenset(
    {"the", "of", "and", "in", "to", "with", "for", "was", "were", "is", "that", "on", "by", "as"}
    | {"at", "from", "this", "or", "are", "be", "we"}
)


@dataclass(frozen=True)
class CleanConfig:
    min_words: int = 30
    """Abstracts shorter than this are dropped (after cleaning). Below 30 words the sample held mostly
    placeholders: "Not Available.", a trial registration number alone, cut-off editorial openings."""
    min_english_ratio: float = 0.05
    """Share of words that must be common English function words."""
    drop_truncated: bool = True
    """Drop abstracts that the publisher cut off with "[...]"."""


@dataclass
class Document:
    """One cleaned paper, as stored in the corpus."""

    pmid: int
    version: int
    title: str
    abstract: str
    sections: list[Section]
    journal: str | None
    journal_iso: str | None
    year: int | None
    languages: list[str]
    publication_types: list[str]
    mesh_terms: list[str]
    mesh_major: list[str]
    keywords: list[str]
    doi: str | None
    pmcid: str | None
    status: str | None
    date_revised: str | None
    has_erratum: bool
    has_expression_of_concern: bool
    n_words: int
    source_file: str = ""


def normalize_text(text: str) -> str:
    """Clean one piece of text. Keeps line breaks; collapses every other run of whitespace to a space.

    1. Undo HTML escapes left by publishers (``&lt;`` -> ``<``, ``&AMP;`` -> ``&``).
    2. Remove leftover HTML/JATS tags such as ``<sec>`` or ``<p>``.
    3. Unicode NFKC: one spelling per character (micro sign -> Greek mu, thin space -> space,
       full-width comma -> comma, superscript 2 -> 2).
    4. Remove invisible format characters (zero-width space, soft hyphen, direction marks).
    5. Collapse whitespace.
    """
    if "&" in text:
        text = html.unescape(text)
    if "<" in text:
        text = _TAG.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = _SPACES.sub(" ", text)
    text = _NEWLINES.sub("\n", text)
    return text.strip()


def strip_copyright(text: str) -> str:
    """Remove a copyright line at the end of an abstract. Text before it is kept."""
    return _COPYRIGHT_TAIL.sub("", text).rstrip()


def clean_title(title: str) -> str:
    """Normalise a title. Translated titles come in brackets ("[Effect of X on Y]."): drop the brackets."""
    title = normalize_text(title)
    if title.startswith("[") and title.rstrip(".").endswith("]"):
        title = title.rstrip(".")[1:-1].strip() + "."
    return title


def english_ratio(text: str) -> float:
    words = _WORD.findall(text.lower())
    return sum(w in _ENGLISH_STOPWORDS for w in words) / len(words) if words else 0.0


def abstract_text(sections: list[Section]) -> str:
    """Join sections into one string, one section per line, with its label: "METHODS: We ..."."""
    lines = []
    for s in sections:
        lines.append(f"{s.label}: {s.text}" if s.label else s.text)
    return "\n".join(lines)


def to_document(c: Citation, config: CleanConfig, source_file: str = "") -> Document | str:
    """Return the cleaned ``Document``, or the name of the first rule that drops this citation."""
    sections = [
        Section(
            normalize_text(s.label) if s.label else None,
            s.category,
            normalize_text(s.text),
        )
        for s in c.sections
    ]
    sections = [s for s in sections if s.text]
    if sections:
        last = sections[-1]
        sections[-1] = Section(last.label, last.category, strip_copyright(last.text))
        sections = [s for s in sections if s.text]
    if not sections:
        return "no_abstract"

    types = set(c.publication_types)
    links = {ref_type for ref_type, _ in c.comments_corrections}
    if types & NOTICE_TYPES:
        return "notice"
    if "Retracted Publication" in types or links & WITHDRAWN_LINKS:
        return "retracted_or_replaced"

    abstract = abstract_text(sections)
    if config.drop_truncated and abstract.rstrip(". ").endswith("[...]"):
        return "truncated"
    n_words = len(abstract.split())
    if n_words < config.min_words:
        return "too_short"
    if english_ratio(abstract) < config.min_english_ratio:
        return "not_english"

    title = clean_title(c.title)
    return Document(
        pmid=c.pmid,
        version=c.version,
        title=title,
        abstract=abstract,
        sections=sections,
        journal=normalize_text(c.journal) if c.journal else None,
        journal_iso=c.journal_iso,
        year=c.year,
        languages=c.languages,
        publication_types=c.publication_types,
        mesh_terms=c.mesh_terms,
        mesh_major=c.mesh_major,
        keywords=[k for k in (normalize_text(k) for k in c.keywords) if k],
        doi=c.doi,
        pmcid=c.pmcid,
        status=c.status,
        date_revised=c.date_revised,
        has_erratum="ErratumIn" in links,
        has_expression_of_concern="ExpressionOfConcernIn" in links,
        n_words=n_words,
        source_file=source_file,
    )
