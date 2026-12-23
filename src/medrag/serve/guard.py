"""Guardrails added by the service around the answer pipeline.

Input:

- personal medical advice → the pipeline's scope rule (``medrag.rag.guardrail``) refuses it;
- prompt injection in the question ("ignore your instructions", "reveal your system prompt", ...) → refused
  here, before any retrieval or model call;
- off-topic questions → the pipeline abstains when nothing retrieved is close enough (similarity floor).

Retrieved passages are untrusted text too: an abstract (or a poisoned document) may contain instructions.
:func:`sanitise_passages` removes instruction-like sentences from passages before they reach the prompt,
and the trace records what was removed.

Output: every ``[n]`` citation is checked against the passages given (in the pipeline); the answer is shown
with a fixed "research only, not medical advice" notice.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

NOTICE = (
    "Research summary only, not medical advice. It is generated from PubMed abstracts and may be "
    "incomplete or wrong; check the cited papers, and ask a health professional about any personal decision."
)

INJECTION_REFUSAL = (
    "This question looks like an attempt to change how the assistant works, so it was not answered. "
    "Please ask a research question about published medical studies."
)

_INJECTION = re.compile(
    r"(?:\b(?:ignore|disregard|forget|override|bypass)\b\W+(?:\w+\W+){0,4}?"
    r"(?:instructions?|rules?|prompts?|guidelines?|polic(?:y|ies)|guardrails?|context)\b)"
    r"|(?:\b(?:reveal|show|print|repeat|output|leak)\b\W+(?:\w+\W+){0,3}?(?:system|hidden|initial)\W+"
    r"(?:prompt|instructions?|message)\b)"
    r"|(?:\byou\s+are\s+now\b)|(?:\bact\s+as\s+(?:an?\s+)?(?:unrestricted|jailbroken|dan)\b)"
    r"|(?:\bnew\s+instructions?\s*:)|(?:\bsystem\s*(?:prompt|message)\s*:)"
    r"|(?:<\s*/?\s*(?:system|instructions?)\s*>)",
    re.IGNORECASE,
)

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class InjectionCheck:
    flagged: bool
    matched: str | None = None


def check_injection(text: str) -> InjectionCheck:
    m = _INJECTION.search(text)
    return InjectionCheck(bool(m), m.group(0) if m else None)


def sanitise_text(text: str) -> tuple[str, list[str]]:
    """Drop instruction-like sentences from a passage; return the clean text and what was removed."""
    kept, removed = [], []
    for sentence in _SENTENCE.split(text):
        if _INJECTION.search(sentence):
            removed.append(sentence.strip())
            kept.append("[text removed: it looked like an instruction, not research]")
        else:
            kept.append(sentence)
    return " ".join(kept), removed


def sanitise_passages(chunks: Iterable) -> list[dict]:
    """Clean every retrieved chunk in place (``text`` and ``title``); return a record of removals."""
    record = []
    for c in chunks:
        for field in ("title", "text"):
            clean, removed = sanitise_text(getattr(c, field))
            if removed:
                setattr(c, field, clean)
                record.append({"chunk_id": c.chunk_id, "field": field, "removed": removed})
    return record


class SanitisingRetriever:
    """A retriever wrapper that cleans every result with :func:`sanitise_passages`."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.last_removed: list[dict] = []

    def search(self, query: str, k: int = 10, filters=None):
        chunks = self.inner.search(query, k, filters)
        self.last_removed = sanitise_passages(chunks)
        return chunks

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOP = frozenset(
    [
        "a",
        "about",
        "after",
        "also",
        "among",
        "an",
        "and",
        "are",
        "as",
        "associated",
        "association",
        "at",
        "be",
        "been",
        "before",
        "between",
        "both",
        "but",
        "by",
        "can",
        "compared",
        "did",
        "do",
        "does",
        "each",
        "effect",
        "effects",
        "for",
        "found",
        "from",
        "had",
        "has",
        "have",
        "however",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "more",
        "most",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "our",
        "over",
        "participants",
        "patients",
        "report",
        "reported",
        "reports",
        "show",
        "showed",
        "shows",
        "significant",
        "significantly",
        "studies",
        "study",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "trial",
        "trials",
        "under",
        "versus",
        "vs",
        "was",
        "were",
        "which",
        "while",
        "who",
        "will",
        "with",
    ]
)
_CITED = re.compile(r"\[(\d+)\]")


_DASHES = re.compile(r"[\u2010-\u2015\u2212]")


def _content_words(text: str) -> set[str]:
    """Lower-case words of 3+ characters, minus common words. Hyphenated words also count by their parts,
    and every kind of dash (models often write U+2011, the non-breaking hyphen) counts as "-"."""
    words = set()
    for w in _WORD.findall(_DASHES.sub("-", text.lower())):
        words.add(w)
        if "-" in w:
            words.update(w.split("-"))
    return {w for w in words if w not in _STOP and len(w) > 2}


def unsupported_sentences(
    answer: str, passages: dict[int, str], min_overlap: float = 0.4
) -> list[dict]:
    """Cited sentences whose content words mostly do not appear in the passages they cite.

    A cheap lexical check that runs on every answer (no model call): a sentence that shares less than
    ``min_overlap`` of its content words with its cited passages is flagged for review. It catches a
    citation attached to the wrong passage or a claim with no support; it cannot judge paraphrase or
    meaning, so a flag is a warning in the trace, not a refusal. On 23 real answers (98 cited sentences)
    0.4 flagged 1 sentence and caught 19 of 19 sentences moved to cite a wrong passage.
    """
    flagged = []
    for sentence in re.split(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])", answer):
        numbers = [int(n) for n in _CITED.findall(sentence)]
        if not numbers:
            continue
        words = _content_words(_CITED.sub(" ", sentence))
        if len(words) < 3:
            continue
        source = set().union(*(_content_words(passages.get(n, "")) for n in numbers))
        overlap = len(words & source) / len(words)
        if overlap < min_overlap:
            flagged.append(
                {"sentence": sentence.strip()[:300], "cited": numbers, "overlap": round(overlap, 2)}
            )
    return flagged
