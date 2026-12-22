"""Cheap checks that throw out bad synthetic queries before any retrieval or GPU time is spent.

Every check returns a short reason so the dataset card can count rejections per reason:

- ``unparsed``: the model's reply had no JSON object with all three styles.
- ``length``: too short or too long for its style (word counts).
- ``mentions_source``: talks about "this study", "the authors", "the abstract"... A searcher has not seen
  the paper, so such a query is not a real search.
- ``copies_passage``: shares a run of ``max_copy_run`` or more consecutive words with the passage. A copied
  query teaches only string matching, which BM25 already does.
- ``has_result_number``: contains a result number of the passage (a decimal, a percentage or a p-value
  that appears in the text); a searcher does not know the answer before searching.
- ``duplicate``: the same normalised text as a query already kept (any passage, any style).
- ``eval_overlap``: equal to, or a near copy of, an evaluation question (see ``leakage``).

Round-trip consistency (the query must find its own passage) needs retrieval; see ``round_trip``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from medrag.trainset.leakage import QueryIndex, normalize

LENGTHS = {"keyword": (2, 12), "question": (5, 40), "clinical": (6, 50)}
"""Allowed word counts per style (inclusive). Wider than the prompt asks, so only real failures go."""

_SOURCE = re.compile(
    r"\b(this|the present|the current|our|these) (study|studies|paper|article|trial|research|"
    r"abstract|passage|analysis|review|report|work|investigation|cohort)\b|\bthe authors?\b|"
    r"\b(the|this) (abstract|passage|text)\b|\babove\b|\baccording to the\b",
    re.I,
)
_RESULT_NUMBER = re.compile(r"\d+(?:\.\d+)?\s*%|\b\d+\.\d+\b|\bp\s*[<=>]\s*0?\.\d+", re.I)


def n_words(text: str) -> int:
    return len(text.split())


def longest_shared_run(query: str, passage: str) -> int:
    """Length (in words) of the longest run of consecutive words the query shares with the passage."""
    q, p = normalize(query).split(), normalize(passage).split()
    if not q or not p:
        return 0
    grams = {}
    best = 0
    # Grow n while some n-gram of the query is in the passage (sets of passage n-grams per n).
    n = 1
    while n <= len(q):
        if n not in grams:
            grams[n] = {tuple(p[i : i + n]) for i in range(len(p) - n + 1)}
        if any(tuple(q[i : i + n]) in grams[n] for i in range(len(q) - n + 1)):
            best = n
            n += 1
        else:
            break
    return best


def result_numbers(query: str, passage: str) -> list[str]:
    """Result-like numbers in the query (decimals, percentages, p-values) that occur in the passage."""
    out = []
    for m in _RESULT_NUMBER.finditer(query):
        digits = re.sub(r"[^\d.]", "", m.group(0)).strip(".")
        if digits and digits in passage:
            out.append(m.group(0))
    return out


@dataclass
class RuleChecker:
    eval_index: QueryIndex | None = None
    max_copy_run: int = 6

    def __post_init__(self) -> None:
        self.seen: set[str] = set()

    def check(self, style: str, query: str, passage: str) -> str | None:
        """The first failed rule, or None when the query passes (it is then remembered as seen)."""
        lo, hi = LENGTHS[style]
        if not lo <= n_words(query) <= hi:
            return "length"
        if _SOURCE.search(query):
            return "mentions_source"
        if longest_shared_run(query, passage) >= self.max_copy_run:
            return "copies_passage"
        if result_numbers(query, passage):
            return "has_result_number"
        key = normalize(query)
        if key in self.seen:
            return "duplicate"
        if self.eval_index is not None and self.eval_index.match(query) is not None:
            return "eval_overlap"
        self.seen.add(key)
        return None


# --- round trip ----------------------------------------------------------------------------------------


def rank_of(ids: Sequence[int], wanted: int) -> int | None:
    """1-based rank of ``wanted`` in ``ids``, or None when absent."""
    for i, x in enumerate(ids, start=1):
        if x == wanted:
            return i
    return None


def paper_rank(ids: Sequence[int], pmid: int, per_doc: int = 1000) -> int | None:
    """1-based rank of the first chunk of paper ``pmid`` (point id = pmid * 1000 + chunk index)."""
    for i, x in enumerate(ids, start=1):
        if x // per_doc == pmid:
            return i
    return None
