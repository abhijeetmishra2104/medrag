"""Retrieval and answer metrics, computed per question and then averaged.

Retrieval is judged at the paper level: chunks are turned into a ranked list of PMIDs (first chunk of a
paper wins its rank), because a question is answered by a paper, not by a slice of one.

Relevance labels are graded: 0 = not relevant, 1 = partly relevant (on topic, helps), 2 = answers the
question. A paper counts as relevant for recall and MRR when its grade is at least ``min_grade`` (1).
nDCG uses the grade itself as the gain, as ``trec_eval`` and BEIR do, so numbers can be compared with
published BEIR tables. A paper with no label at all is treated as not relevant; ``judged_at_k`` reports
how often that happened, so holes in the labels stay visible.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Grades = Mapping[Any, int]
"""Document id (an int or a str) -> relevance grade for one question."""


def dedupe(ids: Iterable[int | str]) -> list[int | str]:
    """Keep the first occurrence of each id, in order: chunk ranks -> paper ranks."""
    seen: dict[int | str, None] = {}
    for i in ids:
        seen.setdefault(i, None)
    return list(seen)


def _relevant(grades: Grades, min_grade: int) -> set[int | str]:
    return {d for d, g in grades.items() if g >= min_grade}


def recall_at_k(ranked: Sequence[int | str], grades: Grades, k: int, min_grade: int = 1) -> float:
    """Share of the relevant documents that appear in the top ``k``.

    4 relevant papers, 3 of them in the top 10 -> 0.75. Undefined (raises) when nothing is relevant.
    """
    relevant = _relevant(grades, min_grade)
    if not relevant:
        raise ValueError("recall is undefined for a question with no relevant documents")
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def precision_at_k(
    ranked: Sequence[int | str], grades: Grades, k: int, min_grade: int = 1
) -> float:
    """Share of the top ``k`` positions filled by relevant documents (empty positions count as misses)."""
    relevant = _relevant(grades, min_grade)
    return sum(1 for d in ranked[:k] if d in relevant) / k


def mrr_at_k(ranked: Sequence[int | str], grades: Grades, k: int = 10, min_grade: int = 1) -> float:
    """1 / rank of the first relevant document in the top ``k``; 0 if none is there.

    First relevant paper at rank 2 -> 0.5.
    """
    relevant = _relevant(grades, min_grade)
    for rank, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            return 1.0 / rank
    return 0.0


def hit_at_k(ranked: Sequence[int | str], grades: Grades, k: int, min_grade: int = 1) -> float:
    """1 if at least one relevant document is in the top ``k``, else 0."""
    relevant = _relevant(grades, min_grade)
    return 1.0 if relevant.intersection(ranked[:k]) else 0.0


def dcg(gains: Sequence[float]) -> float:
    """Discounted cumulative gain: the gain at rank r is divided by log2(r + 1)."""
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains, start=1))


def ndcg_at_k(ranked: Sequence[int | str], grades: Grades, k: int = 10) -> float:
    """DCG of our top ``k`` divided by the DCG of the best possible top ``k`` (linear gains).

    1.0 means every relevant paper is ranked as high as it could be. Undefined when nothing is relevant.
    """
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    if not ideal:
        raise ValueError("nDCG is undefined for a question with no relevant documents")
    gains = [float(grades.get(d, 0)) for d in ranked[:k]]
    return dcg(gains) / dcg(ideal)


def judged_at_k(ranked: Sequence[int | str], grades: Grades, k: int = 10) -> float:
    """Share of the top ``k`` that has a relevance label (of any grade). Low = metrics are a lower bound."""
    top = ranked[:k]
    if not top:
        return 1.0
    return sum(1 for d in top if d in grades) / len(top)


RETRIEVAL_KS = (5, 10, 20)


def retrieval_scores(ranked: Sequence[int | str], grades: Grades) -> dict[str, float]:
    """All retrieval metrics for one question (which must have at least one relevant document)."""
    out: dict[str, float] = {}
    for k in RETRIEVAL_KS:
        out[f"recall@{k}"] = recall_at_k(ranked, grades, k)
    out["ndcg@10"] = ndcg_at_k(ranked, grades, 10)
    out["mrr@10"] = mrr_at_k(ranked, grades, 10)
    out["hit@1"] = hit_at_k(ranked, grades, 1)
    out["judged@10"] = judged_at_k(ranked, grades, 10)
    return out


# --- answers ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AbstentionCounts:
    """Did the system answer when it should, and hold back when it should?

    "Abstain" here means: replied that the papers do not answer the question.
    """

    should_answer_answered: int = 0
    should_answer_abstained: int = 0
    should_abstain_abstained: int = 0
    should_abstain_answered: int = 0

    @property
    def total(self) -> int:
        return (
            self.should_answer_answered
            + self.should_answer_abstained
            + self.should_abstain_abstained
            + self.should_abstain_answered
        )

    @property
    def accuracy(self) -> float:
        """Share of questions where the answer/abstain choice was right."""
        right = self.should_answer_answered + self.should_abstain_abstained
        return right / self.total if self.total else float("nan")

    @property
    def abstain_recall(self) -> float:
        """Of the questions the papers cannot answer, the share where the system said so."""
        n = self.should_abstain_abstained + self.should_abstain_answered
        return self.should_abstain_abstained / n if n else float("nan")

    @property
    def abstain_precision(self) -> float:
        """Of the times the system abstained, the share where abstaining was right."""
        n = self.should_abstain_abstained + self.should_answer_abstained
        return self.should_abstain_abstained / n if n else float("nan")

    @property
    def false_abstain_rate(self) -> float:
        """Of the questions the papers can answer, the share the system wrongly refused to answer."""
        n = self.should_answer_answered + self.should_answer_abstained
        return self.should_answer_abstained / n if n else float("nan")


def abstention_counts(pairs: Iterable[tuple[bool, bool]]) -> AbstentionCounts:
    """``pairs`` = (should_answer, did_answer) per question."""
    c = {"aa": 0, "ab": 0, "bb": 0, "ba": 0}
    for should, did in pairs:
        key = ("a" if should else "b") + ("a" if did else "b")
        c[key] += 1
    return AbstentionCounts(c["aa"], c["ab"], c["bb"], c["ba"])


@dataclass(frozen=True)
class SentenceJudgement:
    """The judge's verdict on one sentence of an answer."""

    supported: str
    """Does any passage support it: "full", "partial" or "none"."""
    cited: list[int]
    """Passage numbers the sentence cites."""
    cited_support: str
    """Do the cited passages, together, support it: "full", "partial" or "none" (none if no citation)."""
    irrelevant_citations: list[int]
    """Cited passages that support no part of the sentence."""


_SUPPORT = {"full": 1.0, "partial": 0.5, "none": 0.0}


def faithfulness(sentences: Sequence[SentenceJudgement]) -> float:
    """Share of answer sentences the passages support (full = 1, partial = 0.5, none = 0).

    5 sentences, 4 fully supported and 1 partly -> 0.9. An answer with no claim sentences scores 1.0.
    """
    if not sentences:
        return 1.0
    return sum(_SUPPORT[s.supported] for s in sentences) / len(sentences)


def citation_recall(sentences: Sequence[SentenceJudgement]) -> float:
    """Share of sentences fully supported by the passages they cite (an uncited sentence scores 0).

    This is the ALCE "citation recall": does each claim come with citations that back it up?
    """
    if not sentences:
        return 1.0
    return sum(1 for s in sentences if s.cited and s.cited_support == "full") / len(sentences)


def citation_precision(sentences: Sequence[SentenceJudgement]) -> float:
    """Share of citations that support at least part of their sentence. NaN when nothing is cited.

    3 citations, one of them to a passage that says nothing about the sentence -> 2/3.
    """
    total = sum(len(s.cited) for s in sentences)
    if total == 0:
        return float("nan")
    bad = sum(len(set(s.irrelevant_citations).intersection(s.cited)) for s in sentences)
    return (total - bad) / total


CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
"""Answer correctness against the gold answer, as judged: partial answers earn half."""


def mean(values: Iterable[float]) -> float:
    """Average that skips NaN (questions where a metric does not apply). NaN if nothing is left."""
    kept = [v for v in values if not math.isnan(v)]
    return sum(kept) / len(kept) if kept else float("nan")


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100): p95 of 20 values is the 19th smallest."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]
