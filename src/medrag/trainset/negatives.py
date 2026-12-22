"""Hard negatives: passages that look relevant to a query but are not its answer.

1. **Candidates** come from the default first stage: dense and BM25 lists fused by weighted scores
   (alpha 0.6), the same lists the deployed system ranks. A negative the system would really confuse
   teaches more than a random one.
2. Candidates from the query's own paper (another chunk of it) are removed: they are not negatives.
3. Held-out papers (evaluation and benchmark papers) are removed: their text may not appear in training data
   at all, not even as a negative.
4. **False-negative control.** Some candidates do answer the query (another paper with the same finding):
   calling them negatives would teach the model to push away correct answers. Two guards:
   - skip the top ``skip_top`` fused ranks (the ranks most likely to hold a second right answer);
   - a cross-encoder (MedCPT) scores the query against the positive and every candidate; a candidate is
     dropped when its score is above ``abs_threshold`` or within ``margin`` of the positive's score.
5. The survivors are ordered by cross-encoder score (hardest first) and the first ``keep`` are stored with
   their scores, so training can use one, several, or the scores themselves (distillation).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from medrag.index.hybrid import weighted

PER_DOC = 1000


def fused(
    dense_ids: Sequence[int],
    dense_scores: Sequence[float],
    bm25_ids: Sequence[int],
    bm25_scores: Sequence[float],
    alpha: float = 0.6,
) -> list[int]:
    """Point ids in weighted-fusion order (the default first stage)."""
    hits = weighted(
        list(zip(dense_ids, dense_scores, strict=True)),
        list(zip(bm25_ids, bm25_scores, strict=True)),
        alpha,
    )
    return [pid for pid, _ in hits]


def candidate_pool(
    ranked: Sequence[int], pmid: int, held_out: set[int] | frozenset[int], n: int = 30
) -> list[tuple[int, int]]:
    """Up to ``n`` (fused rank, point id) candidates: not the query's own paper, not held out.

    The rank is kept (1-based, in the full fused list) so ``skip_top`` can be applied after scoring.
    """
    out = []
    for rank, pid in enumerate(ranked, start=1):
        p = pid // PER_DOC
        if p == pmid or p in held_out:
            continue
        out.append((rank, pid))
        if len(out) == n:
            break
    return out


@dataclass(frozen=True)
class NegativeRule:
    skip_top: int = 0
    """Drop candidates at fused rank <= skip_top."""
    abs_threshold: float | None = None
    """Drop candidates whose cross-encoder score is >= this (raw MedCPT logit)."""
    margin: float | None = None
    """Drop candidates scoring >= positive score - margin."""
    keep: int = 10
    one_per_paper: bool = True


def select(
    candidates: Iterable[tuple[int, int, float]], positive_score: float, rule: NegativeRule
) -> tuple[list[tuple[int, int, float]], dict[str, int]]:
    """Filter (rank, point id, ce score) candidates; return the kept ones (hardest first) and drop counts."""
    dropped = {"top_rank": 0, "abs_threshold": 0, "near_positive": 0, "same_paper": 0}
    kept = []
    papers: set[int] = set()
    for rank, pid, score in candidates:
        if rank <= rule.skip_top:
            dropped["top_rank"] += 1
            continue
        if rule.abs_threshold is not None and score >= rule.abs_threshold:
            dropped["abs_threshold"] += 1
            continue
        if rule.margin is not None and score >= positive_score - rule.margin:
            dropped["near_positive"] += 1
            continue
        kept.append((rank, pid, score))
    kept.sort(key=lambda x: -x[2])
    out = []
    for c in kept:
        p = c[1] // PER_DOC
        if rule.one_per_paper and p in papers:
            dropped["same_paper"] += 1
            continue
        papers.add(p)
        out.append(c)
    return out[: rule.keep], dropped
