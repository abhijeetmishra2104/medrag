"""Rerankers: read the question and a candidate passage *together* and score how well the passage answers it.

A bi-encoder (the dense search) turns question and passage into vectors separately and compares them: fast,
because passage vectors are computed once, but the two texts never "see" each other. A cross-encoder feeds
"question [SEP] passage" through one transformer, so every question word can attend to every passage word:
more accurate, but it must run once per (question, passage) pair at query time. So it only re-scores the
first stage's top N candidates.

``RerankingRetriever`` wraps any ``Retriever``: fetch ``depth`` candidates, re-score them, return the best k.
The chunk's ``score`` becomes the reranker score; ``similarity`` (dense cosine) is kept for the abstain rule.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np

from medrag.index.retriever import Retriever, ScoredChunk, SearchFilter
from medrag.logs import get_logger

if TYPE_CHECKING:
    from medrag.config import Settings

log = get_logger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """One relevance score per passage (higher = more relevant); only the order matters."""
        ...


def passage_text(chunk: ScoredChunk) -> str:
    """The text a reranker reads: title and chunk text, as both indexes store it."""
    return f"{chunk.title} {chunk.text}".strip()


class CrossEncoderReranker:
    """A Hugging Face cross-encoder (sequence classification, one output) through sentence-transformers.

    Pairs are sorted by length before batching so each batch pads little (pairs can be 40 or 400 tokens).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        from medrag.index.embed import pick_device

        self.name = model_name
        self.device = pick_device(device)
        self.batch_size = batch_size
        # Raw logits, not sigmoid probabilities: the sigmoid saturates at 1.0 in float32 and turns real
        # differences between strong candidates into ties.
        self.model = CrossEncoder(
            model_name, device=self.device, max_length=max_length, activation_fn=torch.nn.Identity()
        )

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        order = np.argsort([len(p) for p in passages], kind="stable")
        pairs = [(query, passages[i]) for i in order]
        raw = self.model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True
        )
        out = np.empty(len(passages), dtype=np.float32)
        out[order] = np.asarray(raw, dtype=np.float32).reshape(-1)
        return out


def rerank(
    query: str, chunks: Sequence[ScoredChunk], reranker: Reranker, depth: int | None = None
) -> list[ScoredChunk]:
    """Re-score the first ``depth`` chunks (all if None) and put them first, best first; the rest keep
    their order after them. Ties keep the first stage's order."""
    head = list(chunks[:depth] if depth else chunks)
    tail = list(chunks[len(head) :])
    scores = reranker.score(query, [passage_text(c) for c in head])
    order = np.argsort(-scores, kind="stable")
    ranked = []
    for i in order:
        c = head[int(i)]
        meta = {**c.metadata, "first_stage_score": c.score, "first_stage_rank": int(i) + 1}
        ranked.append(dataclasses.replace(c, score=float(scores[int(i)]), metadata=meta))
    return ranked + tail


class RerankingRetriever:
    """First stage (any retriever) for ``depth`` candidates, then a reranker; returns the best ``k``."""

    def __init__(self, base: Retriever, reranker: Reranker, depth: int = 50) -> None:
        self.base, self.reranker, self.depth = base, reranker, depth
        self.last_timings_ms: dict[str, float] = {}

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        t0 = time.perf_counter()
        candidates = self.base.search(query, max(self.depth, k), filters)
        t1 = time.perf_counter()
        ranked = rerank(query, candidates, self.reranker, self.depth)
        t2 = time.perf_counter()
        self.last_timings_ms = {
            "first_stage": round(1000 * (t1 - t0), 1),
            "rerank": round(1000 * (t2 - t1), 1),
        }
        return ranked[:k]

    def __getattr__(self, name: str):  # pass through e.g. ``client`` of the wrapped retriever
        return getattr(self.base, name)


def build_reranker(settings: Settings, device: str | None = None) -> CrossEncoderReranker:
    r = settings.retrieval.rerank
    return CrossEncoderReranker(r.model, device or r.device, r.batch_size, r.max_length)
