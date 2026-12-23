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
import hashlib
import time
from collections.abc import Callable, Sequence
from pathlib import Path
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
        quantize: bool = False,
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
        self.quantized = quantize and self.device == "cpu"
        if self.quantized:
            # int8 weights for every linear layer, activations quantised on the fly. Fast on x86 (fbgemm);
            # Apple's ARM path (qnnpack) is slower than float32, so measure on the target machine.
            torch.ao.quantization.quantize_dynamic(
                self.model.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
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


SHORT_NAMES = {
    "ncbi/MedCPT-Cross-Encoder": "medcpt",
    "BAAI/bge-reranker-base": "bge",
    "cross-encoder/ms-marco-MiniLM-L6-v2": "minilm",
}
"""File-name stems used by ``scripts/rerank_sweep.py`` for cached scores."""


class CachedScoreReranker:
    """Evaluation only: scores computed earlier for the same model (e.g. on a Kaggle GPU) are looked up by
    (question, passage text); any pair not in the cache is scored by the real model, loaded on first need.
    Same numbers as live scoring, without holding the model on a laptop GPU that is short of memory.
    ``hits`` / ``misses`` count lookups so a run can report how much was live."""

    def __init__(self, cache: dict[str, float], fallback: Callable[[], Reranker]) -> None:
        self.cache, self._fallback_factory = cache, fallback
        self._fallback: Reranker | None = None
        self.hits = self.misses = 0

    @staticmethod
    def key(query: str, passage: str) -> str:
        return hashlib.sha1(f"{query}\x00{passage}".encode()).hexdigest()

    @classmethod
    def load(cls, directory: Path, short: str, golden: Path, fallback: Callable[[], Reranker]):
        """``directory`` holds ``scores_<short>.npz`` (question id -> point ids, scores) and
        ``cand_texts.json`` (point id -> passage text), as written by the reranker sweep."""
        import json

        from medrag.eval.golden import load_golden

        texts = json.loads((directory / "cand_texts.json").read_text(encoding="utf-8"))
        questions = {i.id: i.question for i in load_golden(golden)}
        z = np.load(directory / f"scores_{short}.npz")
        cache: dict[str, float] = {}
        for f in z.files:
            if f.endswith("|ids"):
                qid = f[:-4]
                for pid, sc in zip(z[f].tolist(), z[f"{qid}|scores"].tolist(), strict=True):
                    cache[cls.key(questions[qid], texts[str(pid)])] = float(sc)
        return cls(cache, fallback)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        out = np.empty(len(passages), dtype=np.float32)
        missing = []
        for i, p in enumerate(passages):
            v = self.cache.get(self.key(query, p))
            if v is None:
                missing.append(i)
            else:
                out[i] = v
        self.hits += len(passages) - len(missing)
        self.misses += len(missing)
        if missing:
            if self._fallback is None:
                self._fallback = self._fallback_factory()
            out[missing] = self._fallback.score(query, [passages[i] for i in missing])
        return out


def build_reranker(settings: Settings, device: str | None = None) -> Reranker:
    r = settings.retrieval.rerank

    def live() -> CrossEncoderReranker:
        return CrossEncoderReranker(
            r.model, device or r.device, r.batch_size, r.max_length, quantize=r.quantize
        )

    if r.score_cache is not None:
        short = SHORT_NAMES.get(r.model, r.model.rsplit("/", 1)[-1].lower())
        return CachedScoreReranker.load(r.score_cache, short, r.score_cache_golden, live)
    return live()
