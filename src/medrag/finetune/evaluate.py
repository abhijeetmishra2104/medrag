"""Score an embedding model on an :class:`~medrag.finetune.data.EvalSet` (exact search, numpy).

The same function scores the base model, every fine-tuned model and MedCPT (which has separate query and
article encoders), so their numbers are comparable. Chunks are ranked by cosine similarity, then reduced to
papers (first chunk of each paper wins), and scored with the evaluation harness's metric functions.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from medrag.eval.metrics import dedupe, mrr_at_k, ndcg_at_k, recall_at_k
from medrag.finetune.data import EvalSet

Encode = Callable[[Sequence[str]], np.ndarray]


@dataclass
class Encoders:
    """How a model turns queries and passages into unit vectors."""

    name: str
    queries: Encode
    passages: Encode


def sentence_transformer(
    model, query_prefix: str, batch_size: int = 64, name: str = ""
) -> Encoders:
    """Encoders for a loaded ``SentenceTransformer`` (bge style: a prefix on queries only)."""

    def enc(texts: Sequence[str]) -> np.ndarray:
        v = model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(v, dtype=np.float32)

    return Encoders(name or "model", lambda q: enc([query_prefix + x for x in q]), enc)


def medcpt(device: str, batch_size: int = 64) -> Encoders:
    """MedCPT's query encoder and article encoder (CLS vectors, normalised for cosine ranking)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    def make(name: str, max_length: int) -> Encode:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(device).eval()
        if device == "cuda":
            model.half()

        @torch.no_grad()
        def enc(texts: Sequence[str]) -> np.ndarray:
            order = np.argsort([-len(t) for t in texts])
            out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
            for s in range(0, len(texts), batch_size):
                idx = order[s : s + batch_size]
                b = tok(
                    [texts[i] for i in idx],
                    truncation=True,
                    max_length=max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(device)
                v = model(**b).last_hidden_state[:, 0].float()
                v = torch.nn.functional.normalize(v, dim=-1)
                out[idx] = v.cpu().numpy()
            return out

        return enc

    return Encoders(
        "ncbi/MedCPT",
        make("ncbi/MedCPT-Query-Encoder", 64),
        make("ncbi/MedCPT-Article-Encoder", 512),
    )


def rank(es: EvalSet, enc: Encoders, depth: int = 100) -> tuple[dict[str, list[int]], dict]:
    """Ranked pmids per query, and timing. Ranks inside each query's pool when the set has pools."""
    t0 = time.perf_counter()
    ids = list(es.corpus)
    pvec = enc.passages([es.corpus[i] for i in ids])
    t1 = time.perf_counter()
    qids = list(es.queries)
    qvec = enc.queries([es.queries[q] for q in qids])
    pos = {pid: n for n, pid in enumerate(ids)}
    ranked: dict[str, list[int]] = {}
    for qi, q in enumerate(qids):
        if es.pool is not None:
            cand = np.array([pos[p] for p in es.pool[q] if p in pos])
        else:
            cand = np.arange(len(ids))
        scores = pvec[cand] @ qvec[qi]
        top = cand[np.argsort(-scores, kind="stable")]
        pmids = [es.pmid_of[ids[i]] for i in top[: depth * 5]]
        ranked[q] = [int(p) for p in dedupe(pmids)][:depth]
    timing = {"passages": len(ids), "passage_seconds": round(t1 - t0, 1)}
    return ranked, timing


def score(es: EvalSet, ranked: dict[str, list[int]]) -> dict[str, float]:
    """Mean paper-level metrics over the set's queries (and per-query values for paired tests)."""
    per: dict[str, list[float]] = {"ndcg@10": [], "recall@10": [], "recall@20": [], "mrr@10": []}
    for q, r in ranked.items():
        g = es.grades.get(q, {})
        per["ndcg@10"].append(ndcg_at_k(r, g, 10))
        per["recall@10"].append(recall_at_k(r, g, 10))
        per["recall@20"].append(recall_at_k(r, g, 20))
        per["mrr@10"].append(mrr_at_k(r, g, 10))
    out: dict = {k: round(float(np.mean(v)), 4) for k, v in per.items()}
    out["n"] = len(ranked)
    out["per_query"] = {k: [round(x, 4) for x in v] for k, v in per.items()}
    out["qids"] = list(ranked)
    return out


def evaluate(es: EvalSet, enc: Encoders) -> dict:
    ranked, timing = rank(es, enc)
    return {**score(es, ranked), **timing}
