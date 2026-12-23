"""Score embedding models on the BEIR medical benchmarks and the golden pools, keeping per-query values.

Runs on a GPU (Kaggle) or the laptop. For each model and BEIR dataset: exact dense search over the whole
benchmark corpus, and the project's default hybrid (weighted fusion with BM25, settings chosen on the own dev
split and never tuned on BEIR). Per-query nDCG@10 is kept so two models can be compared with a paired test on
the same queries.

    python -m medrag.finetune.benchmarks --models models.json --beir-root DIR --out DIR \\
        [--datasets nfcorpus scifact trec-covid] [--pools golden_dev_pool.json ... --chunks DIR]

``models.json``: ``[{"name": "base", "kind": "st", "path": "BAAI/bge-base-en-v1.5"},
{"name": "medcpt", "kind": "medcpt"}, ...]``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from medrag.finetune.evaluate import Encoders, medcpt, sentence_transformer

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


class _BeirEncoder:
    """The interface ``medrag.eval.beir`` expects, over :class:`Encoders`."""

    def __init__(self, enc: Encoders) -> None:
        self.enc = enc

    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self.enc.passages(list(texts))

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self.enc.queries(list(queries))


def load_encoders(spec: dict, device: str) -> Encoders:
    if spec["kind"] == "medcpt":
        return medcpt(device)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(spec["path"], device=device)
    model.max_seq_length = spec.get("max_seq_length", 512)
    if device == "cuda":
        model.half()
    return sentence_transformer(model, spec.get("query_prefix", BGE_PREFIX), name=spec["name"])


def per_query(data, ranked: dict[str, list[int]]) -> dict:
    from medrag.eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k

    out: dict[str, dict[str, float]] = {}
    for qid, rows in ranked.items():
        grades = data.qrels[qid]
        if not any(g > 0 for g in grades.values()):
            continue
        docs = [data.doc_ids[i] for i in rows]
        out[qid] = {
            "ndcg@10": ndcg_at_k(docs, grades, 10),
            "recall@10": recall_at_k(docs, grades, 10),
            "recall@100": recall_at_k(docs, grades, 100),
            "mrr@10": mrr_at_k(docs, grades, 10),
        }
    return out


def summarise(rows: dict[str, dict[str, float]]) -> dict:
    keys = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]
    means = {k: round(float(np.mean([r[k] for r in rows.values()])), 4) for k in keys}
    return {
        **means,
        "queries": len(rows),
        "per_query_ndcg@10": {q: r["ndcg@10"] for q, r in rows.items()},
    }


def beir_one(spec: dict, enc: Encoders, name: str, root: Path, out: Path, bm25_cache: dict) -> dict:
    from medrag.eval import beir as b
    from medrag.index.hybrid import weighted
    from medrag.index.sparse import BM25Index, BM25Params, Doc

    data = b.load(b.download(name, root))
    t0 = time.perf_counter()
    vecs = b.doc_vectors(
        data, _BeirEncoder(enc), out / "vectors" / spec["name"] / f"{name}.npy", 128
    )
    encode_s = time.perf_counter() - t0
    dense = b.dense_hits(data, _BeirEncoder(enc), vecs, 100)
    if (
        name not in bm25_cache
    ):  # same settings as the project's default (bio_nostem, k1 1.2, b 0.75)
        index = BM25Index.build((Doc(i, t) for i, t in enumerate(data.doc_texts)), "bio_nostem")
        bm25_cache[name] = b.bm25_hits(data, index, BM25Params(1.2, 0.75), 100)
    sparse = bm25_cache[name]
    hybrid = {
        q: [i for i, _ in weighted(dense[q][:100], sparse[q][:100], 0.6)] for q in data.queries
    }
    result = {
        "model": spec["name"],
        "dataset": name,
        "docs": len(data.doc_ids),
        "encode_seconds": round(encode_s, 1),
        "dense": summarise(per_query(data, {q: [i for i, _ in h] for q, h in dense.items()})),
        "hybrid_weighted_0.6": summarise(per_query(data, hybrid)),
    }
    print(
        f"{spec['name']} {name}: dense nDCG@10 {result['dense']['ndcg@10']:.4f}, hybrid "
        f"{result['hybrid_weighted_0.6']['ndcg@10']:.4f} ({encode_s:.0f} s to encode)",
        flush=True,
    )
    return result


def main(argv: list[str] | None = None) -> None:
    import torch

    from medrag.finetune.data import EvalSet
    from medrag.finetune.evaluate import evaluate

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", required=True)
    p.add_argument("--beir-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", nargs="*", default=["nfcorpus", "scifact", "trec-covid"])
    p.add_argument("--pools", nargs="*", default=[])
    p.add_argument("--chunks", default=None)
    p.add_argument("--only", nargs="*", help="model names to run")
    a = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(a.models).read_text())
    if a.only:
        specs = [s for s in specs if s["name"] in a.only]
    pools = [EvalSet.load(f, a.chunks) for f in a.pools]
    bm25_cache: dict = {}
    for spec in specs:
        enc = load_encoders(spec, device)
        for es in pools:
            path = out / f"{spec['name']}__{es.name}.json"
            if not path.exists():
                r = evaluate(es, enc)
                path.write_text(json.dumps({"model": spec["name"], "set": es.name, **r}))
                print(f"{spec['name']} {es.name}: nDCG@10 {r['ndcg@10']:.4f}", flush=True)
        for name in a.datasets:
            path = out / f"{spec['name']}__beir_{name}.json"
            if not path.exists():
                r = beir_one(spec, enc, name, Path(a.beir_root), out, bm25_cache)
                path.write_text(json.dumps(r))
        del enc
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
