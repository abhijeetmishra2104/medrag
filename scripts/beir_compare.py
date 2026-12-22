"""Paired comparison of retrievers on BEIR, per query: B minus A with a 95% bootstrap interval.

    uv run python scripts/beir_compare.py nfcorpus scifact trec-covid

Uses the configured embedding model (cached document vectors) and ``retrieval`` settings.
"""

from __future__ import annotations

import sys
from pathlib import Path

from medrag.config import load_settings
from medrag.eval import beir as b
from medrag.eval.metrics import ndcg_at_k, recall_at_k
from medrag.eval.stats import bootstrap_ci, paired_bootstrap
from medrag.index.embed import Embedder, model_slug
from medrag.index.hybrid import rrf, weighted
from medrag.index.sparse import BM25Index, BM25Params, Doc


def per_query(data: b.BeirData, ranked: dict[str, list[int]], metric: str) -> dict[str, float]:
    out = {}
    for q, rows in ranked.items():
        grades = data.qrels[q]
        if not any(g > 0 for g in grades.values()):
            continue
        docs = [data.doc_ids[i] for i in rows]
        out[q] = (
            ndcg_at_k(docs, grades, 10) if metric == "ndcg@10" else recall_at_k(docs, grades, 100)
        )
    return out


def main() -> None:
    settings = load_settings()
    s, sp, hy = settings.index, settings.retrieval.sparse, settings.retrieval.hybrid
    encoder = Embedder(s.embed_model, s.device, s.query_prefix, s.max_tokens)
    for name in sys.argv[1:]:
        data = b.load(Path("data/beir") / name)
        vecs = b.doc_vectors(
            data, encoder, Path("data/beir/vectors") / model_slug(s.embed_model) / f"{name}.npy"
        )
        depth = max(100, hy.dense_depth, hy.sparse_depth)  # same as `medrag eval beir`
        dense = b.dense_hits(data, encoder, vecs, depth)
        index = BM25Index.build((Doc(i, t) for i, t in enumerate(data.doc_texts)), sp.variant)
        sparse = b.bm25_hits(data, index, BM25Params(sp.k1, sp.b), depth)
        ranks = {
            "dense": {q: [i for i, _ in h] for q, h in dense.items()},
            "bm25": {q: [i for i, _ in h] for q, h in sparse.items()},
            "rrf": {
                q: [
                    i
                    for i, _ in rrf(
                        [dense[q][: hy.dense_depth], sparse[q][: hy.sparse_depth]], hy.rrf_c
                    )
                ]
                for q in data.queries
            },
            "weighted": {
                q: [
                    i
                    for i, _ in weighted(
                        dense[q][: hy.dense_depth], sparse[q][: hy.sparse_depth], hy.alpha
                    )
                ]
                for q in data.queries
            },
        }
        for metric in ("ndcg@10", "recall@100"):
            vals = {k: per_query(data, r, metric) for k, r in ranks.items()}
            qs = list(vals["dense"])
            print(f"{name} {metric} (n={len(qs)})")
            for k in ("dense", "bm25", "rrf", "weighted"):
                ci = bootstrap_ci([vals[k][q] for q in qs])
                line = f"  {k:9s} {ci.mean:.3f} [{ci.low:.3f}, {ci.high:.3f}]"
                if k != "dense":
                    c = paired_bootstrap([vals["dense"][q] for q in qs], [vals[k][q] for q in qs])
                    line += (
                        f"   vs dense {c.diff.mean:+.3f} [{c.diff.low:+.3f}, {c.diff.high:+.3f}] "
                        f"p={c.p_value:.4f} better {c.wins} / worse {c.losses}"
                    )
                print(line, flush=True)


if __name__ == "__main__":
    main()
