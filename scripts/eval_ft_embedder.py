"""Evaluate a fine-tuned embedder on the full corpus, without loading a second Qdrant collection.

The corpus was re-embedded on Kaggle (``scripts/kaggle_benchmark.py fetch --vectors`` puts the vectors in
``data/vectors/ft-<run>/``). Here the dense search is exact cosine search over those vectors in memory
(float16, about 0.46 GB for 299,573 chunks); chunk text and metadata come from the main collection, which has
the same point ids. Everything else is the normal harness: the eval config's retriever (dense only, or hybrid
with the reranker), the same golden split, the same metrics. Retrieval only (no answers).

    uv run python scripts/eval_ft_embedder.py --run hn5-n20k-t02-golden --config baseline_dense --split test
    uv run python scripts/eval_ft_embedder.py --run hn5-n20k-t02-golden --config hybrid_medcpt --split test
    uv run python scripts/eval_ft_embedder.py --run hn5-n20k-t02-golden --config hybrid_medcpt \
        --name hybrid_medcpt_ft_embedder --split test   # the row of the final_v1 ablation grid

A Qdrant HNSW search returns almost the same top lists as exact search; exact search is used here because
it needs no new collection (the laptop's Docker VM has 1.4 GB of memory).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from medrag.index.retriever import MAX_CHUNKS_PER_DOC, DenseRetriever, ScoredChunk  # noqa: E402


class ExactDenseRetriever(DenseRetriever):
    """A :class:`DenseRetriever` whose search is exact cosine search over vectors held in memory."""

    def __init__(self, client, collection, encoder, params, ids: np.ndarray, matrix: np.ndarray):
        super().__init__(client, collection, encoder, params)
        self.ids = ids
        self.matrix = matrix

    def search_vector(self, vector, k=10, filters=None, params=None, with_payload=True):
        from medrag.index.sparse import fetch_chunks

        if filters is not None:
            raise NotImplementedError("exact search here has no metadata filters")
        q = np.asarray(vector, dtype=np.float32)
        scores = (self.matrix @ q.astype(self.matrix.dtype)).astype(np.float32)
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        hits = [(int(self.ids[i]), float(scores[i])) for i in top]
        if not with_payload:
            return [
                ScoredChunk(str(pid), pid // MAX_CHUNKS_PER_DOC, s, "", "", similarity=s)
                for pid, s in hits
            ]
        out = fetch_chunks(self.client, self.collection, hits)
        for chunk in out:
            chunk.similarity = chunk.score
        return out


def load_vectors(vectors_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    from medrag.index.embed import read_vectors

    ids, rows = [], []
    for batch in read_vectors(vectors_dir):
        ids.append(np.asarray(batch.column("point_id").to_numpy(), dtype=np.int64))
        vec = np.stack(batch.column("vector").to_numpy(zero_copy_only=False)).astype(np.float32)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True)
        rows.append(vec.astype(np.float16))
    return np.concatenate(ids), np.concatenate(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--run", required=True, help="fine-tuned run name (data/finetune/runs/<run>/model)"
    )
    ap.add_argument("--config", required=True, help="eval config (configs/eval/<name>.yaml)")
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--name",
        default=None,
        help="run name (default <config>_ft-<run>); an ablation grid finds the run by this name",
    )
    ap.add_argument("--device", default=None, help="query encoder device (default: best available)")
    args = ap.parse_args()

    import medrag.index.retriever as retriever_module
    from medrag.eval.runner import EvalConfig, run, settings_for
    from medrag.index.embed import Embedder
    from medrag.index.retriever import SearchParams
    from medrag.index.store import connect
    from medrag.rag.pipeline import build_pipeline

    model = ROOT / "data" / "finetune" / "runs" / args.run / "model"
    vectors = ROOT / "data" / "vectors" / f"ft-{args.run}"
    t0 = time.perf_counter()
    ids, matrix = load_vectors(vectors)
    print(f"{len(ids):,} vectors loaded in {time.perf_counter() - t0:.0f} s", flush=True)

    cfg = EvalConfig.load(args.config)
    cfg.name = args.name or f"{cfg.name}_ft-{args.run}"
    settings = settings_for(cfg)
    s = settings.index

    def exact_dense(settings_, device=None):
        enc = Embedder(str(model), args.device or device, s.query_prefix, s.max_tokens)
        return ExactDenseRetriever(
            connect(s.qdrant_url), s.collection, enc, SearchParams(ef=s.search_ef), ids, matrix
        )

    retriever_module.build_dense_retriever = (
        exact_dense  # used by build_retriever for this run only
    )
    pipeline = build_pipeline(settings)
    result = run(
        cfg,
        split=args.split,
        generate=False,
        use_judge=False,
        settings=settings,
        pipeline=pipeline,
    )
    write_report(result.run_dir, result.records, result.complete)


def write_report(run_dir: Path, records: list, complete: bool) -> None:
    """The same report files as `medrag eval` writes: metrics.json and report.md."""
    import json

    from medrag.eval import report

    meta = json.loads((run_dir / "config.json").read_text())
    meta["run_dir"] = str(run_dir)
    summary = report.summarize(records)
    summary["complete"] = complete
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    (run_dir / "report.md").write_text(report.markdown(summary, records, meta))
    m = summary["metrics"]
    print(run_dir)
    for key in ("recall@10", "recall@20", "ndcg@10", "mrr@10"):
        if key in m and m[key]["n"]:
            v = m[key]
            print(f"  {key:10s} {v['mean']:.3f} [{v['low']:.3f}, {v['high']:.3f}] (n={v['n']})")


if __name__ == "__main__":
    main()
