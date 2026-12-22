"""Public retrieval benchmarks in BEIR format (NFCorpus, SciFact, TREC-COVID), retriever only.

A BEIR dataset is a folder with ``corpus.jsonl`` ({"_id", "title", "text"}), ``queries.jsonl``
({"_id", "text"}) and ``qrels/test.tsv`` (query-id, corpus-id, score, with a header line). These sets are
small enough to search exactly in memory: embed every document once (cached as ``.npy`` next to the
data), multiply by the query vectors, and rank. Scores use the same metric code as the golden set, with
graded gains for nDCG@10 as ``trec_eval`` computes it, so they can be compared with published BEIR
tables. The datasets are downloaded for local use only and never committed.
"""

from __future__ import annotations

import json
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from medrag.eval.metrics import mean, mrr_at_k, ndcg_at_k, recall_at_k
from medrag.logs import get_logger

log = get_logger(__name__)

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
DATASETS = ("nfcorpus", "scifact", "trec-covid")


class Encoder(Protocol):
    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...
    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray: ...


@dataclass
class BeirData:
    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def download(name: str, root: Path) -> Path:
    """Fetch and unzip ``name`` into ``root/name`` unless it is there already."""
    target = root / name
    if (target / "corpus.jsonl").exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / f"{name}.zip"
    part = zip_path.with_suffix(".zip.part")
    for attempt in range(1, 4):  # the university server is sometimes slow to answer
        try:
            with httpx.stream(
                "GET", BEIR_URL.format(name=name), timeout=300, follow_redirects=True
            ) as r:
                r.raise_for_status()
                with part.open("wb") as f:
                    for block in r.iter_bytes(1 << 20):
                        f.write(block)
            break
        except httpx.HTTPError as exc:
            log.warning(
                "beir.download_retry", extra={"fields": {"attempt": attempt, "error": str(exc)}}
            )
            if attempt == 3:
                raise
            time.sleep(10 * attempt)
    part.replace(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():  # every member must stay inside root
            if member.startswith("/") or ".." in Path(member).parts:
                raise ValueError(f"unsafe path in {zip_path}: {member}")
        z.extractall(root)
    zip_path.unlink()
    return target


def load(folder: Path, split: str = "test") -> BeirData:
    doc_ids, doc_texts = [], []
    with (folder / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            doc_ids.append(str(d["_id"]))
            title, text = d.get("title") or "", d.get("text") or ""
            doc_texts.append(f"{title} {text}".strip())
    qrels: dict[str, dict[str, int]] = {}
    with (folder / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {}
    with (folder / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if str(d["_id"]) in qrels:
                queries[str(d["_id"])] = str(d["text"])
    return BeirData(folder.name, doc_ids, doc_texts, queries, qrels)


def doc_vectors(
    data: BeirData, encoder: Encoder, cache: Path, batch_size: int = 32, block: int = 4096
) -> np.ndarray:
    """Document vectors, from ``cache`` if it matches the corpus size, else encoded and saved.

    Encoding goes block by block (shortest texts first, so batches pad little), and each finished block is
    saved next to the cache file: a stopped run resumes at the first missing block.
    """
    if cache.exists():
        vecs = np.load(cache)
        if vecs.shape[0] == len(data.doc_ids):
            return vecs
    order = np.argsort([len(t) for t in data.doc_texts], kind="stable")
    parts_dir = cache.with_suffix(".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for start in range(0, len(order), block):
        part_path = parts_dir / f"{start:08d}-{len(order)}.npy"
        if part_path.exists():
            parts.append(np.load(part_path))
            continue
        idx = order[start : start + block]
        vec = encoder.encode_passages([data.doc_texts[i] for i in idx], batch_size)
        np.save(part_path, vec)
        parts.append(vec)
        log.info("beir.encode", extra={"fields": {"done": start + len(idx), "of": len(order)}})
    vecs = np.zeros((len(order), parts[0].shape[1]), dtype=np.float32)
    vecs[order] = np.concatenate(parts)
    np.save(cache, vecs)
    for f in parts_dir.glob("*.npy"):
        f.unlink()
    parts_dir.rmdir()
    return vecs


def score_rankings(data: BeirData, ranked: dict[str, list[int]]) -> dict[str, float]:
    """Mean metrics over queries with at least one relevant document. ``ranked``: doc indexes per query."""
    per: dict[str, list[float]] = {"ndcg@10": [], "recall@10": [], "recall@100": [], "mrr@10": []}
    for qid, rows in ranked.items():
        grades = data.qrels[qid]
        if not any(g > 0 for g in grades.values()):
            continue
        docs = [data.doc_ids[i] for i in rows]
        per["ndcg@10"].append(ndcg_at_k(docs, grades, 10))
        per["recall@10"].append(recall_at_k(docs, grades, 10))
        per["recall@100"].append(recall_at_k(docs, grades, 100))
        per["mrr@10"].append(mrr_at_k(docs, grades, 10))
    out = {k: mean(v) for k, v in per.items()}
    out["queries"] = float(len(per["ndcg@10"]))
    out["docs"] = float(len(data.doc_ids))
    return out


def dense_hits(
    data: BeirData, encoder: Encoder, doc_vecs: np.ndarray, depth: int = 100
) -> dict[str, list[tuple[int, float]]]:
    """Exact (brute-force) dense search: (doc index, cosine) pairs per query, best first."""
    qids = list(data.queries)
    q_vecs = encoder.encode_queries([data.queries[q] for q in qids])
    out: dict[str, list[tuple[int, float]]] = {}
    for start in range(0, len(qids), 256):  # bounded memory on big corpora
        scores = q_vecs[start : start + 256] @ doc_vecs.T
        top = np.argsort(-scores, axis=1)[:, :depth]
        for r, qid in enumerate(qids[start : start + 256]):
            out[qid] = [(int(i), float(scores[r, i])) for i in top[r]]
    return out


def bm25_hits(
    data: BeirData, index, params, depth: int = 100
) -> dict[str, list[tuple[int, float]]]:
    """BM25 search over an index whose ``point_ids`` are the document positions."""
    return {qid: index.top(q, depth, params) for qid, q in data.queries.items()}


def evaluate(
    data: BeirData, encoder: Encoder, doc_vecs: np.ndarray, depth: int = 100
) -> dict[str, float]:
    """Exact dense search for every query, then the mean of each metric."""
    start = time.perf_counter()
    hits = dense_hits(data, encoder, doc_vecs, depth)
    out = score_rankings(data, {q: [i for i, _ in h] for q, h in hits.items()})
    out["query_s"] = time.perf_counter() - start
    return out
