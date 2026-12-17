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


def doc_vectors(data: BeirData, encoder: Encoder, cache: Path, batch_size: int = 32) -> np.ndarray:
    """Document vectors, from ``cache`` if it matches the corpus size, else encoded and saved."""
    if cache.exists():
        vecs = np.load(cache)
        if vecs.shape[0] == len(data.doc_ids):
            return vecs
    # Encode shortest first: batches of similar length waste less padding.
    order = np.argsort([len(t) for t in data.doc_texts])
    vecs = np.zeros((len(order), 0), dtype=np.float32)
    parts = []
    step = 512
    for start in range(0, len(order), step):
        idx = order[start : start + step]
        parts.append(encoder.encode_passages([data.doc_texts[i] for i in idx], batch_size))
        log.info("beir.encode", extra={"fields": {"done": start + len(idx), "of": len(order)}})
    vecs = np.zeros((len(order), parts[0].shape[1]), dtype=np.float32)
    vecs[order] = np.concatenate(parts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, vecs)
    return vecs


def evaluate(
    data: BeirData, encoder: Encoder, doc_vecs: np.ndarray, depth: int = 100
) -> dict[str, float]:
    """Exact (brute-force) dense search for every query, then the mean of each metric."""
    qids = list(data.queries)
    start = time.perf_counter()
    q_vecs = encoder.encode_queries([data.queries[q] for q in qids])
    scores = q_vecs @ doc_vecs.T
    top = np.argsort(-scores, axis=1)[:, :depth]
    per: dict[str, list[float]] = {"ndcg@10": [], "recall@10": [], "recall@100": [], "mrr@10": []}
    for row, qid in zip(top, qids, strict=True):
        ranked = [data.doc_ids[i] for i in row]
        grades = data.qrels[qid]
        if not any(g > 0 for g in grades.values()):
            continue
        per["ndcg@10"].append(ndcg_at_k(ranked, grades, 10))
        per["recall@10"].append(recall_at_k(ranked, grades, 10))
        per["recall@100"].append(recall_at_k(ranked, grades, 100))
        per["mrr@10"].append(mrr_at_k(ranked, grades, 10))
    out = {k: mean(v) for k, v in per.items()}
    out["queries"] = float(len(per["ndcg@10"]))
    out["docs"] = float(len(data.doc_ids))
    out["query_s"] = time.perf_counter() - start
    return out
