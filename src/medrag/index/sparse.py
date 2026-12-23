"""Keyword search with BM25, on the same chunks (and the same ids) as the dense index.

BM25 in one line: a chunk scores higher for each query term it contains, more for rare terms (IDF), with
diminishing returns for repeats (``k1``) and a penalty for long chunks (``b``). For each query term ``t``:

    idf(t) * tf / (tf + k1 * (1 - b + b * len / avg_len))      idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

This is Lucene's formula (also ``bm25s`` "lucene"), which drops a constant ``(k1 + 1)`` factor that does
not change the ranking.

Storage: the raw term counts, column by column (a CSC sparse matrix: for every term, the chunks that
contain it and how often). Because counts are stored, not finished scores, ``k1`` and ``b`` can be changed
at query time without rebuilding. Files are plain ``.npy`` arrays opened with memory mapping, so a search
reads only the columns of its query terms. The full index is about 0.4 GB on disk.
"""

from __future__ import annotations

import json
import time
from array import array
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from medrag.index.chunk import MAX_CHUNKS_PER_DOC
from medrag.index.retriever import ScoredChunk, SearchFilter
from medrag.index.tokenize import Variant, tokenize
from medrag.logs import get_logger

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from medrag.config import Settings

log = get_logger(__name__)

MAX_PUBTYPE_BITS = 63
INDEX_VERSION = 1


@dataclass
class BM25Params:
    k1: float = 1.2
    """How fast extra repeats of a term stop helping. 0 = only presence counts; large = counts keep adding."""
    b: float = 0.75
    """How much long chunks are penalised. 0 = no length penalty; 1 = full normalisation by length."""


@dataclass
class Doc:
    """One chunk to index: its vector-store id, its text and the fields filters use."""

    point_id: int
    text: str
    year: int | None = None
    publication_types: Sequence[str] = ()
    has_erratum: bool = False


class BM25Index:
    """Term counts in CSC layout plus per-chunk lengths and filter fields."""

    def __init__(
        self,
        indptr: np.ndarray,
        doc_idx: np.ndarray,
        tf: np.ndarray,
        doc_len: np.ndarray,
        point_ids: np.ndarray,
        vocab: dict[str, int],
        variant: Variant,
        years: np.ndarray | None = None,
        erratum: np.ndarray | None = None,
        pubtype_bits: np.ndarray | None = None,
        pubtypes: Sequence[str] = (),
        meta: dict | None = None,
    ) -> None:
        self.indptr, self.doc_idx, self.tf = indptr, doc_idx, tf
        self.doc_len, self.point_ids, self.vocab, self.variant = doc_len, point_ids, vocab, variant
        n = len(doc_len)
        self.years = years if years is not None else np.zeros(n, np.int16)
        self.erratum = erratum if erratum is not None else np.zeros(n, bool)
        self.pubtype_bits = pubtype_bits if pubtype_bits is not None else np.zeros(n, np.int64)
        self.pubtypes = list(pubtypes)
        self.meta = meta or {}
        self.n_docs = n
        self.avg_len = float(np.mean(doc_len)) if n else 0.0
        df = np.diff(indptr).astype(np.float64)
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self._norm_cache: dict[tuple[float, float], np.ndarray] = {}

    # ---- building ------------------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        docs: Iterable[Doc],
        variant: Variant = "bio",
        progress: Callable[[int], None] | None = None,
    ) -> BM25Index:
        """One pass over the chunks; memory is about 12 bytes per (chunk, distinct term) pair."""
        vocab: dict[str, int] = {}
        doc_col, term_col, tf_col = array("i"), array("i"), array("i")
        doc_len, point_ids, years, erratum, bits = (
            array("i"),
            array("q"),
            array("h"),
            array("b"),
            array("q"),
        )
        pubtype_index: dict[str, int] = {}
        for d_i, doc in enumerate(docs):
            terms = tokenize(doc.text, variant)
            counts = Counter(terms)
            for term, c in counts.items():
                t = vocab.setdefault(term, len(vocab))
                doc_col.append(d_i)
                term_col.append(t)
                tf_col.append(c)
            doc_len.append(len(terms))
            point_ids.append(doc.point_id)
            years.append(doc.year or 0)
            erratum.append(1 if doc.has_erratum else 0)
            mask = 0
            for p in doc.publication_types:
                bit = pubtype_index.get(p)
                if bit is None and len(pubtype_index) < MAX_PUBTYPE_BITS:
                    bit = pubtype_index[p] = len(pubtype_index)
                if bit is not None:
                    mask |= 1 << bit
            bits.append(mask)
            if progress and (d_i + 1) % 25_000 == 0:
                progress(d_i + 1)
        docs_a = np.frombuffer(doc_col, dtype=np.int32)
        terms_a = np.frombuffer(term_col, dtype=np.int32)
        tf_a = np.frombuffer(tf_col, dtype=np.int32)
        # Group by term; a stable sort keeps chunks in index order inside each term.
        order = np.argsort(terms_a, kind="stable")
        counts_per_term = np.bincount(terms_a, minlength=len(vocab))
        indptr = np.zeros(len(vocab) + 1, dtype=np.int64)
        np.cumsum(counts_per_term, out=indptr[1:])
        return cls(
            indptr=indptr,
            doc_idx=docs_a[order].astype(np.int32),
            tf=np.minimum(tf_a[order], np.iinfo(np.uint16).max).astype(np.uint16),
            doc_len=np.frombuffer(doc_len, dtype=np.int32).copy(),
            point_ids=np.frombuffer(point_ids, dtype=np.int64).copy(),
            vocab=vocab,
            variant=variant,
            years=np.frombuffer(years, dtype=np.int16).copy(),
            erratum=np.frombuffer(erratum, dtype=np.int8).astype(bool),
            pubtype_bits=np.frombuffer(bits, dtype=np.int64).copy(),
            pubtypes=sorted(pubtype_index, key=pubtype_index.__getitem__),
        )

    # ---- saving and loading --------------------------------------------------------------------
    ARRAYS = ("indptr", "doc_idx", "tf", "doc_len", "point_ids", "years", "erratum", "pubtype_bits")

    def save(self, path: Path, extra_meta: dict | None = None) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for name in self.ARRAYS:
            np.save(path / f"{name}.npy", getattr(self, name))
        (path / "vocab.json").write_text(
            json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8"
        )
        meta = {
            "version": INDEX_VERSION,
            "variant": self.variant,
            "n_docs": self.n_docs,
            "n_terms": len(self.vocab),
            "n_postings": len(self.doc_idx),
            "avg_len": self.avg_len,
            "pubtypes": self.pubtypes,
            **self.meta,
            **(extra_meta or {}),
        }
        # Written last: its presence marks a complete index.
        (path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, mmap: bool = True) -> BM25Index:
        meta_path = path / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"no BM25 index at {path} (run `medrag bm25-index`)")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mode: Literal["r"] | None = "r" if mmap else None
        arrays = {name: np.load(path / f"{name}.npy", mmap_mode=mode) for name in cls.ARRAYS}
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        return cls(
            vocab=vocab,
            variant=meta["variant"],
            pubtypes=meta.get("pubtypes", []),
            meta=meta,
            **arrays,
        )

    # ---- scoring -------------------------------------------------------------------------------
    def _norm(self, params: BM25Params) -> np.ndarray:
        key = (params.k1, params.b)
        if key not in self._norm_cache:
            dl = np.asarray(self.doc_len, dtype=np.float32)
            self._norm_cache = {
                key: (params.k1 * (1 - params.b + params.b * dl / self.avg_len)).astype(np.float32)
            }
        return self._norm_cache[key]

    def query_terms(self, query: str) -> list[int]:
        """Known query terms, each once (a term repeated in the query is not counted twice)."""
        seen: dict[int, None] = {}
        for term in tokenize(query, self.variant):
            t = self.vocab.get(term)
            if t is not None:
                seen.setdefault(t, None)
        return list(seen)

    def scores(self, term_ids: Sequence[int], params: BM25Params | None = None) -> np.ndarray:
        """BM25 score of every chunk for these terms (0 for chunks with none of them)."""
        p = params or BM25Params()
        norm = self._norm(p)
        out = np.zeros(self.n_docs, dtype=np.float32)
        for t in term_ids:
            lo, hi = int(self.indptr[t]), int(self.indptr[t + 1])
            d = np.asarray(self.doc_idx[lo:hi])
            f = np.asarray(self.tf[lo:hi], dtype=np.float32)
            out[d] += self.idf[t] * f / (f + norm[d])
        return out

    def mask(self, filters: SearchFilter | None) -> np.ndarray | None:
        """True for chunks that pass the filter (None = no filter)."""
        if filters is None:
            return None
        keep = np.ones(self.n_docs, dtype=bool)
        years = np.asarray(self.years)
        if filters.year_min is not None:
            keep &= years >= filters.year_min
        if filters.year_max is not None:
            keep &= years <= filters.year_max
        if filters.publication_types:
            want = 0
            for p in filters.publication_types:
                if p in self.pubtypes:
                    want |= 1 << self.pubtypes.index(p)
            keep &= (np.asarray(self.pubtype_bits) & want) != 0
        if filters.exclude_errata:
            keep &= ~np.asarray(self.erratum)
        return keep

    def top(
        self,
        query: str,
        k: int = 10,
        params: BM25Params | None = None,
        filters: SearchFilter | None = None,
    ) -> list[tuple[int, float]]:
        """The ``k`` best (point id, score) pairs, best first; only chunks with a score above 0."""
        terms = self.query_terms(query)
        if not terms:
            return []
        s = self.scores(terms, params)
        keep = self.mask(filters)
        if keep is not None:
            s = np.where(keep, s, 0.0)
        hits = np.flatnonzero(s > 0)
        if len(hits) > k:
            hits = hits[np.argpartition(-s[hits], k - 1)[:k]]
        hits = hits[np.argsort(-s[hits], kind="stable")]
        return [(int(self.point_ids[i]), float(s[i])) for i in hits]


def fetch_chunks(
    client: QdrantClient | None, collection: str, hits: Sequence[tuple[int, float]]
) -> list[ScoredChunk]:
    """Turn (point id, score) pairs into chunks with text, in the same order, reading the vector store."""
    if not hits:
        return []
    if client is None:
        return [
            ScoredChunk(f"{pid // MAX_CHUNKS_PER_DOC}-{pid % MAX_CHUNKS_PER_DOC}",
                        pid // MAX_CHUNKS_PER_DOC, score, "", "")
            for pid, score in hits
        ]  # fmt: skip
    points = client.retrieve(collection, ids=[pid for pid, _ in hits], with_payload=True)
    by_id = {int(pt.id): pt.payload or {} for pt in points}
    return [ScoredChunk.from_payload(score, by_id[pid]) for pid, score in hits if pid in by_id]


class SparseRetriever:
    """BM25 behind the common ``Retriever`` interface. Text and metadata come from the vector store."""

    def __init__(
        self,
        index: BM25Index,
        params: BM25Params | None = None,
        client: QdrantClient | None = None,
        collection: str = "medrag_chunks",
    ) -> None:
        self.index = index
        self.params = params or BM25Params()
        self.client = client
        self.collection = collection

    def search_ids(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[tuple[int, float]]:
        return self.index.top(query, k, self.params, filters)

    def search(
        self, query: str, k: int = 10, filters: SearchFilter | None = None
    ) -> list[ScoredChunk]:
        return fetch_chunks(self.client, self.collection, self.search_ids(query, k, filters))


def chunk_docs(chunks_dir: Path, batch_size: int = 10_000) -> Iterable[Doc]:
    """Stream the chunk files as ``Doc`` records (title + text, as the dense index embeds them)."""
    import pyarrow.parquet as pq

    cols = ["point_id", "title", "text", "year", "publication_types", "has_erratum"]
    for f in sorted(chunks_dir.glob("part-*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=batch_size, columns=cols):
            for row in batch.to_pylist():
                yield Doc(
                    point_id=int(row["point_id"]),
                    text=f"{row['title']} {row['text']}",
                    year=row["year"],
                    publication_types=row["publication_types"] or (),
                    has_erratum=bool(row["has_erratum"]),
                )


def build_chunk_index(
    chunks_dir: Path, out_dir: Path, variant: Variant, progress: Callable[[str], None] = print
) -> dict:
    """Build and save the BM25 index for every chunk. Returns the saved metadata."""
    start = time.perf_counter()
    index = BM25Index.build(
        chunk_docs(chunks_dir), variant, progress=lambda n: progress(f"  {n:,} chunks")
    )
    manifest = chunks_dir / "manifest.json"
    extra = {
        "chunks_dir": str(chunks_dir),
        "chunks_manifest_sha": _sha(manifest) if manifest.exists() else None,
        "build_seconds": round(time.perf_counter() - start, 1),
    }
    index.save(out_dir, extra)
    log.info("bm25.built", extra={"fields": {"dir": str(out_dir), **extra}})
    return json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_sparse_retriever(
    settings: Settings, client: QdrantClient | None = None
) -> SparseRetriever:
    from medrag.index.store import connect

    s = settings.retrieval.sparse
    index = BM25Index.load(s.index_dir / s.variant)
    return SparseRetriever(
        index,
        BM25Params(s.k1, s.b),
        client or connect(settings.index.qdrant_url, index=settings.index),
        settings.index.collection,
    )
