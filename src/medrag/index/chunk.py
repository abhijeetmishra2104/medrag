"""Split corpus documents into chunks for embedding.

Rule: a document whose title + abstract fits the embedding model's window (512 tokens, counting the two
special tokens the model adds) stays whole, as one chunk. Only longer documents are split. They are cut
at sentence boundaries into the smallest number of parts that fit, with parts of about equal size and
one sentence of overlap between neighbours. The title is repeated at the start of every part, so each
part still says what paper it comes from.

Each chunk keeps its document's PMID and the metadata later stages filter on. Its id is stable:
``chunk_id = "<pmid>-<index>"`` and the integer ``point_id = pmid * 1000 + index`` (the vector store
needs integer or UUID ids). The same corpus and settings always give the same chunks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import pyarrow as pa
import pyarrow.parquet as pq

from medrag.logs import get_logger

log = get_logger(__name__)

CHUNKER_VERSION = 1
MANIFEST = "manifest.json"
MAX_CHUNKS_PER_DOC = 1000
TOKENIZER = "BAAI/bge-base-en-v1.5"

# Columns copied from the corpus to every chunk. Later stages filter and display with them.
META_COLUMNS = (
    "journal",
    "year",
    "publication_types",
    "mesh_terms",
    "doi",
    "pmcid",
    "has_erratum",
)

SCHEMA = pa.schema(
    [
        pa.field("chunk_id", pa.string(), nullable=False),
        pa.field("point_id", pa.int64(), nullable=False),
        pa.field("pmid", pa.int64(), nullable=False),
        pa.field("chunk_index", pa.int16(), nullable=False),
        pa.field("n_chunks", pa.int16(), nullable=False),
        pa.field("title", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("n_tokens", pa.int32(), nullable=False),
        pa.field("journal", pa.string()),
        pa.field("year", pa.int16()),
        pa.field("publication_types", pa.list_(pa.string()), nullable=False),
        pa.field("mesh_terms", pa.list_(pa.string()), nullable=False),
        pa.field("doi", pa.string()),
        pa.field("pmcid", pa.string()),
        pa.field("has_erratum", pa.bool_(), nullable=False),
    ],
    metadata={
        "description": "PubMed title + abstract chunks. Embed `title + ' ' + text`. "
        "Source: U.S. National Library of Medicine."
    },
)


class TokenCounter(Protocol):
    def __call__(self, texts: Sequence[str]) -> list[int]:
        """Number of model tokens in each text, without the special tokens the model adds."""
        ...


def hf_token_counter(name: str = TOKENIZER) -> TokenCounter:
    """Count tokens with a Hugging Face ``tokenizers`` tokenizer (fast, no model weights)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(name)
    tok.no_truncation()

    def count(texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        return [len(e.ids) for e in tok.encode_batch(list(texts), add_special_tokens=False)]

    return count


def embed_text(title: str, text: str) -> str:
    """The exact string the embedding model sees for a chunk."""
    return f"{title} {text}" if text else title


# A sentence ends at . ! or ? followed by space and an upper-case letter, digit or opening bracket.
# "p < 0.05" (no space after the dot) and "e.g. the" (lower case next) do not split, and neither do a few
# abbreviations that are often followed by a number or a name ("vs. 1.2", "et al. Smith", "Fig. 2").
_NO_SPLIT_AFTER = ("vs.", "al.", "Fig.", "fig.", "No.", "approx.", "ca.", "e.g.", "i.e.")
_SENTENCE_END = re.compile(
    r"(?<=[.!?])"
    + "".join(rf"(?<!\b{re.escape(a)})" for a in _NO_SPLIT_AFTER)
    + r"\s+(?=[A-Z0-9(\[])"
)


def split_sentences(abstract: str) -> list[str]:
    """Split an abstract into sentences. Structured-abstract lines ("METHODS: ...") split first."""
    out: list[str] = []
    for line in abstract.split("\n"):
        line = line.strip()
        if line:
            out.extend(s for s in _SENTENCE_END.split(line) if s.strip())
    return out


@dataclass(frozen=True)
class ChunkConfig:
    max_tokens: int = 512
    """The embedding model's window, including its two special tokens ([CLS] and [SEP])."""
    overlap_sentences: int = 1
    """Sentences repeated at the start of the next part, when a document is split."""
    shard_rows: int = 25_000
    """Chunks per parquet file. One file is one checkpoint for the embedding job."""

    @property
    def budget(self) -> int:
        return self.max_tokens - 2


def _hard_split(tokens: int, text: str, budget: int) -> list[tuple[str, int]]:
    """Cut one over-long sentence into pieces by words (a rare case: tables pasted as text)."""
    words = text.split()
    parts = math.ceil(tokens / budget) + 1
    size = math.ceil(len(words) / parts)
    pieces = [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
    # Token counts per piece are estimated by share of words; the window check uses the real count later.
    return [(p, math.ceil(tokens * len(p.split()) / len(words))) for p in pieces]


def plan_windows(sent_tokens: list[int], budget: int, overlap: int) -> list[tuple[int, int]]:
    """Group sentences into windows ``[start, end)`` of at most ``budget`` tokens each.

    Aims for the smallest number of windows that fits (``n = ceil(total / budget)``) and fills each one
    to about ``total / n`` tokens, so a long document does not end with a tiny leftover part. Each window
    after the first starts ``overlap`` sentences before the previous one ended. Every sentence must
    already fit in ``budget``.
    """
    total = sum(sent_tokens)
    target = math.ceil(total / max(1, math.ceil(total / budget)))
    windows: list[tuple[int, int]] = []
    start = 0
    while start < len(sent_tokens):
        if sum(sent_tokens[start:]) <= budget:  # the rest fits: make it the last window
            windows.append((start, len(sent_tokens)))
            break
        end, size = start, 0
        while end < len(sent_tokens) and size + sent_tokens[end] <= budget:
            if size >= target:
                break
            size += sent_tokens[end]
            end += 1
        end = max(end, start + 1)  # a sentence longer than the budget still makes progress
        windows.append((start, end))
        if end >= len(sent_tokens):
            break
        start = max(end - overlap, start + 1)
    return windows


@dataclass
class Chunk:
    pmid: int
    chunk_index: int
    n_chunks: int
    title: str
    text: str
    n_tokens: int
    """Tokens of ``embed_text(title, text)``, without special tokens."""
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return f"{self.pmid}-{self.chunk_index}"

    @property
    def point_id(self) -> int:
        return self.pmid * MAX_CHUNKS_PER_DOC + self.chunk_index

    def row(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "point_id": self.point_id,
            "pmid": self.pmid,
            "chunk_index": self.chunk_index,
            "n_chunks": self.n_chunks,
            "title": self.title,
            "text": self.text,
            "n_tokens": self.n_tokens,
            **{k: self.meta.get(k) for k in META_COLUMNS},
        }


def chunk_document(
    pmid: int,
    title: str,
    abstract: str,
    count: TokenCounter,
    cfg: ChunkConfig,
    meta: dict[str, object] | None = None,
    whole_tokens: int | None = None,
) -> list[Chunk]:
    """Chunks for one document. ``whole_tokens`` (title + abstract) may be passed in if already known."""
    meta = meta or {}
    whole = whole_tokens if whole_tokens is not None else count([embed_text(title, abstract)])[0]
    if whole <= cfg.budget:
        return [Chunk(pmid, 0, 1, title, abstract, whole, meta)]

    sentences = split_sentences(abstract)
    sent_tokens = count(sentences)
    # The title is repeated in every part; a title that is itself huge gets at most half the window.
    title_tokens = min(count([title])[0], cfg.budget // 2)
    budget = cfg.budget - title_tokens

    units: list[tuple[str, int]] = []
    for s, t in zip(sentences, sent_tokens, strict=True):
        units.extend(_hard_split(t, s, budget) if t > budget else [(s, t)])
    windows = plan_windows([t for _, t in units], budget, cfg.overlap_sentences)

    texts = [" ".join(u for u, _ in units[a:b]) for a, b in windows]
    tokens = count([embed_text(title, t) for t in texts])
    if len(texts) > MAX_CHUNKS_PER_DOC:
        raise ValueError(f"PMID {pmid}: {len(texts)} chunks, more than {MAX_CHUNKS_PER_DOC}")
    return [
        Chunk(pmid, i, len(texts), title, t, n, meta)
        for i, (t, n) in enumerate(zip(texts, tokens, strict=True))
    ]


def iter_chunks(
    batches: Iterable[pa.RecordBatch], count: TokenCounter, cfg: ChunkConfig
) -> Iterator[Chunk]:
    """Chunks for every document in a stream of corpus batches, in corpus order."""
    for batch in batches:
        rows = batch.to_pylist()
        whole = count([embed_text(r["title"], r["abstract"]) for r in rows])
        for r, w in zip(rows, whole, strict=True):
            meta = {k: r[k] for k in META_COLUMNS}
            yield from chunk_document(r["pmid"], r["title"], r["abstract"], count, cfg, meta, w)


# ---------------------------------------------------------------------------------------------
# Building the chunk files


def fingerprint(corpus_fingerprint: str, cfg: ChunkConfig, tokenizer: str) -> str:
    key = {
        "version": CHUNKER_VERSION,
        "corpus": corpus_fingerprint,
        "max_tokens": cfg.max_tokens,
        "overlap_sentences": cfg.overlap_sentences,
        "shard_rows": cfg.shard_rows,
        "tokenizer": tokenizer,
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(folder: Path) -> dict[str, object] | None:
    path = folder / MANIFEST
    return json.loads(path.read_text()) if path.exists() else None


@dataclass
class ChunkResult:
    out_dir: Path
    up_to_date: bool
    manifest: dict[str, object]
    seconds: float = 0.0


def build_chunks(
    corpus_dir: Path,
    out_dir: Path,
    cfg: ChunkConfig | None = None,
    count: TokenCounter | None = None,
    tokenizer: str = TOKENIZER,
    force: bool = False,
) -> ChunkResult:
    """Chunk the whole corpus into parquet shards plus ``manifest.json``. Streams; idempotent."""
    cfg = cfg or ChunkConfig()
    start = time.perf_counter()
    corpus_manifest = read_manifest(corpus_dir)
    if corpus_manifest is None:
        raise FileNotFoundError(f"no corpus manifest in {corpus_dir}; run `medrag ingest` first")
    fp = fingerprint(str(corpus_manifest["fingerprint"]), cfg, tokenizer)
    existing = read_manifest(out_dir)
    if not force and existing and existing.get("fingerprint") == fp:
        outputs = existing.get("outputs", [])
        assert isinstance(outputs, list)
        if all((out_dir / o["path"]).exists() for o in outputs):
            log.info("chunk.up_to_date", extra={"fields": {"out": str(out_dir)}})
            return ChunkResult(out_dir, True, existing, time.perf_counter() - start)

    from medrag.ingest.build import read_corpus  # here, so `embed` can import this module on Kaggle

    count = count or hf_token_counter(tokenizer)
    work = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    outputs: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    docs = split_docs = chunks = over_budget = 0
    last_pmid = None

    def flush() -> None:
        path = work / f"part-{len(outputs):05d}.parquet"
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        pq.write_table(table, path, compression="zstd", row_group_size=5_000)
        outputs.append({"path": path.name, "rows": len(rows), "sha256": _sha256(path)})
        log.info("chunk.shard", extra={"fields": {"path": path.name, "rows": len(rows)}})
        rows.clear()

    columns = ["pmid", "title", "abstract", *META_COLUMNS]
    for chunk in iter_chunks(read_corpus(corpus_dir, columns), count, cfg):
        if chunk.pmid != last_pmid:
            docs += 1
            split_docs += chunk.n_chunks > 1
            last_pmid = chunk.pmid
        rows.append(chunk.row())
        chunks += 1
        over_budget += chunk.n_tokens > cfg.budget
        if len(rows) >= cfg.shard_rows:
            flush()
    if rows:
        flush()

    manifest: dict[str, object] = {
        "name": "medrag-chunks",
        "fingerprint": fp,
        "chunker_version": CHUNKER_VERSION,
        "corpus_fingerprint": corpus_manifest["fingerprint"],
        "corpus_documents": corpus_manifest["documents"],
        "tokenizer": tokenizer,
        "settings": {
            "max_tokens": cfg.max_tokens,
            "overlap_sentences": cfg.overlap_sentences,
            "shard_rows": cfg.shard_rows,
        },
        "documents": docs,
        "split_documents": split_docs,
        "chunks": chunks,
        "over_budget_chunks": over_budget,
        "embed_text": "title + ' ' + text",
        "outputs": outputs,
        "schema": {f.name: str(f.type) for f in SCHEMA},
    }
    if docs != corpus_manifest["documents"]:
        raise RuntimeError(
            f"chunked {docs} documents, corpus manifest says {corpus_manifest['documents']}"
        )
    (work / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(out_dir, ignore_errors=True)
    work.rename(out_dir)
    seconds = time.perf_counter() - start
    log.info(
        "chunk.done",
        extra={"fields": {"documents": docs, "chunks": chunks, "seconds": round(seconds, 1)}},
    )
    return ChunkResult(out_dir, False, manifest, seconds)


def read_chunks(chunks_dir: Path, columns: Iterable[str] | None = None) -> Iterator[pa.RecordBatch]:
    """Stream the chunks in manifest order, in batches of at most 5,000 rows."""
    manifest = read_manifest(chunks_dir)
    if manifest is None:
        raise FileNotFoundError(f"no chunk manifest in {chunks_dir}; run `medrag chunk` first")
    outputs = manifest["outputs"]
    assert isinstance(outputs, list)
    for shard in outputs:
        pf = pq.ParquetFile(chunks_dir / shard["path"])
        yield from pf.iter_batches(batch_size=5_000, columns=list(columns) if columns else None)
