"""Build the corpus: download -> parse -> clean -> deduplicate -> sharded parquet + manifest.

Two passes, both streaming:

* **Pass 1** reads each XML file (newest first), cleans each citation, drops repeated PMIDs, and appends
  the survivors to one temporary parquet file. For each survivor it keeps only a 512-byte MinHash
  signature in memory. After each file it looks for near-duplicates among everything read so far and
  stops early once ``limit`` documents survive.
* **Pass 2** re-reads the temporary file in batches and writes the final documents into shards of
  ``shard_rows`` rows, plus ``manifest.json``.

The output directory only ever holds a complete build: we write into a temporary directory and swap it in
at the end. A re-run with the same inputs and settings sees a matching manifest and does nothing.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from medrag.config import IngestSettings
from medrag.ingest.clean import CLEAN_RULES, CleanConfig, Document, to_document
from medrag.ingest.dedup import MinHasher, NearDuplicate, find_near_duplicates
from medrag.ingest.download import DownloadResult
from medrag.ingest.parse import Citation, Deletion, iter_pubmed
from medrag.logs import get_logger

log = get_logger(__name__)

# Bump when parsing or cleaning code changes the output, so existing corpora are rebuilt.
PIPELINE_VERSION = 1
MANIFEST = "manifest.json"
_BATCH_ROWS = 2_000

_SECTION = pa.struct(
    [("label", pa.string()), ("category", pa.string()), ("text", pa.string(), False)]
)
SCHEMA = pa.schema(
    [
        pa.field("pmid", pa.int64(), nullable=False),
        pa.field("version", pa.int16(), nullable=False),
        pa.field("title", pa.string(), nullable=False),
        pa.field("abstract", pa.string(), nullable=False),
        pa.field("sections", pa.list_(_SECTION), nullable=False),
        pa.field("journal", pa.string()),
        pa.field("journal_iso", pa.string()),
        pa.field("year", pa.int16()),
        pa.field("languages", pa.list_(pa.string()), nullable=False),
        pa.field("publication_types", pa.list_(pa.string()), nullable=False),
        pa.field("mesh_terms", pa.list_(pa.string()), nullable=False),
        pa.field("mesh_major", pa.list_(pa.string()), nullable=False),
        pa.field("keywords", pa.list_(pa.string()), nullable=False),
        pa.field("doi", pa.string()),
        pa.field("pmcid", pa.string()),
        pa.field("status", pa.string()),
        pa.field("date_revised", pa.date32()),
        pa.field("has_erratum", pa.bool_(), nullable=False),
        pa.field("has_expression_of_concern", pa.bool_(), nullable=False),
        pa.field("n_words", pa.int32(), nullable=False),
        pa.field("source_file", pa.string(), nullable=False),
    ],
    metadata={
        "description": "Cleaned PubMed citations (title + English abstract + metadata). "
        "Source: U.S. National Library of Medicine."
    },
)


# Every reason a citation can be dropped, in the order the checks run.
DROP_RULES = (
    "deleted",
    "older_version",
    *CLEAN_RULES,
    "superseded_by_update",
    "near_duplicate",
)
_ROW_GROUP_ROWS = 10_000


class Fetcher(Protocol):
    def fetch(self, name: str) -> DownloadResult: ...


@dataclass
class BuildResult:
    out_dir: Path
    up_to_date: bool
    manifest: dict[str, object]
    seconds: float = 0.0


@dataclass
class _FileStats:
    name: str
    md5: str
    bytes: int
    citations: int = 0
    candidates: int = 0


_BLOCK_ROWS = 16_384


@dataclass
class _Candidates:
    """What pass 1 keeps in memory per surviving document: its PMID and a 512-byte signature.

    Signatures live in fixed blocks of 16,384 rows. A single array that doubles when full would, at the
    moment it grows, hold the old copy and a new one twice as large (about 400 MB at 260,000 rows).
    """

    pmids: list[int] = field(default_factory=list)
    update_in: dict[int, list[int]] = field(default_factory=dict)
    blocks: list[np.ndarray] = field(default_factory=list)
    count: int = 0

    def add(self, pmid: int, signature: np.ndarray, update_in: list[int]) -> None:
        row = self.count % _BLOCK_ROWS
        if row == 0:
            self.blocks.append(np.empty((_BLOCK_ROWS, signature.shape[0]), dtype=np.uint32))
        self.blocks[-1][row] = signature
        self.pmids.append(pmid)
        if update_in:
            self.update_in[self.count] = update_in
        self.count += 1

    def signatures(self) -> np.ndarray:
        """All signatures as one (count, num_perm) array. A temporary copy: drop it after use."""
        if not self.blocks:
            return np.empty((0, MinHasher().num_perm), dtype=np.uint32)
        return np.concatenate(self.blocks)[: self.count]


def _clean_config(s: IngestSettings) -> CleanConfig:
    return CleanConfig(
        min_words=s.min_words,
        min_english_ratio=s.min_english_ratio,
        drop_truncated=s.drop_truncated,
    )


def fingerprint(s: IngestSettings, limit: int | None) -> str:
    """A hash of everything that decides the output. Same fingerprint -> same corpus."""
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "settings": s.model_dump(mode="json", exclude={"requests_per_minute", "base_url"}),
        "limit": limit,
        "minhash": asdict(MinHasher()),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def is_up_to_date(out_dir: Path, expected_fingerprint: str) -> dict[str, object] | None:
    """The existing manifest if the corpus in ``out_dir`` matches the fingerprint and is intact."""
    path = out_dir / MANIFEST
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    if manifest.get("fingerprint") != expected_fingerprint:
        return None
    for shard in manifest.get("outputs", []):  # type: ignore[union-attr]
        file = out_dir / shard["path"]
        if not file.exists() or _sha256(file) != shard["sha256"]:
            return None
    return manifest


def _row(doc: Document) -> dict[str, object]:
    return {
        "pmid": doc.pmid,
        "version": doc.version,
        "title": doc.title,
        "abstract": doc.abstract,
        "sections": [
            {"label": s.label, "category": s.category, "text": s.text} for s in doc.sections
        ],
        "journal": doc.journal,
        "journal_iso": doc.journal_iso,
        "year": doc.year,
        "languages": doc.languages,
        "publication_types": doc.publication_types,
        "mesh_terms": doc.mesh_terms,
        "mesh_major": doc.mesh_major,
        "keywords": doc.keywords,
        "doi": doc.doi,
        "pmcid": doc.pmcid,
        "status": doc.status,
        "date_revised": _parse_date(doc.date_revised),
        "has_erratum": doc.has_erratum,
        "has_expression_of_concern": doc.has_expression_of_concern,
        "n_words": doc.n_words,
        "source_file": doc.source_file,
    }


def _parse_date(text: str | None) -> date | None:
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


class _BatchWriter:
    """Collect rows and write them to a parquet file in batches."""

    def __init__(self, path: Path) -> None:
        self.writer = pq.ParquetWriter(path, SCHEMA, compression="zstd")
        self.rows: list[dict[str, object]] = []

    def add(self, row: dict[str, object]) -> None:
        self.rows.append(row)
        if len(self.rows) >= _BATCH_ROWS:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=SCHEMA))
            self.rows = []

    def close(self) -> None:
        self.flush()
        self.writer.close()


class _ShardWriter:
    """Write tables into ``part-00000.parquet``, ``part-00001.parquet``, ... of ``shard_rows`` rows each.

    Rows are buffered so each parquet row group holds ``_ROW_GROUP_ROWS`` rows: bigger groups compress
    better, and readers can still fetch one group at a time.
    """

    def __init__(self, folder: Path, shard_rows: int) -> None:
        self.folder = folder
        self.shard_rows = shard_rows
        self.outputs: list[dict[str, object]] = []
        self.writer: pq.ParquetWriter | None = None
        self.rows_in_shard = 0
        self.buffer: list[pa.Table] = []
        self.buffered = 0
        self.total = 0
        self.years: Counter[str] = Counter()

    def _path(self) -> Path:
        return self.folder / f"part-{len(self.outputs):05d}.parquet"

    def add(self, table: pa.Table) -> None:
        while table.num_rows:
            room = self.shard_rows - self.rows_in_shard - self.buffered
            piece, table = table.slice(0, room), table.slice(room)
            self.buffer.append(piece)
            self.buffered += piece.num_rows
            if self.buffered >= _ROW_GROUP_ROWS:
                self._flush()
            if self.rows_in_shard + self.buffered >= self.shard_rows:
                self._close_shard()

    def _flush(self) -> None:
        if not self.buffered:
            return
        if self.writer is None:
            self.writer = pq.ParquetWriter(self._path(), SCHEMA, compression="zstd")
        table = pa.concat_tables(self.buffer)
        self.writer.write_table(table, row_group_size=_ROW_GROUP_ROWS)
        for year in table.column("year").to_pylist():
            self.years[str(year) if year is not None else "unknown"] += 1
        self.rows_in_shard += table.num_rows
        self.total += table.num_rows
        self.buffer, self.buffered = [], 0

    def _close_shard(self) -> None:
        self._flush()
        if self.writer is None:
            return
        self.writer.close()
        self.writer = None
        path = self._path()
        self.outputs.append(
            {
                "path": path.name,
                "rows": self.rows_in_shard,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
        self.rows_in_shard = 0

    def close(self) -> list[dict[str, object]]:
        self._close_shard()
        return self.outputs


def _drops(cands: _Candidates, hasher: MinHasher, threshold: float) -> tuple[set[int], list[dict]]:
    """Rows to drop after pass 1: superseded versions and near-duplicates."""
    position = {pmid: i for i, pmid in enumerate(cands.pmids)}
    superseded = {
        i for i, targets in cands.update_in.items() if any(t in position for t in targets)
    }
    near: list[NearDuplicate] = find_near_duplicates(cands.signatures(), hasher, threshold)
    near = [d for d in near if d.dropped not in superseded]
    audit = [
        {
            "dropped_pmid": cands.pmids[d.dropped],
            "kept_pmid": cands.pmids[d.kept],
            "similarity": round(d.similarity, 4),
        }
        for d in near
    ]
    return superseded | {d.dropped for d in near}, audit


def build_corpus(
    settings: IngestSettings,
    out_dir: Path,
    fetcher: Fetcher,
    limit: int | None = None,
    force: bool = False,
) -> BuildResult:
    """Build (or confirm) the corpus in ``out_dir``. See the module docstring for the steps."""
    start = time.perf_counter()
    fp = fingerprint(settings, limit)
    previous_pool = pa.default_memory_pool()
    # pyarrow's default allocator (mimalloc) keeps freed memory for reuse. Over 265 batches that
    # doubled the peak memory of a full build (940 MB against 477 MB measured with the system one).
    pa.set_memory_pool(pa.system_memory_pool())
    try:
        return _build(settings, out_dir, fetcher, limit, force, fp, start)
    finally:
        pa.set_memory_pool(previous_pool)


def _build(
    settings: IngestSettings,
    out_dir: Path,
    fetcher: Fetcher,
    limit: int | None,
    force: bool,
    fp: str,
    start: float,
) -> BuildResult:
    if not force and (existing := is_up_to_date(out_dir, fp)) is not None:
        log.info("ingest.up_to_date", extra={"fields": {"out": str(out_dir)}})
        return BuildResult(out_dir, True, existing, time.perf_counter() - start)

    work = out_dir.with_name(f".{out_dir.name}.building")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    staging_path = work / "_staging.parquet"

    clean_cfg = _clean_config(settings)
    hasher = MinHasher()
    counts: Counter[str] = Counter({f"dropped:{rule}": 0 for rule in DROP_RULES})
    files: list[_FileStats] = []
    seen: set[int] = set()
    deleted: set[int] = set()
    cands = _Candidates()
    drop: set[int] = set()
    audit: list[dict] = []

    # ---- pass 1: parse, clean, drop repeated PMIDs, stage, sign -------------------------------
    staging = _BatchWriter(staging_path)
    for name in settings.files:
        got = fetcher.fetch(name)
        stats = _FileStats(name, got.md5, got.size)
        files.append(stats)
        for record in iter_pubmed(got.path):
            if isinstance(record, Deletion):
                deleted.update(record.pmids)
                continue
            assert isinstance(record, Citation)
            stats.citations += 1
            counts["citations_read"] += 1
            if record.pmid in deleted:
                counts["dropped:deleted"] += 1
                continue
            if record.pmid in seen:
                counts["dropped:older_version"] += 1
                continue
            seen.add(record.pmid)
            result = to_document(record, clean_cfg, source_file=name)
            if isinstance(result, str):
                counts[f"dropped:{result}"] += 1
                continue
            update_in = [
                p for kind, p in record.comments_corrections if kind == "UpdateIn" and p is not None
            ]
            cands.add(result.pmid, hasher.signature(result.abstract), update_in)
            staging.add(_row(result))
            stats.candidates += 1
        log.info(
            "ingest.file",
            extra={
                "fields": {
                    "file": name,
                    "citations": stats.citations,
                    "candidates": stats.candidates,
                }
            },
        )
        if limit is not None:
            drop, audit = _drops(cands, hasher, settings.near_duplicate_threshold)
            if cands.count - len(drop) >= limit:
                break
    staging.close()
    if limit is None:
        drop, audit = _drops(cands, hasher, settings.near_duplicate_threshold)

    superseded_n = len(drop) - len(audit)
    counts["dropped:superseded_by_update"] = superseded_n
    counts["dropped:near_duplicate"] = len(audit)
    keep = np.ones(cands.count, dtype=bool)
    keep[np.fromiter(drop, dtype=np.int64, count=len(drop))] = False
    if limit is not None:
        over = np.flatnonzero(keep)[limit:]
        keep[over] = False
        counts["dropped:over_limit"] = len(over)
    del cands  # free the signatures before pass 2

    # ---- pass 2: write the kept rows into shards -----------------------------------------------
    shards = _ShardWriter(work, settings.shard_rows)
    row_index = 0
    for batch in pq.ParquetFile(staging_path).iter_batches(batch_size=_BATCH_ROWS):
        mask = pa.array(keep[row_index : row_index + batch.num_rows])
        row_index += batch.num_rows
        shards.add(pa.Table.from_batches([batch], schema=SCHEMA).filter(mask))
    outputs = shards.close()
    total = shards.total
    years = shards.years
    staging_path.unlink()

    counts["documents"] = total
    manifest: dict[str, object] = {
        "name": "medrag-pubmed-corpus",
        "fingerprint": fp,
        "pipeline_version": PIPELINE_VERSION,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "publisher": "U.S. National Library of Medicine (NLM), PubMed baseline",
            "base_url": settings.base_url,
            "files": [asdict(f) for f in files],
        },
        "limit": limit,
        "settings": settings.model_dump(mode="json"),
        "counts": _ordered_counts(counts),
        "documents": total,
        "years": dict(sorted(years.items())),
        "outputs": outputs,
        "schema": {f.name: str(f.type) for f in SCHEMA},
        "near_duplicates": audit,
    }
    (work / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    _swap_in(work, out_dir)
    seconds = time.perf_counter() - start
    log.info("ingest.done", extra={"fields": {"documents": total, "seconds": round(seconds, 1)}})
    return BuildResult(out_dir, False, manifest, seconds)


def _ordered_counts(counts: Counter[str]) -> dict[str, int]:
    """Counts in pipeline order: what was read, each drop rule in turn, what was kept."""
    order = ["citations_read", *(f"dropped:{r}" for r in DROP_RULES), "dropped:over_limit"]
    ordered = {k: counts[k] for k in order if k in counts}
    ordered.update({k: v for k, v in sorted(counts.items()) if k not in ordered})
    ordered["documents"] = ordered.pop("documents")
    return ordered


def _swap_in(work: Path, out_dir: Path) -> None:
    """Replace ``out_dir`` with ``work`` so readers never see a half-written corpus."""
    old = out_dir.with_name(f".{out_dir.name}.old")
    if old.exists():
        shutil.rmtree(old)
    if out_dir.exists():
        out_dir.rename(old)
    work.rename(out_dir)
    if old.exists():
        shutil.rmtree(old)


def read_corpus(corpus_dir: Path, columns: Iterable[str] | None = None) -> Iterable[pa.RecordBatch]:
    """Stream the corpus in batches, shard by shard, in manifest order."""
    manifest = json.loads((corpus_dir / MANIFEST).read_text())
    for shard in manifest["outputs"]:
        pf = pq.ParquetFile(corpus_dir / shard["path"])
        yield from pf.iter_batches(batch_size=10_000, columns=list(columns) if columns else None)
