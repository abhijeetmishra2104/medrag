"""Training rows, passage text and evaluation sets for embedder (and reranker) fine-tuning.

Training rows come from the id-only files written by ``medrag trainset export`` (``train_ids.parquet``,
``validation_ids.parquet``). Passage text is joined from the chunk parquet files by point id, as the index
embeds it: ``title + " " + text``.

Two evaluation sets:

- **validation** (synthetic): each validation query, its own passage as the one relevant item, and a corpus of
  all validation positives plus some of their hard negatives. Used during training for early stopping.
- **golden pool** (human-checked questions, dev split): for each answerable dev question, the union of the
  baseline dense and BM25 top 100 chunks. A model ranks the pool; metrics are at the paper level with the
  project's graded relevance labels, as in the evaluation harness. Ranking inside a fixed pool is a cheap
  stand-in for full-corpus search, used to choose between trained models; the final numbers come from the
  harness on the full corpus.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq


def chunk_files(chunks_dir: str | Path) -> list[str]:
    """The chunk parquet files under ``chunks_dir`` (the local folder or a Kaggle dataset mount)."""
    files = sorted(glob.glob(os.path.join(str(chunks_dir), "**", "part-*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no chunk files under {chunks_dir}")
    return files


def chunk_texts(chunks_dir: str | Path, point_ids: Iterable[int]) -> dict[int, str]:
    """``title + " " + text`` for each wanted point id, read in row groups (low memory)."""
    want = {int(p) for p in point_ids}
    out: dict[int, str] = {}
    for f in chunk_files(chunks_dir):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(10_000, columns=["point_id", "title", "text"]):
            for pid, title, text in zip(
                batch.column(0).to_pylist(),
                batch.column(1).to_pylist(),
                batch.column(2).to_pylist(),
                strict=True,
            ):
                if int(pid) in want:
                    out[int(pid)] = f"{title} {text}".strip() if text else title
        if len(out) == len(want):
            break
    missing = want - out.keys()
    if missing:
        raise KeyError(
            f"{len(missing)} point ids not in the chunk files, e.g. {sorted(missing)[:3]}"
        )
    return out


def stable_unit(key: str, seed: int = 0) -> float:
    """A number in [0, 1) fixed by ``key`` and ``seed`` (the same on every machine)."""
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def load_rows(
    path: str | Path, limit: int | None = None, seed: int = 0, extra: Iterable[str] = ()
) -> list[dict]:
    """Rows of an id-only split file; ``limit`` keeps a fixed random subset (whole passages kept together).

    Subsets are nested: the 5,000-row subset is inside the 20,000-row subset, so a learning curve compares
    more data with the same data plus more, not with different data.
    """
    cols = ["qid", "style", "query", "chunk_id", "pmid", "positive_point_id", "negative_point_ids"]
    cols += list(extra)
    rows = pq.read_table(path, columns=cols).to_pylist()
    if limit is not None and limit < len(rows):
        rows.sort(key=lambda r: (stable_unit(r["chunk_id"], seed), r["qid"]))
        rows = rows[:limit]
        rows.sort(key=lambda r: r["qid"])
    return rows


def training_columns(
    rows: list[dict], texts: dict[int, str], hard_negatives: int, query_prefix: str
) -> dict[str, list[str]]:
    """Columns for sentence-transformers: anchor, positive, then ``negative_1``.. ``negative_k``.

    Rows with fewer than ``k`` negatives are left out (with k = 1 every row has one).
    """
    cols: dict[str, list[str]] = {"anchor": [], "positive": []}
    for i in range(hard_negatives):
        cols[f"negative_{i + 1}"] = []
    for r in rows:
        negs = r["negative_point_ids"][:hard_negatives]
        if len(negs) < hard_negatives:
            continue
        cols["anchor"].append(query_prefix + r["query"])
        cols["positive"].append(texts[r["positive_point_id"]])
        for i, n in enumerate(negs):
            cols[f"negative_{i + 1}"].append(texts[n])
    return cols


@dataclass
class EvalSet:
    """Queries, a corpus of chunks, and relevance at the paper level (pmid -> grade per query)."""

    name: str
    queries: dict[str, str]  # qid -> query text (no prefix)
    corpus: dict[int, str] = field(default_factory=dict)  # point id -> text
    pmid_of: dict[int, int] = field(default_factory=dict)  # point id -> pmid
    grades: dict[str, dict[int, int]] = field(default_factory=dict)  # qid -> {pmid: grade}
    pool: dict[str, list[int]] | None = (
        None  # qid -> the point ids it may rank (None = whole corpus)
    )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "name": self.name,
                    "queries": self.queries,
                    "pmid_of": {str(k): v for k, v in self.pmid_of.items()},
                    "grades": {
                        q: {str(p): g for p, g in gr.items()} for q, gr in self.grades.items()
                    },
                    "pool": self.pool,
                }
            )
        )

    @classmethod
    def load(cls, path: str | Path, chunks_dir: str | Path, limit: int | None = None) -> EvalSet:
        """Read a saved set and join chunk text; ``limit`` keeps the first N queries (smoke tests)."""
        d = json.loads(Path(path).read_text())
        queries = dict(list(d["queries"].items())[:limit]) if limit else d["queries"]
        pool = {q: d["pool"][q] for q in queries} if d["pool"] is not None else None
        pmid_of = {int(k): v for k, v in d["pmid_of"].items()}
        if pool is not None:
            keep = {p for ids in pool.values() for p in ids}
            pmid_of = {p: m for p, m in pmid_of.items() if p in keep}
        return cls(
            name=d["name"],
            queries=queries,
            corpus=chunk_texts(chunks_dir, pmid_of),
            pmid_of=pmid_of,
            grades={q: {int(p): g for p, g in d["grades"][q].items()} for q in queries},
            pool=pool,
        )


def validation_set(rows: list[dict], negatives_per_query: int = 3) -> EvalSet:
    """The synthetic validation set (texts are joined later with :func:`fill_texts`)."""
    queries, grades, pmid_of = {}, {}, {}
    for r in rows:
        queries[r["qid"]] = r["query"]
        pmid_of[r["positive_point_id"]] = r["pmid"]
        grades[r["qid"]] = {r["pmid"]: 2}
        for n in r["negative_point_ids"][:negatives_per_query]:
            pmid_of.setdefault(n, n // 1000)  # point id = pmid * 1000 + chunk index
    return EvalSet("validation", queries, pmid_of=pmid_of, grades=grades)


def fill_texts(es: EvalSet, chunks_dir: str | Path) -> EvalSet:
    es.corpus = chunk_texts(chunks_dir, es.pmid_of)
    return es
