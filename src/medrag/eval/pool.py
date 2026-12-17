"""Relevance labels by pooling: judge the papers that several searches put in their top results.

The paper a question was written from is not the only paper that can answer it. If only that paper
counted, a system that found a different paper with the same answer would be marked wrong. So, as TREC
does, we take the top results of several different searches (the "pool"), have the judge grade each
pooled paper, and treat everything outside the pool as not relevant. Later searches (keyword, hybrid,
reranked) can add their own top results to the pool with ``label_missing``, so a new method is not
punished for finding good papers no earlier method found.

Searches used to build the first pool:
- dense search with the question (the system being tested),
- dense search with the gold answer as the query (finds papers that state the answer in other words),
- the source papers themselves.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from medrag.eval.draft import Doc, fetch_docs
from medrag.eval.golden import GoldenItem, Label, Qrels
from medrag.eval.judge import Judge
from medrag.eval.metrics import dedupe
from medrag.logs import get_logger

log = get_logger(__name__)

Search = Callable[[str, int], list[int]]
"""A search that returns ranked PMIDs (already de-duplicated) for a query."""


def chunk_search(retriever, chunk_k: int = 50) -> Search:
    """Wrap a chunk ``Retriever`` into a paper-level search: fetch ``chunk_k`` chunks, keep first ranks."""

    def search(query: str, depth: int) -> list[int]:
        chunks = retriever.search(query, chunk_k)
        return [int(p) for p in dedupe(c.pmid for c in chunks)][:depth]

    return search


@dataclass
class PoolStats:
    questions: int = 0
    candidates: int = 0
    already_labelled: int = 0
    judged: int = 0
    judge_calls: int = 0
    missing: int = 0
    """Candidates the judge returned no grade for."""


def build_pool(
    items: Sequence[GoldenItem],
    searches: dict[str, tuple[Search, Callable[[GoldenItem], str | None]]],
    depth: int = 10,
) -> dict[str, list[int]]:
    """For each question: source papers + the top ``depth`` of each search, in a stable order.

    ``searches`` maps a name to (search function, function picking the query text from an item; None
    means skip this search for that item).
    """
    pool: dict[str, list[int]] = {}
    for item in items:
        found: list[int] = list(item.source_pmids)
        for search, query_of in searches.values():
            query = query_of(item)
            if query:
                found.extend(search(query, depth))
        pool[item.id] = [int(p) for p in dedupe(found)]
    return pool


def label_missing(
    items: Iterable[GoldenItem],
    pool: dict[str, list[int]],
    qrels: Qrels,
    judge: Judge,
    corpus_dir: Path,
    *,
    batch_size: int = 8,
    on_labels: Callable[[list[Label]], None] | None = None,
    docs: dict[int, Doc] | None = None,
) -> tuple[list[Label], PoolStats]:
    """Judge every pooled paper that has no label yet. ``on_labels`` is called after each judge call,
    so labels are saved as they arrive and an interrupted run loses nothing."""
    items = list(items)
    stats = PoolStats(questions=len(items))
    todo: dict[str, list[int]] = {}
    for item in items:
        have = qrels.get(item.id, {})
        cands = pool.get(item.id, [])
        stats.candidates += len(cands)
        new = [p for p in cands if p not in have]
        stats.already_labelled += len(cands) - len(new)
        if new:
            todo[item.id] = new
    if docs is None:
        docs = fetch_docs(corpus_dir, {p for ps in todo.values() for p in ps})
    by_id = {i.id: i for i in items}
    tag = f"judge:{judge.name}/judge_relevance_v1"
    out: list[Label] = []
    for qid, pmids in todo.items():
        item = by_id[qid]
        for start in range(0, len(pmids), batch_size):
            part = [p for p in pmids[start : start + batch_size] if p in docs]
            if not part:
                continue
            grades = judge.grade_relevance(
                item.question, [(p, docs[p].title, docs[p].abstract) for p in part]
            )
            stats.judge_calls += 1
            stats.missing += len(part) - len(grades)
            labels = [Label(qid, p, g, tag) for p, g in grades.items()]
            stats.judged += len(labels)
            out.extend(labels)
            if on_labels and labels:
                on_labels(labels)
    return out, stats
