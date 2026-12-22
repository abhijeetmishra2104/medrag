"""What must never reach training data: every paper and every question used to evaluate the system.

A paper is held out when it is

- a source paper of a golden question, or graded relevant (grade >= 1) for any golden or filter question,
  dev or test (relevance labels live in ``eval/``);
- in the PubMedQA labelled set (its PMIDs are the keys of ``ori_pqal.json``);
- the same paper as a relevant document of a BEIR medical benchmark (matched by normalised title: BEIR
  documents carry their own ids, not PMIDs);
- a near-duplicate (MinHash Jaccard >= 0.5 of word 5-grams) of any paper above, so a second report of the
  same study cannot slip through.

A held-out paper may not appear anywhere in training data: not as a positive passage and not as a hard
negative (a negative still shows the model the text).

A training query leaks when, after normalising, it equals an evaluation question or shares most of its
word pairs with one (Jaccard of word-bigram sets >= 0.6).
"""

from __future__ import annotations

import itertools
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")

BEIR_SETS = ("nfcorpus", "scifact", "trec-covid")


def normalize(text: str) -> str:
    """Lower-case words and numbers joined by single spaces: punctuation and case never hide a match."""
    return " ".join(_WORD.findall(text.lower()))


def bigrams(text: str) -> frozenset[str]:
    words = normalize(text).split()
    if len(words) < 2:
        return frozenset(words)
    return frozenset(f"{a} {b}" for a, b in itertools.pairwise(words))


# --- evaluation papers ---------------------------------------------------------------------------------


def golden_pmids(golden: Path, qrels: Sequence[Path]) -> set[int]:
    """Source papers of every golden question (rejected ones too) and every paper graded >= 1."""
    out: set[int] = set()
    for line in golden.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.update(int(p) for p in json.loads(line).get("source_pmids") or [])
    for path in qrels:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                if int(d["grade"]) >= 1:
                    out.add(int(d["pmid"]))
    return out


def pubmedqa_pmids(root: Path) -> set[int]:
    path = root / "ori_pqal.json"
    if not path.exists():
        return set()
    return {int(k) for k in json.loads(path.read_text(encoding="utf-8"))}


def beir_relevant_titles(beir_dir: Path) -> dict[str, set[str]]:
    """Normalised titles of every BEIR document graded relevant in any split, per benchmark."""
    out: dict[str, set[str]] = {}
    for name in BEIR_SETS:
        folder = beir_dir / name
        if not (folder / "corpus.jsonl").exists():
            continue
        relevant: set[str] = set()
        for split in sorted((folder / "qrels").glob("*.tsv")):
            with split.open(encoding="utf-8") as f:
                next(f)
                for line in f:
                    _, did, score = line.rstrip("\n").split("\t")
                    if int(score) > 0:
                        relevant.add(did)
        titles: set[str] = set()
        with (folder / "corpus.jsonl").open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if str(d["_id"]) in relevant:
                    t = normalize(d.get("title") or "")
                    if len(t.split()) >= 4:  # very short titles ("Editorial") would match by chance
                        titles.add(t)
        out[name] = titles
    return out


# --- evaluation questions ------------------------------------------------------------------------------


def eval_questions(
    golden: Path, filters: Path | None, beir_dir: Path | None, pubmedqa_dir: Path | None
) -> dict[str, list[str]]:
    """Every question used for evaluation, per source (all BEIR queries, all PubMedQA labelled ones)."""
    out: dict[str, list[str]] = defaultdict(list)
    for name, path in (("golden", golden), ("filters", filters)):
        if path and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out[name].append(json.loads(line)["question"])
    if beir_dir:
        for name in BEIR_SETS:
            path = beir_dir / name / "queries.jsonl"
            if path.exists():
                with path.open(encoding="utf-8") as f:
                    out[f"beir:{name}"] = [json.loads(line)["text"] for line in f if line.strip()]
    if pubmedqa_dir and (pubmedqa_dir / "ori_pqal.json").exists():
        data = json.loads((pubmedqa_dir / "ori_pqal.json").read_text(encoding="utf-8"))
        out["pubmedqa"] = [d["QUESTION"] for d in data.values()]
    return dict(out)


class QueryIndex:
    """Finds evaluation questions that a training query copies or nearly copies."""

    def __init__(self, questions: Iterable[str], threshold: float = 0.6) -> None:
        self.questions = list(questions)
        self.threshold = threshold
        self.exact = {normalize(q): i for i, q in enumerate(self.questions)}
        self.grams = [bigrams(q) for q in self.questions]
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, grams in enumerate(self.grams):
            for g in grams:
                self.postings[g].append(i)

    def match(self, query: str) -> tuple[int, float] | None:
        """(index of the closest evaluation question, Jaccard) when it counts as a leak, else None."""
        n = normalize(query)
        if n in self.exact:
            return self.exact[n], 1.0
        grams = bigrams(query)
        if not grams:
            return None
        shared: Counter[int] = Counter()
        for g in grams:
            shared.update(self.postings.get(g, ()))
        best: tuple[int, float] | None = None
        for i, k in shared.items():
            jac = k / len(grams | self.grams[i])
            if jac >= self.threshold and (best is None or jac > best[1]):
                best = (i, jac)
        return best


# --- near-duplicates of held-out papers ----------------------------------------------------------------


def near_duplicates_of(
    pmids: Sequence[int],
    signatures: np.ndarray,
    held: set[int],
    threshold: float = 0.5,
    bands: int = 32,
) -> dict[int, tuple[int, float]]:
    """Papers whose MinHash signature is close to a held-out paper's: {pmid: (held-out pmid, Jaccard)}.

    32 bands of 4 rows (128 numbers) make pairs at Jaccard 0.5 share a band with probability ~0.88 and pairs
    at 0.3 with ~0.23; every candidate is then checked against the threshold with the full signature.
    """
    from medrag.ingest.dedup import _mix

    n, num_perm = signatures.shape
    rows = num_perm // bands
    is_held = np.fromiter((p in held for p in pmids), dtype=bool, count=n)
    out: dict[int, tuple[int, float]] = {}
    for band in range(bands):
        block = signatures[:, band * rows : (band + 1) * rows].astype(np.uint64)
        key = np.zeros(n, dtype=np.uint64)
        for col in range(rows):
            key = _mix(key ^ block[:, col])
        order = np.argsort(key, kind="stable")
        sk = key[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        ends = np.r_[starts[1:], n]
        for s, e in zip(starts, ends, strict=True):
            if e - s < 2:
                continue
            members = order[s:e]
            held_members = members[is_held[members]]
            if len(held_members) == 0 or len(held_members) == len(members):
                continue
            for m in members[~is_held[members]]:
                for h in held_members[:50]:
                    sim = float(np.mean(signatures[m] == signatures[h]))
                    if sim >= threshold and (
                        int(pmids[m]) not in out or sim > out[int(pmids[m])][1]
                    ):
                        out[int(pmids[m])] = (int(pmids[h]), sim)
    return out


# --- the held-out set ----------------------------------------------------------------------------------


@dataclass
class HeldOut:
    pmids: dict[int, str] = field(default_factory=dict)
    """Held-out PMID -> the first reason found (``golden``, ``pubmedqa``, ``beir:<name>``, ``near-dup``)."""
    questions: dict[str, list[str]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "counts": self.counts,
            "pmids": {str(k): v for k, v in sorted(self.pmids.items())},
            "questions": self.questions,
        }
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> HeldOut:
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls({int(k): v for k, v in d["pmids"].items()}, d["questions"], d["counts"])

    def query_index(self, threshold: float = 0.6) -> QueryIndex:
        return QueryIndex([q for qs in self.questions.values() for q in qs], threshold)


def build_held_out(
    corpus_dir: Path,
    golden: Path,
    qrels: Sequence[Path],
    filters: Path | None,
    beir_dir: Path | None,
    pubmedqa_dir: Path | None,
    near_dup_threshold: float = 0.5,
) -> HeldOut:
    """Collect every evaluation paper and question; add corpus papers that duplicate a held-out one."""
    from medrag.ingest.build import read_corpus
    from medrag.ingest.dedup import MinHasher

    held: dict[int, str] = {}
    counts: dict[str, int] = {}

    def add(pmids: Iterable[int], reason: str) -> None:
        new = [p for p in pmids if p not in held]
        for p in new:
            held[p] = reason
        counts[reason] = counts.get(reason, 0) + len(new)

    add(sorted(golden_pmids(golden, qrels)), "golden")
    if pubmedqa_dir:
        add(sorted(pubmedqa_pmids(pubmedqa_dir)), "pubmedqa")
    titles = beir_relevant_titles(beir_dir) if beir_dir else {}

    hasher = MinHasher()
    pmids: list[int] = []
    sigs: list[np.ndarray] = []
    beir_hits: dict[str, list[int]] = defaultdict(list)
    for batch in read_corpus(corpus_dir, ["pmid", "title", "abstract"]):
        for pmid, title, abstract in zip(
            batch.column("pmid").to_pylist(),
            batch.column("title").to_pylist(),
            batch.column("abstract").to_pylist(),
            strict=True,
        ):
            t = normalize(title)
            for name, ts in titles.items():
                if t in ts:
                    beir_hits[name].append(int(pmid))
            pmids.append(int(pmid))
            sigs.append(hasher.signature(f"{title} {abstract}"))
    for name in BEIR_SETS:
        if name in titles:
            add(beir_hits.get(name, []), f"beir:{name}")
    dups = near_duplicates_of(pmids, np.stack(sigs), set(held), near_dup_threshold)
    add(sorted(dups), "near-dup")
    in_corpus = set(pmids)
    counts["in_corpus"] = sum(1 for p in held if p in in_corpus)
    questions = eval_questions(golden, filters, beir_dir, pubmedqa_dir)
    counts.update({f"questions:{k}": len(v) for k, v in questions.items()})
    return HeldOut(held, questions, counts)


# --- the check used by the build and by the tests ------------------------------------------------------


@dataclass
class LeakReport:
    pmid_leaks: list[tuple[str, int, str]]
    """(where, pmid, why held out) for every held-out paper found in the data."""
    query_leaks: list[tuple[str, str, float]]
    """(training query, evaluation question, Jaccard)."""

    @property
    def ok(self) -> bool:
        return not self.pmid_leaks and not self.query_leaks


def check_leaks(rows: Iterable[dict], held: HeldOut, index: QueryIndex | None = None) -> LeakReport:
    """Rows have ``query``, ``pmid`` and optionally ``negative_pmids``; every one is checked."""
    index = index or held.query_index()
    pmid_leaks: list[tuple[str, int, str]] = []
    query_leaks: list[tuple[str, str, float]] = []
    for row in rows:
        p = int(row["pmid"])
        if p in held.pmids:
            pmid_leaks.append(("positive", p, held.pmids[p]))
        for n in row.get("negative_pmids") or []:
            if int(n) in held.pmids:
                pmid_leaks.append(("negative", int(n), held.pmids[int(n)]))
        m = index.match(row["query"])
        if m is not None:
            query_leaks.append((row["query"], index.questions[m[0]], m[1]))
    return LeakReport(pmid_leaks, query_leaks)
