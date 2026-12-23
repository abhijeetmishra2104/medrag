"""Pick the passages that synthetic queries are written for, spread evenly over the corpus.

A random sample follows the corpus: if 60% of papers are plain journal articles, so is 60% of the sample,
and a type with 0.5% of papers may get almost nothing. We sample by **strata**: groups of papers that share a
topic, a publication-type group and a year band. Each stratum gets seats in proportion to its size (largest
remainder rounding), and every stratum with papers gets at least ``floor`` seats, so rare kinds of papers
(meta-analyses on a small topic, 2023 papers) still appear.

Topics come from the corpus itself: spherical k-means on the bge-base vector of each paper's first chunk
(the vectors already exist), named after the MeSH terms most typical of each cluster.

One passage per paper: the unit of sampling (and later of splitting) is the paper, so one paper never
gives many near-identical training rows. Held-out papers (evaluation, benchmarks, near-duplicates) are never
eligible.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PTYPE_GROUPS: list[tuple[str, tuple[str, ...]]] = [
    ("systematic review / meta-analysis", ("Systematic Review", "Meta-Analysis")),
    ("randomized trial", ("Randomized Controlled Trial",)),
    (
        "other clinical trial",
        (
            "Clinical Trial",
            "Controlled Clinical Trial",
            "Clinical Trial, Phase I",
            "Clinical Trial, Phase II",
            "Clinical Trial, Phase III",
            "Clinical Trial, Phase IV",
            "Pragmatic Clinical Trial",
            "Equivalence Trial",
        ),
    ),
    ("observational study", ("Observational Study",)),
    ("case report", ("Case Reports",)),
    ("review", ("Review",)),
]
OTHER = "other article"

# MeSH "check tags" and very general headings name no topic.
GENERIC_MESH = {
    "Humans", "Female", "Male", "Adult", "Middle Aged", "Aged", "Aged, 80 and over", "Young Adult",
    "Adolescent", "Child", "Child, Preschool", "Infant", "Infant, Newborn", "Animals", "Mice", "Rats",
    "Retrospective Studies", "Prospective Studies", "Cross-Sectional Studies", "Risk Factors",
    "Treatment Outcome", "Cohort Studies", "Surveys and Questionnaires", "Pregnancy", "Time Factors",
}  # fmt: skip


def ptype_group(types: Sequence[str]) -> str:
    """The first group (in evidence order) any of the paper's publication types belongs to."""
    s = set(types)
    for name, members in PTYPE_GROUPS:
        if s.intersection(members):
            return name
    return OTHER


def year_band(year: int | None) -> str:
    if year is None or year <= 2023:
        return "<=2023"
    if year >= 2026:
        return ">=2026"
    return str(year)


def stable_unit(key: str, seed: int) -> float:
    """A number in [0, 1) fixed by ``key`` and ``seed``: re-runs pick the same papers."""
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


# --- topics --------------------------------------------------------------------------------------------


def spherical_kmeans(x: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> np.ndarray:
    """Unit-length centroids (k, d) for unit-length rows of ``x``, by cosine similarity (k-means++ start)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    centers = [x[rng.integers(n)]]
    best = np.full(n, -1.0, dtype=np.float32)
    for _ in range(1, k):
        best = np.maximum(best, x @ centers[-1])
        dist = np.clip(1.0 - best, 0, None) ** 2
        centers.append(x[rng.choice(n, p=dist / dist.sum())])
    c = np.stack(centers).astype(np.float32)
    for _ in range(iters):
        assign = np.argmax(x @ c.T, axis=1)
        for j in range(k):
            members = x[assign == j]
            if len(members):
                v = members.sum(axis=0)
                c[j] = v / np.linalg.norm(v)
    return c


def first_chunk_vectors(vectors_dir: Path) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """(pmids, unit vectors) of every paper's first chunk, shard by shard."""
    manifest = json.loads((vectors_dir / "manifest.json").read_text())
    for o in manifest["outputs"]:
        t = pq.read_table(vectors_dir / o["path"], columns=["point_id", "vector"])
        pid = t.column("point_id").to_numpy()
        keep = pid % 1000 == 0
        vec = t.column("vector").combine_chunks().flatten().to_numpy().reshape(len(pid), -1)[keep]
        vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        yield pid[keep] // 1000, vec.astype(np.float32)


def fit_topics(vectors_dir: Path, k: int, fit_share: float = 0.15, seed: int = 0):
    """Fit k topic centroids on a fixed share of papers, then give every paper its nearest topic."""
    rng = np.random.default_rng(seed)
    fit = [v[rng.random(len(v)) < fit_share] for _, v in first_chunk_vectors(vectors_dir)]
    centers = spherical_kmeans(np.concatenate(fit), k, seed=seed)
    topic: dict[int, int] = {}
    for pmids, v in first_chunk_vectors(vectors_dir):
        for p, t in zip(pmids.tolist(), np.argmax(v @ centers.T, axis=1).tolist(), strict=True):
            topic[p] = t
    return centers, topic


def topic_names(mesh_by_topic: dict[int, Counter], overall: Counter, n_terms: int = 3) -> dict:
    """Name each topic by its most typical MeSH terms: count in topic x log(lift over the corpus)."""
    total = sum(overall.values())
    names = {}
    for t, counts in mesh_by_topic.items():
        size = sum(counts.values()) or 1
        scored = []
        for term, c in counts.items():
            if term in GENERIC_MESH or c < 5:
                continue
            lift = (c / size) / (overall[term] / total)
            if lift > 1:
                scored.append((c * math.log(lift), term))
        names[t] = ", ".join(term for _, term in sorted(scored, reverse=True)[:n_terms])
    return names


# --- allocation ----------------------------------------------------------------------------------------


def allocate(sizes: dict[str, int], total: int, floor: int = 2) -> dict[str, int]:
    """Seats per stratum: at least ``min(floor, size)``, the rest in proportion (largest remainder)."""
    seats = {s: min(floor, n) for s, n in sizes.items()}
    left = total - sum(seats.values())
    if left < 0:
        raise ValueError(f"total {total} is below the floor ({sum(seats.values())} seats)")
    room = {s: n - seats[s] for s, n in sizes.items()}
    pool = sum(room.values())
    if left >= pool:
        return dict(sizes)
    quota = {s: left * r / pool for s, r in room.items()}
    for s, q in quota.items():
        seats[s] += int(q)
    rest = left - sum(int(q) for q in quota.values())
    for s in sorted(quota, key=lambda s: (-(quota[s] - int(quota[s])), s))[:rest]:
        seats[s] += 1
    return seats


# --- the sample ----------------------------------------------------------------------------------------


@dataclass
class SampleResult:
    rows: list[dict]
    report: dict


def sample_passages(
    chunks_dir: Path,
    vectors_dir: Path,
    held_out: set[int],
    n: int,
    k_topics: int = 24,
    min_tokens: int = 64,
    floor: int = 2,
    seed: int = 0,
    exclude: Iterable[int] = (),
) -> SampleResult:
    exclude_set = set(held_out) | set(exclude)
    _, topic = fit_topics(vectors_dir, k_topics, seed=seed)

    manifest = json.loads((chunks_dir / "manifest.json").read_text())
    cols = [
        "chunk_id",
        "pmid",
        "n_tokens",
        "year",
        "publication_types",
        "mesh_terms",
        "chunk_index",
    ]
    stratum_of: dict[int, str] = {}
    best_chunk: dict[int, tuple[float, str]] = {}
    mesh_by_topic: dict[int, Counter] = defaultdict(Counter)
    overall: Counter = Counter()
    corpus_counts: dict[str, Counter] = {"topic": Counter(), "ptype": Counter(), "year": Counter()}
    skipped: Counter = Counter()
    for o in manifest["outputs"]:
        for b in pq.ParquetFile(chunks_dir / o["path"]).iter_batches(10_000, columns=cols):
            d = b.to_pydict()
            for cid, pmid, ntok, year, types, mesh, ci in zip(*(d[c] for c in cols), strict=True):
                t = topic.get(pmid, -1)
                if ci == 0:
                    key = f"{t}|{ptype_group(types)}|{year_band(year)}"
                    stratum_of[pmid] = key
                    corpus_counts["topic"][t] += 1
                    corpus_counts["ptype"][ptype_group(types)] += 1
                    corpus_counts["year"][year_band(year)] += 1
                    mesh_by_topic[t].update(mesh)
                    overall.update(mesh)
                if pmid in exclude_set:
                    if ci == 0:
                        skipped["held_out"] += 1
                    continue
                if ntok < min_tokens:
                    continue
                u = stable_unit(cid, seed)
                if pmid not in best_chunk or u < best_chunk[pmid][0]:
                    best_chunk[pmid] = (u, cid)
    eligible = defaultdict(list)
    for pmid in best_chunk:
        eligible[stratum_of[pmid]].append(pmid)
    skipped["too_short"] = sum(
        1 for p in stratum_of if p not in exclude_set and p not in best_chunk
    )
    seats = allocate({s: len(v) for s, v in eligible.items()}, n, floor)
    chosen: set[str] = set()
    for s, pmids in eligible.items():
        pmids.sort(key=lambda p: stable_unit(str(p), seed))
        chosen.update(best_chunk[p][1] for p in pmids[: seats[s]])

    rows = []
    names = topic_names(mesh_by_topic, overall)
    keep = ["chunk_id", "pmid", "title", "text", "n_tokens", "year", "publication_types"]
    for o in manifest["outputs"]:
        for b in pq.ParquetFile(chunks_dir / o["path"]).iter_batches(10_000, columns=keep):
            ids = b.column("chunk_id").to_pylist()
            idx = [i for i, c in enumerate(ids) if c in chosen]
            if idx:
                for r in b.take(pa.array(idx)).to_pylist():
                    t = topic.get(r["pmid"], -1)
                    r["topic"] = t
                    r["topic_name"] = names.get(t, "")
                    r["ptype_group"] = ptype_group(r["publication_types"])
                    r["year_band"] = year_band(r["year"])
                    r["stratum"] = stratum_of[r["pmid"]]
                    rows.append(r)
    rows.sort(key=lambda r: stable_unit(r["chunk_id"], seed))

    sample_counts = {
        "topic": Counter(r["topic"] for r in rows),
        "ptype": Counter(r["ptype_group"] for r in rows),
        "year": Counter(r["year_band"] for r in rows),
    }
    papers = sum(corpus_counts["ptype"].values())

    def share(c: Counter, total: int) -> dict:
        return {str(k): round(v / total, 4) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}

    report = {
        "requested": n,
        "sampled": len(rows),
        "papers_in_corpus": papers,
        "eligible_papers": len(best_chunk),
        "skipped": dict(skipped),
        "strata": len(eligible),
        "floor": floor,
        "k_topics": k_topics,
        "min_tokens": min_tokens,
        "seed": seed,
        "topic_names": {str(k): v for k, v in sorted(names.items())},
        "corpus_share": {k: share(v, papers) for k, v in corpus_counts.items()},
        "sample_share": {k: share(v, len(rows)) for k, v in sample_counts.items()},
    }
    return SampleResult(rows, report)
