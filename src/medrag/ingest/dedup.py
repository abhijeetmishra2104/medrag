"""Near-duplicate detection with MinHash and locality-sensitive hashing (LSH), in plain numpy.

The question: do two abstracts share most of their wording? We measure that with the Jaccard similarity
of their word 5-grams ("shingles"): shared shingles divided by all distinct shingles of the two texts.
Comparing every pair of 250,000 abstracts would be 31 billion comparisons, so we use two tricks:

1. **MinHash.** Hash every shingle with 128 different hash functions and keep, per function, the smallest
   value. The share of positions where two such 128-number "signatures" agree estimates their Jaccard
   similarity. A whole abstract shrinks to 128 numbers (512 bytes).
2. **LSH banding.** Cut each signature into 16 bands of 8 numbers. Two abstracts become *candidates* only
   if one whole band is identical. Similar pairs almost always share a band, unrelated pairs almost never,
   so only a few candidate pairs need checking. We then check each candidate with the full signature.

Every step is deterministic (fixed seeds, no Python ``hash()``), so re-runs give the same answer.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass

import numpy as np

_TOKEN = re.compile(r"\w+")


def _mix(z: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser: scrambles 64-bit integers so nearby inputs give unrelated outputs."""
    z = z ^ (z >> np.uint64(30))
    z = z * np.uint64(0xBF58476D1CE4E5B9)
    z = z ^ (z >> np.uint64(27))
    z = z * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@dataclass(frozen=True)
class MinHasher:
    num_perm: int = 128
    bands: int = 16
    shingle_words: int = 5
    seed: int = 1

    def __post_init__(self) -> None:
        if self.num_perm % self.bands:
            raise ValueError("num_perm must be a multiple of bands")

    @property
    def rows(self) -> int:
        return self.num_perm // self.bands

    def _seeds(self) -> np.ndarray:
        return _mix(np.arange(1, self.num_perm + 1, dtype=np.uint64) + np.uint64(self.seed))[
            :, None
        ]

    def shingles(self, text: str) -> np.ndarray:
        """64-bit hashes of every run of ``shingle_words`` consecutive lower-case words."""
        words = _TOKEN.findall(text.lower())
        if not words:
            return np.zeros(1, dtype=np.uint64)
        tokens = np.array([zlib.crc32(w.encode()) for w in words], dtype=np.uint64)
        k = min(self.shingle_words, len(tokens))
        n = len(tokens) - k + 1
        acc = np.zeros(n, dtype=np.uint64)
        for j in range(k):  # a polynomial hash of the k words; uint64 overflow wraps, as intended
            acc = acc * np.uint64(1_000_003) + tokens[j : j + n]
        return np.unique(acc)

    def signature(self, text: str) -> np.ndarray:
        """The 128 smallest hash values: shape (num_perm,), dtype uint32."""
        hashed = _mix(self.shingles(text)[None, :] ^ self._seeds())
        return (hashed.min(axis=1) >> np.uint64(32)).astype(np.uint32)


def estimated_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(a == b))


@dataclass(frozen=True)
class NearDuplicate:
    dropped: int
    """Row index of the later document, which is removed."""
    kept: int
    """Row index of the earlier document it matches."""
    similarity: float


def find_near_duplicates(
    signatures: np.ndarray, hasher: MinHasher, threshold: float = 0.8, max_bucket: int = 50
) -> list[NearDuplicate]:
    """Pairs of rows whose estimated Jaccard similarity is at least ``threshold``.

    ``signatures`` has one row per document, in corpus order. For each matching pair the later row is
    reported as ``dropped``, so the first document seen (the newest version, given our file order) is
    kept. A row is reported at most once.
    """
    n = len(signatures)
    if n < 2:
        return []
    candidates: set[tuple[int, int]] = set()
    for band in range(hasher.bands):
        block = signatures[:, band * hasher.rows : (band + 1) * hasher.rows].astype(np.uint64)
        key = np.zeros(n, dtype=np.uint64)
        for col in range(block.shape[1]):
            key = _mix(key ^ block[:, col])
        order = np.argsort(key, kind="stable")
        sorted_keys = key[order]
        # Start of each run of equal keys.
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        ends = np.r_[starts[1:], n]
        for s, e in zip(starts, ends, strict=True):
            if e - s < 2:
                continue
            members = np.sort(order[s:e])
            if (
                e - s > max_bucket
            ):  # a huge bucket means a degenerate text; compare to the first only
                candidates.update((int(members[0]), int(m)) for m in members[1:])
                continue
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    candidates.add((int(members[i]), int(members[j])))

    best: dict[int, NearDuplicate] = {}
    for i, j in sorted(candidates):
        sim = estimated_jaccard(signatures[i], signatures[j])
        if sim >= threshold and j not in best:
            best[j] = NearDuplicate(dropped=j, kept=i, similarity=sim)
    return sorted(best.values(), key=lambda d: d.dropped)
