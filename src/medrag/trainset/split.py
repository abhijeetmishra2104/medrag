"""Train / validation split by paper and by near-duplicate cluster.

Splitting rows at random would put two queries of the same passage on both sides: validation would then
measure memory, not generalisation. So the unit is the **cluster**: one sampled paper, merged with any other
sampled paper that is a near-duplicate of it (MinHash Jaccard >= 0.5 of word 5-grams, union-find). A whole
cluster goes to one side, chosen by a stable hash of its smallest PMID.

One more leak is closed after the split: a validation positive may not appear as a *negative* in training
(the model would have seen that text labelled "not relevant"). Such negatives are removed from training rows.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from medrag.trainset.leakage import near_duplicates_of
from medrag.trainset.sample import stable_unit


def clusters(pmids: Sequence[int], texts: Sequence[str], threshold: float = 0.5) -> dict[int, int]:
    """PMID -> cluster id (the smallest PMID in its near-duplicate group)."""
    from medrag.ingest.dedup import MinHasher

    hasher = MinHasher()
    sigs = np.stack([hasher.signature(t) for t in texts])
    parent = {p: p for p in pmids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # near_duplicates_of compares "held" papers with the rest; holding all papers in turn would be slow,
    # so compare everything with everything by holding a random half, then the other half.
    rng = np.random.default_rng(0)
    half = {p for p in pmids if rng.random() < 0.5}
    for held in (half, set(pmids) - half):
        for p, (q, _) in near_duplicates_of(list(pmids), sigs, held, threshold).items():
            a, b = find(p), find(q)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {p: find(p) for p in pmids}


def assign(cluster_of: dict[int, int], val_share: float = 0.05, seed: int = 0) -> dict[int, str]:
    """PMID -> ``train`` or ``validation``; every paper of a cluster gets the same side."""
    return {
        p: "validation" if stable_unit(f"cluster:{c}", seed) < val_share else "train"
        for p, c in cluster_of.items()
    }
