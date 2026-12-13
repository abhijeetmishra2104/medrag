"""Compare two vector sets for the same chunks, for example Kaggle (CUDA, fp16) against laptop (MPS, fp32).

Prints the cosine similarity between the two vectors of each shared chunk, and how often both sets give
the same top 10 neighbours for a sample of shared chunks used as queries.

Usage: uv run python scripts/compare_vectors.py <vectors-folder-A> <vectors-folder-B>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from medrag.index.embed import read_vectors, vectors_as_numpy


def load(folder: Path, limit: int) -> tuple[list[str], np.ndarray]:
    ids: list[str] = []
    vecs = []
    for b in read_vectors(folder):
        ids.extend(b.column("chunk_id").to_pylist())
        vecs.append(vectors_as_numpy(b, b.schema.field("vector").type.list_size))
        if len(ids) >= limit:
            break
    return ids[:limit], np.concatenate(vecs)[:limit]


def main() -> None:
    a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
    b_ids, b = load(b_dir, 10**9)
    a_ids, a = load(a_dir, len(b_ids))
    assert a_ids == b_ids, "the two sets must start with the same chunks"
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    print(f"{len(cos):,} shared chunks; cosine(A, B): min {cos.min():.5f}, mean {cos.mean():.5f}")
    q = np.random.default_rng(0).choice(len(a), 200, replace=False)
    same = np.mean(
        [np.array_equal(np.argsort(-(a @ a[i]))[:10], np.argsort(-(b @ b[i]))[:10]) for i in q]
    )
    overlap = np.mean(
        [len(set(np.argsort(-(a @ a[i]))[:10]) & set(np.argsort(-(b @ b[i]))[:10])) / 10 for i in q]
    )
    print(f"200 queries: identical top 10 in {same:.1%}, mean top-10 overlap {overlap:.3f}")


if __name__ == "__main__":
    main()
