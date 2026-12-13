"""Show that cosine and dot product rank identically for unit-length vectors, and differ otherwise.

Uses stored chunk vectors: 200 of them act as queries against all of them.
Usage: uv run python scripts/check_distance.py [vectors-folder]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from medrag.index.embed import read_vectors, vectors_as_numpy


def same_top10(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    return float(
        np.mean(
            [
                np.array_equal(np.argsort(-a)[:10], np.argsort(-b)[:10])
                for a, b in zip(scores_a, scores_b, strict=True)
            ]
        )
    )


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/vectors-sample/bge-base-en-v1.5")
    v = np.concatenate(
        [vectors_as_numpy(b, b.schema.field("vector").type.list_size) for b in read_vectors(folder)]
    )
    v = v[:20_000]
    norms = np.linalg.norm(v, axis=1)
    print(f"{len(v):,} vectors, length min {norms.min():.7f} max {norms.max():.7f}")
    rng = np.random.default_rng(0)
    q = v[rng.choice(len(v), 200, replace=False)]

    def cosine(q: np.ndarray, m: np.ndarray) -> np.ndarray:
        return (q @ m.T) / (np.linalg.norm(q, axis=1)[:, None] * np.linalg.norm(m, axis=1)[None, :])

    print("top-10 identical, cosine vs dot, unit vectors:", same_top10(q @ v.T, cosine(q, v)))
    scaled = v * rng.uniform(0.5, 2.0, len(v)).astype(np.float32)[:, None]
    print(
        "top-10 identical, cosine vs dot, lengths scaled 0.5-2x:",
        same_top10(q @ scaled.T, cosine(q, scaled)),
    )


if __name__ == "__main__":
    main()
