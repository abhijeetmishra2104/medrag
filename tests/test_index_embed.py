from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from medrag.index.chunk import ChunkConfig, build_chunks
from medrag.index.embed import embed_chunks, model_slug, read_vectors, vectors_as_numpy
from tests.test_index_chunk import _write_corpus, words


class FakeEmbedder:
    """Deterministic 4-dimensional unit vectors from the text's length; counts calls."""

    model_name = "fake/model-v1"
    device = "cpu"
    dim = 4
    query_prefix = "q: "

    def __init__(self) -> None:
        self.calls: list[int] = []

    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        self.calls.append(len(texts))
        v = np.array([[len(t), 1.0, 2.0, 3.0] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _chunks(tmp_path: Path, n_docs: int = 5) -> Path:
    corpus = tmp_path / "corpus"
    _write_corpus(
        corpus,
        [{"pmid": i + 1, "title": f"T{i}.", "abstract": "x " * (i + 1)} for i in range(n_docs)],
    )
    out = tmp_path / "chunks"
    build_chunks(corpus, out, ChunkConfig(max_tokens=64, shard_rows=2), count=words)
    return out


def test_embed_writes_shards_and_resumes(tmp_path: Path) -> None:
    chunks = _chunks(tmp_path)
    out = tmp_path / "vectors"
    fake = FakeEmbedder()
    r = embed_chunks(chunks, out, fake)  # type: ignore[arg-type]
    m = r.manifest
    assert (r.embedded, m["vectors"], m["complete"], m["dim"]) == (5, 5, True, 4)
    assert fake.calls == [2, 2, 1]
    batches = list(read_vectors(out))
    ids = [c for b in batches for c in b.column("chunk_id").to_pylist()]
    assert ids == ["1-0", "2-0", "3-0", "4-0", "5-0"]
    vecs = np.concatenate([vectors_as_numpy(b, 4) for b in batches])
    assert vecs.shape == (5, 4)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, rtol=1e-6)

    # Simulate a run that died after the first shard: only the missing shards are embedded again.
    (out / "part-00001.parquet").unlink()
    fake2 = FakeEmbedder()
    r2 = embed_chunks(chunks, out, fake2)  # type: ignore[arg-type]
    assert fake2.calls == [2] and r2.embedded == 2 and r2.manifest["complete"]


def test_embed_limit_and_resume_from(tmp_path: Path) -> None:
    chunks = _chunks(tmp_path)
    first = tmp_path / "first"
    r = embed_chunks(chunks, first, FakeEmbedder(), limit=3)  # type: ignore[arg-type]
    assert r.manifest["vectors"] == 3 and not r.manifest["complete"]
    assert pq.read_metadata(first / "part-00001.parquet").num_rows == 1

    # A new run in a fresh folder copies the finished first shard and redoes the partial second one.
    fake = FakeEmbedder()
    second = tmp_path / "second"
    r2 = embed_chunks(chunks, second, fake, resume_from=first)  # type: ignore[arg-type]
    assert fake.calls == [2, 1] and r2.manifest["complete"]
    done = json.loads((second / "part-00000.done.json").read_text())
    assert done["model"] == "fake/model-v1" and done["rows"] == 2


def test_model_slug() -> None:
    assert model_slug("BAAI/bge-base-en-v1.5") == "bge-base-en-v1.5"
