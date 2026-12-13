from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from medrag.index.chunk import ChunkConfig, build_chunks
from medrag.index.embed import embed_chunks
from medrag.index.retriever import DenseRetriever, SearchFilter, SearchParams
from medrag.index.store import IndexConfig, describe, load
from tests.test_index_chunk import _write_corpus, words

pytestmark = pytest.mark.filterwarnings("ignore:.*local Qdrant|.*Local mode:UserWarning")

TOPICS = ["heart", "lung", "brain", "liver", "kidney", "skin"]


class TopicEmbedder:
    """One dimension per topic word: a text about "lung" points along the lung axis."""

    model_name = "fake/topics"
    device = "cpu"
    dim = len(TOPICS)
    query_prefix = ""

    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        v = np.array([[t.lower().count(w) + 0.01 for w in TOPICS] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self.encode_passages(queries, batch_size)


@pytest.fixture
def index(tmp_path: Path) -> tuple[QdrantClient, IndexConfig, int]:
    docs = []
    for i, topic in enumerate(TOPICS):
        docs.append(
            {
                "pmid": 100 + i,
                "title": f"A {topic} study.",
                "abstract": f"We studied the {topic} in detail.",
                "year": 2020 + i,
                "publication_types": ["Review"] if i % 2 else ["Journal Article"],
                "journal": "J Test",
            }
        )
    _write_corpus(tmp_path / "corpus", docs)
    build_chunks(tmp_path / "corpus", tmp_path / "chunks", ChunkConfig(shard_rows=4), count=words)
    embed_chunks(tmp_path / "chunks", tmp_path / "vectors", TopicEmbedder())  # type: ignore[arg-type]
    client = QdrantClient(":memory:")
    cfg = IndexConfig("test", dim=len(TOPICS), quantization="none")
    result = load(client, cfg, tmp_path / "chunks", tmp_path / "vectors", batch_size=4)
    return client, cfg, result.points


def test_load_counts_and_describe(index: tuple[QdrantClient, IndexConfig, int]) -> None:
    client, cfg, points = index
    assert points == len(TOPICS)
    info = describe(client, cfg.collection)
    assert info["points"] == len(TOPICS) and info["dim"] == len(TOPICS)


def test_dense_search_ranks_and_returns_metadata(
    index: tuple[QdrantClient, IndexConfig, int],
) -> None:
    client, cfg, _ = index
    r = DenseRetriever(client, cfg.collection, TopicEmbedder(), SearchParams(ef=16))
    hits = r.search("what happens in the lung?", k=3)
    assert len(hits) == 3
    top = hits[0]
    assert (top.pmid, top.chunk_id, top.title) == (101, "101-0", "A lung study.")
    assert top.metadata["year"] == 2021 and top.metadata["journal"] == "J Test"
    assert hits[0].score > hits[1].score >= hits[2].score


def test_dense_search_filters(index: tuple[QdrantClient, IndexConfig, int]) -> None:
    client, cfg, _ = index
    r = DenseRetriever(client, cfg.collection, TopicEmbedder())
    hits = r.search("lung", k=10, filters=SearchFilter(year_min=2022, year_max=2024))
    assert {h.metadata["year"] for h in hits} <= {2022, 2023, 2024} and len(hits) == 3
    reviews = r.search("lung", k=10, filters=SearchFilter(publication_types=("Review",)))
    assert {h.pmid for h in reviews} == {101, 103, 105}


def test_refuses_to_overwrite(index: tuple[QdrantClient, IndexConfig, int], tmp_path: Path) -> None:
    client, cfg, _ = index
    with pytest.raises(FileExistsError):
        load(client, cfg, tmp_path / "chunks", tmp_path / "vectors")
