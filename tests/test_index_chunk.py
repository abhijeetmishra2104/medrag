from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from medrag.index.chunk import (
    MAX_CHUNKS_PER_DOC,
    ChunkConfig,
    build_chunks,
    chunk_document,
    embed_text,
    plan_windows,
    read_chunks,
    split_sentences,
)
from medrag.ingest.build import SCHEMA as CORPUS_SCHEMA


def words(texts: Sequence[str]) -> list[int]:
    """A stand-in tokenizer: one token per word. Keeps the tests offline and easy to reason about."""
    return [len(t.split()) for t in texts]


def sentence(i: int, n: int = 10) -> str:
    return "Word " + " ".join(f"s{i}w{j}" for j in range(n - 2)) + " end."


def test_split_sentences_keeps_decimals_and_abbreviations() -> None:
    text = (
        "BACKGROUND: Risk was 0.5 vs. 1.2 in controls, e.g. in adults. It fell.\n"
        "RESULTS: P < 0.05 was found. (Brackets) start here."
    )
    assert split_sentences(text) == [
        "BACKGROUND: Risk was 0.5 vs. 1.2 in controls, e.g. in adults.",
        "It fell.",
        "RESULTS: P < 0.05 was found.",
        "(Brackets) start here.",
    ]


def test_plan_windows_balanced_with_overlap() -> None:
    # 600 tokens, budget 400: two windows of about 300, the second repeating one sentence.
    assert plan_windows([100] * 6, budget=400, overlap=1) == [(0, 3), (2, 6)]
    # No overlap: plain halves.
    assert plan_windows([100] * 6, budget=400, overlap=0) == [(0, 3), (3, 6)]


def test_plan_windows_never_exceeds_budget() -> None:
    sizes = [37, 5, 80, 12, 64, 64, 9, 100, 3, 41, 77, 20]
    windows = plan_windows(sizes, budget=120, overlap=1)
    assert all(sum(sizes[a:b]) <= 120 for a, b in windows)
    assert windows[0][0] == 0 and windows[-1][1] == len(sizes)
    for (a1, b1), (a2, _) in itertools.pairwise(windows):
        # One sentence of overlap, nothing skipped (a one-sentence window cannot overlap).
        assert a2 == max(b1 - 1, a1 + 1)


def test_short_document_is_one_chunk() -> None:
    cfg = ChunkConfig(max_tokens=50)
    chunks = chunk_document(123, "A title.", "Short abstract here.", words, cfg, {"year": 2025})
    assert len(chunks) == 1
    c = chunks[0]
    assert (c.chunk_id, c.point_id, c.n_chunks) == ("123-0", 123 * MAX_CHUNKS_PER_DOC, 1)
    assert c.text == "Short abstract here." and c.n_tokens == 5
    assert c.row()["year"] == 2025


def test_long_document_is_split_with_title_in_every_chunk() -> None:
    # Budget 40 tokens; the title takes 3, so 37 are left: 3 sentences of 10 per chunk. With one sentence
    # of overlap each chunk moves on 2 sentences, so 10 sentences need 5 chunks.
    cfg = ChunkConfig(max_tokens=42)
    sentences = [sentence(i) for i in range(10)]
    abstract = " ".join(sentences)
    chunks = chunk_document(7, "The study title.", abstract, words, cfg)
    assert [c.chunk_id for c in chunks] == ["7-0", "7-1", "7-2", "7-3", "7-4"]
    assert all(c.n_chunks == 5 for c in chunks)
    assert all(c.n_tokens <= cfg.budget for c in chunks)
    assert all(c.n_tokens == len(embed_text(c.title, c.text).split()) for c in chunks)
    # Every sentence appears, in order, and neighbours share exactly one sentence.
    seen = [s for c in chunks for s in split_sentences(c.text)]
    assert sorted(set(seen), key=seen.index) == sentences
    for a, b in itertools.pairwise(chunks):
        assert split_sentences(a.text)[-1] == split_sentences(b.text)[0]


def test_sentence_longer_than_window_is_cut_by_words() -> None:
    cfg = ChunkConfig(max_tokens=22)
    abstract = "Table " + " ".join(f"v{i}" for i in range(60)) + "."
    chunks = chunk_document(9, "T.", abstract, words, cfg)
    assert len(chunks) > 1
    assert all(c.n_tokens <= cfg.budget for c in chunks)
    joined = " ".join(c.text for c in chunks).split()
    assert set(joined) == set(abstract.split())


def _write_corpus(folder: Path, docs: list[dict[str, object]]) -> None:
    import pyarrow as pa

    folder.mkdir(parents=True)
    defaults = {f.name: ([] if pa.types.is_list(f.type) else None) for f in CORPUS_SCHEMA}
    defaults.update(version=1, has_erratum=False, has_expression_of_concern=False, n_words=1)
    defaults.update(source_file="x.xml.gz")
    rows = [{**defaults, **d} for d in docs]
    pq.write_table(pa.Table.from_pylist(rows, schema=CORPUS_SCHEMA), folder / "part-00000.parquet")
    manifest = {
        "fingerprint": "abc",
        "documents": len(rows),
        "outputs": [{"path": "part-00000.parquet"}],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))


def test_build_chunks_writes_shards_and_is_idempotent(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    long_abstract = " ".join(sentence(i) for i in range(8))
    _write_corpus(
        corpus,
        [
            {"pmid": 1, "title": "One.", "abstract": "Short text.", "year": 2025},
            {
                "pmid": 2,
                "title": "Two.",
                "abstract": long_abstract,
                "publication_types": ["Review"],
            },
            {"pmid": 3, "title": "Three.", "abstract": "Another short one."},
        ],
    )
    out = tmp_path / "chunks"
    cfg = ChunkConfig(max_tokens=42, shard_rows=2)
    result = build_chunks(corpus, out, cfg, count=words)
    m = result.manifest
    assert not result.up_to_date
    assert (m["documents"], m["split_documents"], m["over_budget_chunks"]) == (3, 1, 0)
    rows = [r for b in read_chunks(out) for r in b.to_pylist()]
    assert len(rows) == m["chunks"] == sum(o["rows"] for o in m["outputs"])
    assert len(m["outputs"]) == -(-len(rows) // 2)
    assert [r["pmid"] for r in rows] == sorted(r["pmid"] for r in rows)
    pmid2 = [r for r in rows if r["pmid"] == 2]
    assert len(pmid2) > 1 and all(r["publication_types"] == ["Review"] for r in pmid2)
    assert rows[0]["year"] == 2025 and rows[0]["point_id"] == 1000

    again = build_chunks(corpus, out, cfg, count=words)
    assert again.up_to_date and again.manifest == m
    with pytest.raises(FileNotFoundError):
        build_chunks(tmp_path / "missing", out, cfg, count=words)
