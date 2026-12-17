"""BEIR loading and evaluation on a tiny fake dataset, and appending rows to the results file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from medrag.eval import beir
from medrag.eval.results import append_row, fmt


def _write_beir(folder: Path) -> None:
    (folder / "qrels").mkdir(parents=True)
    docs = [("d1", "Aspirin", "lowers fever"), ("d2", "Statins", "lower LDL"), ("d3", "", "noise")]
    (folder / "corpus.jsonl").write_text(
        "\n".join(json.dumps({"_id": i, "title": t, "text": x}) for i, t, x in docs)
    )
    queries = [("q1", "fever drug"), ("q2", "cholesterol drug"), ("q9", "no labels")]
    (folder / "queries.jsonl").write_text(
        "\n".join(json.dumps({"_id": i, "text": t}) for i, t in queries)
    )
    (folder / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t2\nq2\td2\t1\nq2\td3\t0\n"
    )


class KeywordEncoder:
    """Maps texts onto three axes by keyword, so the right ranking is known in advance."""

    def _vec(self, text: str) -> list[float]:
        t = text.lower()
        return [float("fever" in t), float("ldl" in t or "cholesterol" in t), 0.1]

    def encode_passages(self, texts, batch_size: int = 32) -> np.ndarray:
        v = np.array([self._vec(t) for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def encode_queries(self, queries, batch_size: int = 32) -> np.ndarray:
        return self.encode_passages(queries)


def test_load_and_evaluate(tmp_path: Path) -> None:
    folder = tmp_path / "toy"
    _write_beir(folder)
    data = beir.load(folder)
    assert data.doc_ids == ["d1", "d2", "d3"]
    assert data.doc_texts[0] == "Aspirin lowers fever" and data.doc_texts[2] == "noise"
    assert set(data.queries) == {"q1", "q2"}  # q9 has no labels
    vecs = beir.doc_vectors(data, KeywordEncoder(), tmp_path / "v.npy")
    assert (tmp_path / "v.npy").exists()
    scores = beir.evaluate(data, KeywordEncoder(), vecs)
    assert scores["ndcg@10"] == 1.0 and scores["mrr@10"] == 1.0 and scores["queries"] == 2


RESULTS = """# Results

## Golden

| ID | Date | Value | Commit |
|----|------|-------|--------|
| R1 | 2026-01-01 | 0.5 | abc |

## Other

| ID | Date | X |
|----|------|---|
"""


def test_append_row_numbers_rows_per_table(tmp_path: Path) -> None:
    path = tmp_path / "RESULTS.md"
    path.write_text(RESULTS)
    assert append_row("Golden", "R", ["0.7", "def"], path, today="2026-12-17") == "R2"
    assert append_row("Other", "X", ["a|b"], path, today="2026-12-17") == "X1"
    lines = path.read_text().splitlines()
    assert "| R2 | 2026-12-17 | 0.7 | def |" in lines
    r1 = lines.index("| R1 | 2026-01-01 | 0.5 | abc |")
    assert lines[r1 + 1] == "| R2 | 2026-12-17 | 0.7 | def |"
    assert lines[-1] == "| X1 | 2026-12-17 | a\\|b |"
    with pytest.raises(ValueError):
        append_row("Missing", "M", [], path)


def test_fmt() -> None:
    assert fmt(0.12345) == "0.123" and fmt(float("nan")) == "n/a" and fmt(None) == "n/a"


def test_doc_vectors_resume_from_saved_blocks(tmp_path: Path) -> None:
    folder = tmp_path / "toy"
    _write_beir(folder)
    data = beir.load(folder)
    cache = tmp_path / "v.npy"
    full = beir.doc_vectors(data, KeywordEncoder(), cache, block=2)
    assert not cache.with_suffix(".parts").exists()  # blocks are removed once the cache is whole
    # Pretend a run stopped after the first block: only that block is on disk, the rest is encoded.
    cache.unlink()
    parts = cache.with_suffix(".parts")
    parts.mkdir()
    order = np.argsort([len(t) for t in data.doc_texts], kind="stable")
    first = KeywordEncoder().encode_passages([data.doc_texts[i] for i in order[:2]])
    np.save(parts / f"{0:08d}-3.npy", first)

    class Counting(KeywordEncoder):
        seen = 0

        def encode_passages(self, texts, batch_size: int = 32):
            Counting.seen += len(texts)
            return super().encode_passages(texts)

    again = beir.doc_vectors(data, Counting(), cache, block=2)
    assert Counting.seen == 1 and np.allclose(again, full)
