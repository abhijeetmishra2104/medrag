"""Fine-tuning data and scoring helpers (no models, no network)."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from medrag.finetune.data import (
    EvalSet,
    chunk_texts,
    load_rows,
    training_columns,
    validation_set,
)
from medrag.finetune.embedder import RunConfig
from medrag.finetune.evaluate import Encoders, evaluate


def _rows(n: int) -> list[dict]:
    return [
        {
            "qid": f"{1000 + i // 3}-0:{['keyword', 'question', 'clinical'][i % 3]}",
            "style": "keyword",
            "query": f"query {i}",
            "chunk_id": f"{1000 + i // 3}-0",
            "pmid": 1000 + i // 3,
            "positive_point_id": (1000 + i // 3) * 1000,
            "negative_point_ids": [(5000 + i) * 1000, (6000 + i) * 1000][: 1 + i % 2],
        }
        for i in range(n)
    ]


def test_subsets_are_nested_and_keep_passages_together(tmp_path):
    path = tmp_path / "train_ids.parquet"
    pq.write_table(pa.Table.from_pylist(_rows(300)), path)
    small = load_rows(path, 30)
    big = load_rows(path, 150)
    assert len(small) == 30 and len(big) == 150
    assert {r["qid"] for r in small} <= {r["qid"] for r in big}
    assert len(load_rows(path)) == 300


def test_training_columns_drop_rows_without_enough_negatives():
    rows = _rows(4)  # negatives: 1, 2, 1, 2
    texts = {
        p: f"text {p}" for r in rows for p in [r["positive_point_id"], *r["negative_point_ids"]]
    }
    one = training_columns(rows, texts, 1, "Q: ")
    assert list(one) == ["anchor", "positive", "negative_1"]
    assert len(one["anchor"]) == 4 and one["anchor"][0] == "Q: query 0"
    two = training_columns(rows, texts, 2, "")
    assert (
        len(two["anchor"]) == 2 and two["negative_2"][0] == texts[rows[1]["negative_point_ids"][1]]
    )
    none = training_columns(rows, texts, 0, "")
    assert list(none) == ["anchor", "positive"] and len(none["anchor"]) == 4


def test_validation_set_marks_only_the_own_paper_relevant():
    es = validation_set(_rows(2), negatives_per_query=1)
    q = "1000-0:keyword"
    assert es.grades[q] == {1000: 2}
    assert es.pmid_of[1000000] == 1000 and es.pmid_of[5000000] == 5000


def test_chunk_texts_joins_title_and_text(tmp_path):
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"point_id": 7000, "title": "T", "text": "body"},
                {"point_id": 8000, "title": "U", "text": ""},
            ]
        ),
        tmp_path / "part-00000.parquet",
    )
    assert chunk_texts(tmp_path, [7000, 8000]) == {7000: "T body", 8000: "U"}
    with pytest.raises(KeyError):
        chunk_texts(tmp_path, [9000])


def test_evaluate_ranks_within_pool_at_paper_level():
    corpus = {1000: "a", 1001: "a2", 2000: "b", 3000: "c"}
    es = EvalSet(
        "t",
        {"q": "a"},
        corpus=corpus,
        pmid_of={1000: 1, 1001: 1, 2000: 2, 3000: 3},
        grades={"q": {1: 2, 3: 1}},
        pool={"q": [1000, 1001, 2000]},  # paper 3 is not in the pool
    )
    vec = {"a": [1, 0], "a2": [0.9, 0.1], "b": [0.5, 0.5], "c": [1, 0]}

    def enc(texts):
        v = np.array([vec[t] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    out = evaluate(es, Encoders("toy", enc, enc))
    assert out["recall@10"] == 0.5  # paper 1 found once (two chunks), paper 3 outside the pool
    assert out["mrr@10"] == 1.0
    assert out["n"] == 1 and out["passages"] == 4


def test_run_config_rejects_unknown_settings():
    assert RunConfig.from_dict({"name": "x", "hard_negatives": 0}).hard_negatives == 0
    with pytest.raises(ValueError):
        RunConfig.from_dict({"name": "x", "hardnegatives": 1})
