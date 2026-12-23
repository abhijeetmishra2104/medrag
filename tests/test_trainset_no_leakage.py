"""The built training data holds no evaluation paper and no evaluation question.

The held-out set is rebuilt here from the evaluation files themselves (golden questions, relevance labels,
filter questions, PubMedQA, BEIR), not read from the file the build wrote, so a bug in the build cannot hide
itself. Skipped when the dataset has not been built on this machine (it is not in git).
"""

import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from medrag.trainset.leakage import (
    HeldOut,
    QueryIndex,
    eval_questions,
    golden_pmids,
    pubmedqa_pmids,
)

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "data" / "trainset" / "final"
EVAL = ROOT / "eval"

pytestmark = pytest.mark.skipif(
    not (FINAL / "train.parquet").exists(), reason="training data not built here"
)

# The relevance labels as they were when the training data was built (the last label commit before it).
# Labels keep growing afterwards: scoring a model trained on this data means judging the papers it brings
# into a top 10, and those include papers it saw in training. Such later labels describe the evaluation,
# not the training data, so the check uses the labels the build had to respect.
LABELS_AT_BUILD = "5910a6c"


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    cols = ["qid", "query", "pmid", "negative_pmids", "positive", "negatives"]
    out = []
    for split in ("train", "validation"):
        out += pq.read_table(FINAL / f"{split}.parquet", columns=cols).to_pylist()
    return out


def _at_build(rel: str, tmp: Path) -> Path:
    out = tmp / rel.replace("/", "_")
    shown = subprocess.run(
        ["git", "show", f"{LABELS_AT_BUILD}:{rel}"], cwd=ROOT, capture_output=True, text=True
    )
    if shown.returncode != 0:
        pytest.skip(f"git history not available: {shown.stderr.strip()[:100]}")
    out.write_text(shown.stdout, encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def eval_pmids(tmp_path_factory) -> set[int]:
    tmp = tmp_path_factory.mktemp("labels")
    pmids = golden_pmids(
        _at_build("eval/golden/golden_v1.jsonl", tmp),
        [
            _at_build("eval/golden/qrels_v1.jsonl", tmp),
            _at_build("eval/filters/qrels_filters_v1.jsonl", tmp),
        ],
    )
    pmids |= pubmedqa_pmids(ROOT / "data" / "pubmedqa")
    held_file = ROOT / "data" / "trainset" / "held_out.json"
    if held_file.exists():  # BEIR title matches and near-duplicates need the corpus; read them
        pmids |= set(HeldOut.load(held_file).pmids)
    return pmids


def test_there_is_data(rows):
    assert len(rows) > 1000


def test_no_evaluation_paper_is_a_positive(rows, eval_pmids):
    leaks = sorted({r["pmid"] for r in rows} & eval_pmids)
    assert leaks == []


def test_no_evaluation_paper_is_a_negative(rows, eval_pmids):
    leaks = sorted({p for r in rows for p in r["negative_pmids"]} & eval_pmids)
    assert leaks == []


def test_no_evaluation_question_is_a_training_query(rows):
    qs = eval_questions(
        EVAL / "golden" / "golden_v1.jsonl",
        EVAL / "filters" / "filter_questions_v1.jsonl",
        ROOT / "data" / "beir",
        ROOT / "data" / "pubmedqa",
    )
    assert len(qs.get("golden", [])) >= 200
    index = QueryIndex([q for v in qs.values() for q in v])
    leaks = [(r["query"], index.match(r["query"])) for r in rows if index.match(r["query"])]
    assert leaks == []


def test_validation_papers_never_appear_in_training_rows():
    train = pq.read_table(FINAL / "train.parquet", columns=["pmid", "negative_pmids"]).to_pylist()
    val = pq.read_table(FINAL / "validation.parquet", columns=["pmid"]).to_pylist()
    val_pmids = {r["pmid"] for r in val}
    assert val_pmids
    assert not val_pmids & {r["pmid"] for r in train}
    assert not val_pmids & {p for r in train for p in r["negative_pmids"]}


def test_positive_is_never_among_its_negatives(rows):
    assert all(r["pmid"] not in r["negative_pmids"] for r in rows)
    assert all(r["positive"] not in r["negatives"] for r in rows)
