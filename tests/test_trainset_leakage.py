import json

import numpy as np

from medrag.ingest.dedup import MinHasher
from medrag.trainset.leakage import (
    HeldOut,
    QueryIndex,
    beir_relevant_titles,
    check_leaks,
    golden_pmids,
    near_duplicates_of,
    normalize,
)


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_golden_pmids_take_sources_and_relevant_labels_only(tmp_path):
    golden = _jsonl(tmp_path / "g.jsonl", [{"id": "q1", "question": "x", "source_pmids": [1, 2]}])
    qrels = _jsonl(
        tmp_path / "q.jsonl",
        [
            {"qid": "q1", "pmid": 3, "grade": 1, "by": "j"},
            {"qid": "q1", "pmid": 4, "grade": 2, "by": "j"},
            {"qid": "q1", "pmid": 5, "grade": 0, "by": "j"},
        ],
    )
    assert golden_pmids(golden, [qrels]) == {1, 2, 3, 4}


def test_beir_titles_only_relevant_and_long_enough(tmp_path):
    d = tmp_path / "scifact"
    (d / "qrels").mkdir(parents=True)
    _jsonl(
        d / "corpus.jsonl",
        [
            {"_id": "a", "title": "Statins and Breast Cancer Survival in Finland", "text": ""},
            {"_id": "b", "title": "Unrelated paper about the knee joint", "text": ""},
            {"_id": "c", "title": "Editorial", "text": ""},
        ],
    )
    (d / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n1\ta\t1\n1\tb\t0\n2\tc\t1\n")
    assert beir_relevant_titles(tmp_path)["scifact"] == {
        "statins and breast cancer survival in finland"
    }


def test_query_index_catches_exact_and_near_copies_only():
    idx = QueryIndex(["Does metformin reduce cancer risk in adults with type 2 diabetes?"])
    assert idx.match("does METFORMIN reduce cancer risk in adults with type 2 diabetes") is not None
    near = idx.match("Does metformin reduce cancer risk in older adults with type 2 diabetes?")
    assert near is not None and 0.6 <= near[1] < 1.0
    assert idx.match("metformin cancer risk") is None
    assert idx.match("How does exercise affect blood pressure in adolescents?") is None


def test_near_duplicates_of_finds_a_reworded_copy_of_a_held_out_paper():
    hasher = MinHasher()
    base = (
        "We randomised 240 adults with chronic kidney disease to dapagliflozin or placebo and followed "
        "them for two years; the primary outcome was a sustained decline in kidney function, end-stage "
        "kidney disease or death from renal causes, which occurred less often with dapagliflozin."
    )
    copy = base.replace("two years", "24 months")
    other = (
        "A qualitative interview study of nurses' experiences with night shifts in rural hospitals."
    )
    sigs = np.stack([hasher.signature(t) for t in (base, copy, other)])
    found = near_duplicates_of([10, 11, 12], sigs, held={10}, threshold=0.5)
    assert set(found) == {11}
    assert found[11][0] == 10


def test_check_leaks_reports_positive_negative_and_query_leaks():
    held = HeldOut({7: "golden", 8: "pubmedqa"}, {"golden": ["What causes gout flares?"]}, {})
    rows = [
        {"query": "ok query about asthma inhalers", "pmid": 1, "negative_pmids": [2, 3]},
        {"query": "another fine query", "pmid": 7, "negative_pmids": []},
        {"query": "a third", "pmid": 4, "negative_pmids": [8]},
        {"query": "what causes gout flares", "pmid": 5, "negative_pmids": []},
    ]
    report = check_leaks(rows, held)
    assert not report.ok
    assert ("positive", 7, "golden") in report.pmid_leaks
    assert ("negative", 8, "pubmedqa") in report.pmid_leaks
    assert len(report.query_leaks) == 1
    assert check_leaks(rows[:1], held).ok


def test_held_out_round_trips_through_json(tmp_path):
    held = HeldOut({1: "golden"}, {"golden": ["q?"]}, {"golden": 1})
    held.save(tmp_path / "h.json")
    back = HeldOut.load(tmp_path / "h.json")
    assert back.pmids == {1: "golden"} and back.questions == {"golden": ["q?"]}


def test_normalize_ignores_case_and_punctuation():
    assert normalize("  COVID-19:  Risk?") == "covid 19 risk"
