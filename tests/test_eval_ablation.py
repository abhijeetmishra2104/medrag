"""Ablation table and RESULTS section writing, on hand-made records."""

from __future__ import annotations

from pathlib import Path

from medrag.eval import report
from medrag.eval.ablation import Grid, Row, record, stage_p95, table


def _recs(ndcg: list[float], ms: float) -> list[dict]:
    return [
        {
            "id": f"q{i}",
            "qtype": "single_fact",
            "expected": "answer",
            "retrieval": {"ndcg@10": v, "recall@10": v, "judged@10": 1.0},
            "retrieval_ms": ms,
            "stage_ms": {"first_stage": ms / 2, "rerank": ms / 2},
        }
        for i, v in enumerate(ndcg)
    ]


def _row(label: str, ndcg: list[float], ms: float) -> Row:
    recs = _recs(ndcg, ms)
    return Row(label, label, Path("x"), recs, True, report.summarize(recs))


def test_table_has_one_line_per_row_and_paired_deltas() -> None:
    rows = [_row("base", [0.5] * 20, 30), _row("+rerank", [0.7] * 20, 230)]
    md = table(rows, ["ndcg@10", "recall@10"], ["ndcg@10", "recall@10"]).splitlines()
    assert md[0].startswith(
        "| Step | ndcg@10 | recall@10 | Δ ndcg@10 vs previous | Δ ndcg@10 vs first"
    )
    assert len(md) == 4
    assert md[2].split("|")[4].strip() == "—"
    assert "+0.200*" in md[3] and md[3].rstrip(" |").endswith("230")
    assert "p95" not in table(rows, ["ndcg@10"], latency=False)


def test_vs_compares_a_variant_with_the_row_it_would_replace() -> None:
    rows = [
        _row("base", [0.5] * 20, 30),
        _row("kept", [0.7] * 20, 230),
        _row("variant a", [0.6] * 20, 230),
        _row("variant b", [0.8] * 20, 230),
    ]
    rows[3].vs = "kept"
    md = table(rows, ["ndcg@10"], latency=False).splitlines()
    assert "-0.100*" in md[4].split("|")[3]  # variant a vs the row above it (kept)
    assert "+0.100*" in md[5].split("|")[3]  # variant b vs kept, not vs variant a (+0.200)
    assert "+0.300*" in md[5].split("|")[4]  # and vs the first row


def test_stage_p95() -> None:
    assert stage_p95(_recs([0.5] * 5, 100)) == {"first_stage": 50, "rerank": 50, "total": 100}


def test_record_adds_then_replaces_only_its_subsection(tmp_path: Path) -> None:
    p = tmp_path / "R.md"
    p.write_text("# R\n\n## Ablation summary\n\nIntro.\n\n## Next\n\nkeep\n", encoding="utf-8")
    g = Grid("g1", "desc", [])
    record("| T1 |", g, "dev", 10, "cmd", p)
    record("| other |", Grid("g2", "d2", []), "dev", 10, "cmd", p)
    record("| T2 |", g, "dev", 10, "cmd", p)
    text = p.read_text(encoding="utf-8")
    assert "| T1 |" not in text and "| T2 |" in text and "| other |" in text
    assert text.index("Intro.") < text.index("### g1") and text.index("### g2") < text.index(
        "## Next"
    )
    assert text.endswith("## Next\n\nkeep\n")


def test_latest_run_rescores_on_current_labels(tmp_path: Path, monkeypatch) -> None:
    import json

    import medrag.eval.runner as runner
    from medrag.eval.ablation import latest_run

    golden = tmp_path / "g.jsonl"
    golden.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"q{i}",
                    "question": "x",
                    "gold_answer": "",
                    "qtype": "single_fact",
                    "expected": "answer",
                    "source_pmids": [1],
                    "split": "test",
                }
            )
            for i in range(2)
        )
    )
    qrels = tmp_path / "qrels.jsonl"
    qrels.write_text(
        json.dumps({"qid": "q0", "pmid": 7, "grade": 2, "by": "t"})
        + "\n"
        + json.dumps({"qid": "q1", "pmid": 1, "grade": 2, "by": "t"})
    )
    runs = tmp_path / "runs"
    old, new = runs / "20260101-000000_cfg_test", runs / "20260102-000000_cfg_test"
    for d, n in ((old, 2), (new, 1)):  # the newest run is incomplete: skip it
        d.mkdir(parents=True)
        recs = [{"id": f"q{i}", "expected": "answer", "ranked": [7, 1],
                 "retrieval": {"ndcg@10": 0.0}} for i in range(n)]  # fmt: skip
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    monkeypatch.setattr(runner, "RUNS_DIR", runs)
    cfg = runner.EvalConfig(name="cfg", golden=golden, qrels=qrels)
    run_dir, records = latest_run(cfg, "test")
    assert run_dir == old
    assert records[0]["retrieval"]["ndcg@10"] == 1.0  # re-scored, not the stored 0.0
