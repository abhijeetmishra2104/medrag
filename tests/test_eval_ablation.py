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
    md = table(rows, ["ndcg@10", "recall@10"]).splitlines()
    assert md[0].startswith("| Step | ndcg@10 | recall@10 | Δ ndcg@10 vs previous")
    assert len(md) == 4
    assert md[2].split("|")[4].strip() == "—"
    assert "+0.200*" in md[3] and md[3].rstrip(" |").endswith("230")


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
