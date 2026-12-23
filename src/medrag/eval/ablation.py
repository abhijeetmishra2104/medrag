"""Ablation runner: evaluate a list of configurations on the same questions and build one table.

    uv run medrag eval ablation --grid retrieval_v1 --split dev
    uv run medrag eval ablation --grid retrieval_v1 --split test --record

A grid file (``configs/eval/ablations/<name>.yaml``) lists rows in order, each adding one component:

    name: retrieval_v1
    description: ...
    rows:
      - {label: "baseline (dense)", config: baseline_dense}
      - {label: "+ hybrid", config: hybrid_weighted}

Every row runs on the same questions. Each row is compared, paired, with the row before it (what this
component added) and with the first row (total gain so far). Cached answers, judgements and LLM rewrites are
reused, so re-running a grid only pays for what changed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from medrag.eval import report
from medrag.eval.metrics import percentile
from medrag.eval.results import RESULTS_PATH, fmt, git_commit

GRID_DIR = Path("configs/eval/ablations")
OUT_DIR = Path("artifacts/eval/ablations")
SECTION = "Ablation summary"


@dataclass
class Grid:
    name: str
    description: str
    rows: list[dict[str, str]]

    @classmethod
    def load(cls, name_or_path: str) -> Grid:
        path = Path(name_or_path)
        if not path.suffix:
            path = GRID_DIR / f"{name_or_path}.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(data["name"], data.get("description", ""), list(data["rows"]))


@dataclass
class Row:
    label: str
    config: str
    run_dir: Path
    records: list[dict[str, Any]]
    complete: bool
    summary: dict[str, Any] = field(default_factory=dict)
    vs: str | None = None
    """Config name of the row this one is compared with in the "vs previous" column (default: the row
    above). Lets a "not kept" variant be measured against the row it would replace."""


def run_grid(
    grid: Grid,
    split: str,
    *,
    generate: bool = False,
    reuse: bool = False,
    progress: Callable[[str], None] = print,
) -> list[Row]:
    """Run every row. With ``reuse``, take each row's latest complete run folder for this split instead
    (run them one per process with ``medrag eval --config X --no-generate`` when memory is tight); their
    retrieval scores are recomputed against the current label file, so rows stay comparable."""
    from medrag.eval.runner import EvalConfig, run

    rows: list[Row] = []
    for spec in grid.rows:
        cfg = EvalConfig.load(spec["config"])
        progress(f"== {spec['label']} ({cfg.name})")
        if reuse:
            run_dir, records = latest_run(cfg, split)
            complete = True
        else:
            res = run(cfg, split=split, generate=generate, use_judge=generate, progress=progress)
            run_dir, records, complete = res.run_dir, res.records, res.complete
            free_accelerator_memory()
        summary = report.summarize(records)
        rows.append(
            Row(spec["label"], cfg.name, run_dir, records, complete, summary, spec.get("vs"))
        )
    return rows


def latest_run(cfg: Any, split: str) -> tuple[Path, list[dict[str, Any]]]:
    """Newest run folder of ``cfg`` on ``split`` that has every question, re-scored on today's labels."""
    from medrag.eval.golden import load_golden, load_qrels
    from medrag.eval.metrics import retrieval_scores
    from medrag.eval.runner import RUNS_DIR

    want = {i.id for i in load_golden(cfg.golden) if split in ("all", i.split)}
    qrels = load_qrels(cfg.qrels)
    for run_dir in sorted(RUNS_DIR.glob(f"*_{cfg.name}_{split}"), reverse=True):
        path = run_dir / "results.jsonl"
        if not path.exists():
            continue
        records = [json.loads(x) for x in path.read_text().splitlines()]
        if {r["id"] for r in records} != want:
            continue
        for r in records:
            grades = qrels.get(r["id"], {})
            if r.get("expected") == "answer" and any(g > 0 for g in grades.values()):
                r["retrieval"] = retrieval_scores(r["ranked"], grades)
        return run_dir, records
    raise FileNotFoundError(f"no complete run of {cfg.name} on {split} in {RUNS_DIR}")


def free_accelerator_memory() -> None:
    """Drop the models of the row just run before the next row loads its own (8 GB machine)."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:  # pragma: no cover
        pass


def stage_p95(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """p95 of each recorded retrieval stage (ms), plus the whole retrieval call."""
    stages: dict[str, list[float]] = {}
    for r in records:
        for k, v in (r.get("stage_ms") or {}).items():
            stages.setdefault(k, []).append(v)
        if "retrieval_ms" in r:
            stages.setdefault("total", []).append(r["retrieval_ms"])
    return {k: percentile(v, 95) for k, v in stages.items()}


def table(
    rows: Sequence[Row],
    keys: Sequence[str],
    delta_keys: Sequence[str] | None = None,
    latency: bool = True,
) -> str:
    """Markdown: one line per row with each metric and its 95% interval, then for each of ``delta_keys``
    the paired change against the row before (or the row a `vs` names) and against the first row
    (* marks p < 0.05).
    ``latency`` adds the p95 of the whole retrieval call as measured in these runs."""
    delta_keys = list(delta_keys or keys[:1])
    head = ["Step", *keys]
    for k in delta_keys:
        head += [f"Δ {k} vs previous", f"Δ {k} vs first"]
    head.append("judged@10")
    if latency:
        head.append("p95 ms")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    base = rows[0].records
    for i, row in enumerate(rows):
        m = row.summary["metrics"]
        cells = [row.label]
        for k in keys:
            v = m.get(k, {})
            cells.append(
                "n/a"
                if not v or v["n"] == 0
                else f"{fmt(v['mean'])} [{fmt(v['low'])}, {fmt(v['high'])}]"
            )
        ref = next((r for r in rows if r.config == row.vs), rows[i - 1]) if i else None
        prev = report.compare(ref.records, row.records, delta_keys) if ref else {}
        tot = report.compare(base, row.records, delta_keys) if i else {}
        for k in delta_keys:
            cells.append(_delta(prev.get(k)))
            cells.append(_delta(tot.get(k)) if i > 1 else ("—" if i == 0 else "same"))
        cells.append(fmt(m.get("judged@10", {}).get("mean")))
        if latency:
            cells.append(fmt(stage_p95(row.records).get("total"), 0))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _delta(c: dict[str, Any] | None) -> str:
    if not c:
        return "—"
    star = "*" if c["p"] < 0.05 else ""
    return f"{c['diff']:+.3f}{star} [{c['low']:+.3f}, {c['high']:+.3f}] p {c['p']:.3f}"


def write(rows: Sequence[Row], grid: Grid, split: str, keys: Sequence[str], command: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    out = OUT_DIR / f"{stamp}_{grid.name}_{split}"
    out.mkdir(parents=True, exist_ok=True)
    md = table(rows, keys)
    (out / "table.md").write_text(md + "\n", encoding="utf-8")
    (out / "rows.json").write_text(
        json.dumps(
            [
                {
                    "label": r.label,
                    "config": r.config,
                    "run_dir": str(r.run_dir),
                    "complete": r.complete,
                    "stage_p95_ms": stage_p95(r.records),
                    "metrics": r.summary["metrics"],
                }
                for r in rows
            ],
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    (out / "meta.json").write_text(
        json.dumps(
            {"grid": grid.name, "split": split, "commit": git_commit(), "command": command},
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def record(
    md: str, grid: Grid, split: str, n: int, command: str, path: Path = RESULTS_PATH
) -> None:
    """Put the table under ``## Ablation summary`` as a sub-section for this grid and split. Only that
    sub-section is replaced when the same grid is recorded again; other content stays."""
    text = path.read_text(encoding="utf-8")
    title = f"### {grid.name} ({split} split, {n} questions)"
    block = (
        f"{title}\n\n{grid.description.strip()}\n\nCommand: {command} · commit `{git_commit()}` · "
        f"{datetime.now(UTC).date().isoformat()}\n\n{md}\n"
    )
    start = text.index(f"## {SECTION}")
    nxt = text.find("\n## ", start + 1)
    nxt = len(text) if nxt < 0 else nxt
    section = text[start:nxt]
    pattern = re.compile(
        rf"^### {re.escape(grid.name)} \({re.escape(split)} split.*?(?=^### |\Z)", re.M | re.S
    )
    if pattern.search(section):
        section = pattern.sub(lambda _: block + "\n", section)
    else:
        section = section.rstrip("\n") + "\n\n" + block + "\n"
    path.write_text(text[:start] + section + text[nxt:], encoding="utf-8")
