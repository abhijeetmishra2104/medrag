"""``medrag trainset``: build the fine-tuning data step by step. Each step reads the previous step's file."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer

from medrag.config import load_settings

app = typer.Typer(
    help="Build training data: held-out set, passage sample, filters, negatives, splits."
)

OUT = Path("data/trainset")
EVAL = Path("eval")


def _held_out_path() -> Path:
    return OUT / "held_out.json"


@app.command("held-out")
def held_out(
    near_dup: Annotated[float, typer.Option(help="MinHash Jaccard for near-duplicates.")] = 0.5,
) -> None:
    """Every evaluation paper and question that must stay out of training data."""
    from medrag.trainset.leakage import build_held_out

    s = load_settings()
    t0 = time.time()
    held = build_held_out(
        s.data_dir / "corpus",
        EVAL / "golden" / "golden_v1.jsonl",
        [EVAL / "golden" / "qrels_v1.jsonl", EVAL / "filters" / "qrels_filters_v1.jsonl"],
        EVAL / "filters" / "filter_questions_v1.jsonl",
        s.data_dir / "beir",
        s.data_dir / "pubmedqa",
        near_dup,
    )
    held.save(_held_out_path())
    typer.echo(json.dumps(held.counts, indent=1))
    typer.echo(
        f"{len(held.pmids):,} held-out PMIDs -> {_held_out_path()} ({time.time() - t0:.0f} s)"
    )


@app.command()
def sample(
    n: Annotated[int, typer.Option(help="Passages to sample (one per paper).")] = 24_000,
    topics: Annotated[int, typer.Option(help="k-means topics.")] = 24,
    floor: Annotated[int, typer.Option(help="Minimum passages per stratum.")] = 2,
    seed: int = 0,
) -> None:
    """Stratified passage sample -> data/trainset/passages.parquet (+ sample_report.json)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from medrag.trainset.generate import EXAMPLE_PMIDS
    from medrag.trainset.leakage import HeldOut
    from medrag.trainset.sample import sample_passages

    s = load_settings()
    held = HeldOut.load(_held_out_path())
    t0 = time.time()
    res = sample_passages(
        s.data_dir / "chunks",
        s.data_dir / "vectors" / "bge-base-en-v1.5",
        set(held.pmids),
        n,
        k_topics=topics,
        floor=floor,
        seed=seed,
        exclude=EXAMPLE_PMIDS,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(res.rows), OUT / "passages.parquet", compression="zstd")
    res.report["seconds"] = round(time.time() - t0, 1)
    (OUT / "sample_report.json").write_text(json.dumps(res.report, indent=1))
    typer.echo(json.dumps({k: v for k, v in res.report.items() if "share" not in k}, indent=1))
