"""``medrag eval``: score a pipeline configuration, public benchmarks, and the human review tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from medrag.config import load_settings

app = typer.Typer(
    help="Evaluate the system: golden-set runs, public benchmarks, human review and judge agreement.",
    no_args_is_help=False,
    invoke_without_command=True,
)


def _command_line() -> str:
    args = " ".join(sys.argv[1:])
    return f"`uv run medrag {args}`"


@app.command()
def beir(
    datasets: Annotated[list[str], typer.Argument(help="nfcorpus, scifact, trec-covid")],
    root: Annotated[Path, typer.Option(help="Where the datasets are stored.")] = Path("data/beir"),
    device: Annotated[str | None, typer.Option(help="cpu | mps | cuda for encoding.")] = None,
    batch_size: int = 32,
    record: Annotated[bool, typer.Option(help="Append rows to docs/RESULTS.md.")] = True,
) -> None:
    """Dense retrieval on BEIR benchmarks with the configured embedding model (exact search)."""
    from medrag.eval import beir as b
    from medrag.eval.results import append_row, fmt, git_commit
    from medrag.index.embed import Embedder, model_slug

    settings = load_settings()
    s = settings.index
    encoder = Embedder(s.embed_model, device or s.device, s.query_prefix, s.max_tokens)
    for name in datasets:
        if name not in b.DATASETS:
            raise typer.BadParameter(f"unknown dataset {name!r}; choose from {b.DATASETS}")
        folder = b.download(name, root)
        data = b.load(folder)
        cache = root / "vectors" / model_slug(s.embed_model) / f"{name}.npy"
        typer.echo(f"{name}: {len(data.doc_ids):,} documents, {len(data.queries)} test queries")
        vecs = b.doc_vectors(data, encoder, cache, batch_size)
        scores = b.evaluate(data, encoder, vecs)
        out = Path("artifacts/eval/beir") / model_slug(s.embed_model) / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(scores, indent=2))
        typer.echo(
            f"  nDCG@10 {scores['ndcg@10']:.4f}  recall@10 {scores['recall@10']:.4f}  "
            f"recall@100 {scores['recall@100']:.4f}  MRR@10 {scores['mrr@10']:.4f}"
        )
        if record:
            row = append_row(
                "Public benchmarks (retriever only)",
                "B",
                [
                    f"{s.embed_model} (dense, exact)",
                    name,
                    str(int(scores["queries"])),
                    f"{int(scores['docs']):,}",
                    fmt(scores["ndcg@10"]),
                    fmt(scores["recall@10"]),
                    fmt(scores["recall@100"]),
                    fmt(scores["mrr@10"]),
                    git_commit(),
                    _command_line(),
                ],
            )
            typer.echo(f"  recorded as {row} in docs/RESULTS.md")
