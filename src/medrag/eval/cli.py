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


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        str | None,
        typer.Option("--config", "-c", help="A file in configs/eval/ (name or path)."),
    ] = None,
    split: Annotated[
        str | None, typer.Option(help="dev | test | all (default: the config's).")
    ] = None,
    smoke: Annotated[bool, typer.Option(help="Only the small smoke subset.")] = False,
    limit: Annotated[int | None, typer.Option(help="Only the first N questions.")] = None,
    generate: Annotated[
        bool, typer.Option(help="Answer the questions (off: retrieval only).")
    ] = True,
    judge: Annotated[bool, typer.Option(help="Judge the answers.")] = True,
    record: Annotated[
        bool | None,
        typer.Option(help="Append to docs/RESULTS.md (default: yes, unless smoke/limit/partial)."),
    ] = None,
) -> None:
    """Score a configuration on the golden set: `medrag eval --config baseline_dense`."""
    if ctx.invoked_subcommand is not None:
        return
    if config is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(0)
    from medrag.eval import report
    from medrag.eval.results import append_row
    from medrag.eval.runner import EvalConfig, run

    cfg = EvalConfig.load(config)
    typer.echo(f"{cfg.name}: {cfg.description}")
    result = run(cfg, split=split, smoke=smoke, limit=limit, generate=generate, use_judge=judge)
    meta = json.loads((result.run_dir / "config.json").read_text())
    meta["run_dir"] = str(result.run_dir)
    summary = report.summarize(result.records)
    summary["complete"] = result.complete
    (result.run_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    (result.run_dir / "report.md").write_text(report.markdown(summary, result.records, meta))
    m = summary["metrics"]

    def show(key: str) -> str:
        v = m[key]
        return (
            "n/a"
            if v["n"] == 0
            else f"{v['mean']:.3f} [{v['low']:.3f}, {v['high']:.3f}] (n={v['n']})"
        )

    typer.echo(f"\nrun folder: {result.run_dir}")
    for key in (
        "recall@10",
        "ndcg@10",
        "mrr@10",
        "context_recall",
        "faithfulness",
        "citation_precision",
        "citation_recall",
        "correctness",
        "abstain_right",
        "refusal_right",
    ):
        typer.echo(f"  {key:20s} {show(key)}")
    typer.echo(f"  failures: {summary['failures']}")
    if not result.complete:
        typer.secho(
            "incomplete: some questions were not answered (daily quota?). Run the same command "
            "again later; cached answers cost nothing.",
            fg=typer.colors.YELLOW,
        )
    should_record = record if record is not None else (result.complete and not smoke and not limit)
    if should_record and generate:
        row = append_row(
            "Retrieval and answer quality (own question set)",
            "R",
            report.results_cells(summary, meta, _command_line()),
        )
        typer.echo(f"recorded as {row} in docs/RESULTS.md")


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


@app.command()
def pubmedqa(
    sample: Annotated[
        int, typer.Option(help="Questions sampled from the 500-question test split.")
    ] = 150,
    seed: int = 0,
    provider: Annotated[
        str | None, typer.Option(help="Answering provider (default: configured).")
    ] = None,
    root: Path = Path("data/pubmedqa"),
    record: Annotated[
        bool, typer.Option(help="Append a row to docs/RESULTS.md when complete.")
    ] = True,
) -> None:
    """PubMedQA yes/no/maybe accuracy of the answering model (reasoning-required setting)."""
    from medrag.eval import pubmedqa as pq
    from medrag.eval.results import append_row, fmt, git_commit
    from medrag.eval.stats import bootstrap_ci
    from medrag.llm import build_client

    settings = load_settings()
    llm = build_client(settings, provider, with_fallback=False)
    pq.download(root)
    items = pq.load_test(root, sample, seed)
    typer.echo(f"PubMedQA: {len(items)} test questions, answered by {llm.name}")
    records = pq.answer_all(items, llm)
    scores = pq.score(records)
    ci = bootstrap_ci(scores["accuracy_values"])
    out = Path("artifacts/eval/pubmedqa") / f"{llm.name.replace('/', '_')}_n{sample}_s{seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scores": scores, "records": records}, indent=2))
    typer.echo(
        f"  accuracy {ci} (n={scores['n']}), macro-F1 {scores['macro_f1']:.3f}, "
        f"predicted {scores['predicted']}, gold {scores['gold']}, skipped {scores['skipped']}"
    )
    if scores["skipped"]:
        typer.secho(
            "incomplete (daily limit): run again later; answers so far are cached.",
            fg=typer.colors.YELLOW,
        )
    elif record:
        row = append_row(
            "PubMedQA (answer accuracy)",
            "P",
            [
                llm.name,
                "reasoning required, prompt pubmedqa_v1, temperature 0",
                f"{scores['n']} of 500 (seed {seed})",
                str(ci),
                fmt(scores["macro_f1"]),
                f"{scores['invalid']}",
                git_commit(),
                _command_line(),
            ],
        )
        typer.echo(f"  recorded as {row} in docs/RESULTS.md")
