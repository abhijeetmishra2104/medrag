"""The ``medrag`` command."""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from medrag import __version__
from medrag.config import load_settings
from medrag.doctor import run_checks
from medrag.eval.cli import app as eval_app
from medrag.finetune.cli import app as finetune_app
from medrag.index.chunk import ChunkConfig, build_chunks
from medrag.ingest.build import build_corpus
from medrag.ingest.download import DownloadError, PubMedDownloader
from medrag.llm import LLMError, build_client
from medrag.logs import configure_logging
from medrag.trainset.cli import app as trainset_app

if TYPE_CHECKING:
    from medrag.llm.base import Message
    from medrag.rag import RAGResult

app = typer.Typer(
    help="MedRAG: answers research questions from PubMed abstracts, with citations. "
    "Research answers, not medical advice.",
    no_args_is_help=True,
    add_completion=False,
)

app.add_typer(eval_app, name="eval")
app.add_typer(trainset_app, name="trainset")
app.add_typer(finetune_app, name="finetune")

_COLORS = {"ok": typer.colors.GREEN, "warn": typer.colors.YELLOW, "fail": typer.colors.RED}


@app.callback()
def _main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug logs.")] = False,
) -> None:
    settings = load_settings()
    configure_logging("DEBUG" if verbose else settings.log_level, settings.log_json)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def doctor(
    offline: Annotated[bool, typer.Option(help="Skip checks that call a hosted provider.")] = False,
) -> None:
    """Check Python, configuration, API keys, Ollama (when used), free disk and RAM."""
    checks = run_checks(load_settings(), online=not offline)
    width = max(len(c.name) for c in checks)
    for c in checks:
        mark = typer.style(f"{c.status.upper():4}", fg=_COLORS[c.status], bold=True)
        typer.echo(f"{mark}  {c.name:<{width}}  {c.detail}")
    failed = [c for c in checks if c.status == "fail"]
    if failed:
        raise typer.Exit(code=1)


@app.command()
def llm(
    prompt: Annotated[str, typer.Argument(help="The prompt to send.")],
    provider: Annotated[
        str | None, typer.Option(help="Override the configured provider, e.g. ollama.")
    ] = None,
    system: Annotated[str | None, typer.Option(help="Optional system message.")] = None,
    stream: Annotated[bool, typer.Option(help="Print the reply as it arrives.")] = False,
    cache: Annotated[bool, typer.Option(help="Use the disk cache.")] = True,
) -> None:
    """Send one prompt through the LLM client and print the reply."""
    settings = load_settings()
    try:
        client = build_client(settings, provider)
    except LLMError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    messages: list[Message] = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})

    start = time.perf_counter()
    try:
        if stream:
            for piece in client.stream(messages, use_cache=cache):
                typer.echo(piece, nl=False)
            typer.echo()
            source = client.name
        else:
            response = client.generate(messages, use_cache=cache)
            typer.echo(response.text)
            source = f"{response.provider}/{response.model}"
    except LLMError as exc:
        typer.secho(f"LLM call failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    elapsed = time.perf_counter() - start

    stats = client.cache.stats if client.cache else None
    cache_info = f"cache hits={stats.hits} misses={stats.misses}" if stats else "cache off"
    typer.secho(
        f"[{source}] {elapsed:.2f}s  {cache_info}  network_calls={client.total_network_calls}",
        fg=typer.colors.BRIGHT_BLACK,
        err=True,
    )


def _peak_memory_mb() -> float:
    """Largest resident memory of this process so far (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


@app.command()
def ingest(
    limit: Annotated[
        int | None, typer.Option(min=1, help="Stop after this many documents (default: all).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Output folder (default: <data_dir>/corpus).")
    ] = None,
    force: Annotated[bool, typer.Option(help="Rebuild even if the corpus is up to date.")] = False,
) -> None:
    """Download PubMed baseline files and build the cleaned, deduplicated parquet corpus."""
    settings = load_settings()
    out_dir = out or settings.data_dir / "corpus"
    downloader = PubMedDownloader(
        settings.ingest.base_url,
        settings.data_dir / "pubmed" / "baseline",
        requests_per_minute=settings.ingest.requests_per_minute,
    )
    try:
        result = build_corpus(settings.ingest, out_dir, downloader, limit=limit, force=force)
    except DownloadError as exc:
        typer.secho(f"Download failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    manifest = result.manifest
    if result.up_to_date:
        typer.echo(f"Corpus in {out_dir} is up to date ({manifest['documents']:,} documents).")
    else:
        typer.echo(f"Wrote {manifest['documents']:,} documents to {out_dir}")
        counts = manifest["counts"]
        assert isinstance(counts, dict)
        width = max(len(k) for k in counts)
        for key, value in counts.items():
            typer.echo(f"  {key:<{width}}  {value:>9,}")
    typer.secho(
        f"[{result.seconds:.1f}s  peak memory {_peak_memory_mb():.0f} MB]",
        fg=typer.colors.BRIGHT_BLACK,
        err=True,
    )


@app.command()
def chunk(
    corpus: Annotated[
        Path | None, typer.Option(help="Corpus folder (default: <data_dir>/corpus).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Output folder (default: index.chunks_dir).")
    ] = None,
    force: Annotated[bool, typer.Option(help="Rebuild even if the chunks are up to date.")] = False,
) -> None:
    """Split the corpus into chunks that fit the embedding model (parquet shards + manifest)."""
    settings = load_settings()
    s = settings.index
    corpus_dir = corpus or settings.data_dir / "corpus"
    out_dir = out or s.chunks_dir
    cfg = ChunkConfig(s.max_tokens, s.overlap_sentences, s.chunk_shard_rows)
    try:
        result = build_chunks(corpus_dir, out_dir, cfg, force=force)
    except FileNotFoundError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    m = result.manifest
    state = "up to date" if result.up_to_date else "written"
    typer.echo(
        f"Chunks in {out_dir} {state}: {m['documents']:,} documents -> {m['chunks']:,} chunks "
        f"({m['split_documents']:,} documents split, {m['over_budget_chunks']:,} over the window)"
    )
    typer.secho(
        f"[{result.seconds:.1f}s  peak memory {_peak_memory_mb():.0f} MB]",
        fg=typer.colors.BRIGHT_BLACK,
        err=True,
    )


@app.command()
def embed(
    limit: Annotated[
        int | None, typer.Option(min=1, help="Embed only the first N chunks (a local sample).")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Output folder (default: <vectors_dir>/<model name>).")
    ] = None,
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda.")] = None,
) -> None:
    """Embed the chunks into vector shards. Resumable; the full corpus belongs on a GPU (Kaggle)."""
    from medrag.index.embed import Embedder, embed_chunks, model_slug

    s = load_settings().index
    out_dir = out or s.vectors_dir / model_slug(s.embed_model)
    embedder = Embedder(s.embed_model, device or s.device, s.query_prefix, s.max_tokens)
    result = embed_chunks(s.chunks_dir, out_dir, embedder, s.embed_batch_size, limit)
    m = result.manifest
    typer.echo(
        f"{m['vectors']:,} of {m['chunks_total']:,} chunks have vectors in {out_dir} "
        f"(embedded now: {result.embedded:,} on {embedder.device})"
    )
    typer.secho(
        f"[{result.seconds:.1f}s  peak memory {_peak_memory_mb():.0f} MB]",
        fg=typer.colors.BRIGHT_BLACK,
        err=True,
    )


@app.command()
def index(
    vectors: Annotated[
        Path | None, typer.Option(help="Vector folder (default: <vectors_dir>/<model name>).")
    ] = None,
    recreate: Annotated[
        bool, typer.Option(help="Drop and rebuild an existing collection.")
    ] = False,
) -> None:
    """Load chunks and their vectors into the Qdrant collection and build the HNSW graph."""
    from medrag.index.embed import model_slug
    from medrag.index.store import IndexConfig, connect, describe, load

    s = load_settings().index
    vec_dir = vectors or s.vectors_dir / model_slug(s.embed_model)
    client = connect(s.qdrant_url)
    cfg = IndexConfig(
        s.collection,
        hnsw_m=s.hnsw_m,
        hnsw_ef_construct=s.hnsw_ef_construct,
        quantization=s.quantization,
    )
    try:
        result = load(client, cfg, s.chunks_dir, vec_dir, recreate=recreate)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Indexed {result.points:,} chunks into {s.collection!r}: upload {result.upload_seconds:.1f}s, "
        f"graph {result.index_seconds:.1f}s"
    )
    typer.echo("  " + "  ".join(f"{k}={v}" for k, v in describe(client, s.collection).items()))


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="A research question or keywords.")],
    k: Annotated[int, typer.Option("--k", min=1, max=100, help="How many chunks to return.")] = 10,
    year_min: Annotated[int | None, typer.Option(help="Only papers from this year on.")] = None,
    year_max: Annotated[int | None, typer.Option(help="Only papers up to this year.")] = None,
    pub_type: Annotated[
        list[str] | None,
        typer.Option(
            "--type", help='Publication type, e.g. "Randomized Controlled Trial". Repeatable.'
        ),
    ] = None,
    device: Annotated[
        str | None, typer.Option(help="Query encoder device: cpu, mps or cuda.")
    ] = None,
    retriever_kind: Annotated[
        str | None,
        typer.Option("--retriever", help="dense, bm25 or hybrid (default: retrieval.kind)."),
    ] = None,
) -> None:
    """Search the chunks (dense, BM25 or hybrid). Research papers, not medical advice."""
    from medrag.index.hybrid import build_retriever
    from medrag.index.retriever import SearchFilter

    settings = load_settings()
    if retriever_kind:
        settings.retrieval.kind = retriever_kind  # type: ignore[assignment]
    retriever = build_retriever(settings, device)
    flt = SearchFilter(year_min, year_max, tuple(pub_type or ()))
    start = time.perf_counter()
    hits = retriever.search(query, k, flt)
    elapsed = time.perf_counter() - start
    for rank, h in enumerate(hits, 1):
        m = h.metadata
        types = ", ".join(t for t in m.get("publication_types", []) if t != "Journal Article")
        typer.secho(
            f"{rank:>2}. {h.score:.3f}  PMID {h.pmid}  ({m.get('year')}, {m.get('journal')})",
            bold=True,
        )
        typer.echo(f"    {h.title}")
        if types:
            typer.echo(f"    [{types}]")
        snippet = h.text[:220].replace("\n", " ")
        typer.echo(f"    {snippet}{'...' if len(h.text) > 220 else ''}")
    if not hits:
        typer.echo("No results.")
    typer.secho(
        f"[{len(hits)} results in {elapsed * 1000:.0f} ms, {settings.retrieval.kind}, "
        "query encoding included]",
        fg=typer.colors.BRIGHT_BLACK,
        err=True,
    )


@app.command("bm25-index")
def bm25_index(
    variant: Annotated[
        list[str] | None,
        typer.Option(
            help="Tokenizer variant(s): plain, stem, bio_nostem, bio (default: configured)."
        ),
    ] = None,
    force: Annotated[bool, typer.Option(help="Rebuild even if the index exists.")] = False,
) -> None:
    """Build the BM25 keyword index over the chunks (one folder per tokenizer variant)."""
    from medrag.index.sparse import build_chunk_index

    settings = load_settings()
    s = settings.retrieval.sparse
    for v in variant or [s.variant]:
        out = s.index_dir / v
        if (out / "meta.json").exists() and not force:
            typer.echo(f"{out}: exists (use --force to rebuild)")
            continue
        typer.echo(f"Building BM25 index '{v}' from {settings.index.chunks_dir} ...")
        meta = build_chunk_index(settings.index.chunks_dir, out, v)  # type: ignore[arg-type]
        typer.echo(
            f"{out}: {meta['n_docs']:,} chunks, {meta['n_terms']:,} terms, "
            f"{meta['n_postings']:,} postings, avg {meta['avg_len']:.1f} terms, "
            f"{meta['build_seconds']} s, peak {_peak_memory_mb():.0f} MB"
        )


DISCLAIMER = "Research summary from published abstracts, not medical advice."


def _print_result(result: RAGResult, show_context: bool) -> None:
    status_colour = {
        "answered": None,
        "insufficient_evidence": typer.colors.YELLOW,
        "personal_advice": typer.colors.YELLOW,
        "refused_scope": typer.colors.YELLOW,
        "error": typer.colors.RED,
    }[result.status]
    typer.secho(result.answer or "(no answer)", fg=status_colour)
    if result.abstain_reason:
        typer.secho(f"Reason: {result.abstain_reason}", fg=typer.colors.BRIGHT_BLACK)

    cited = {c.number for c in result.citations}
    shown = [p for p in result.passages if show_context or p.number in cited]
    if shown:
        typer.echo()
        typer.secho("Sources" if not show_context else "Passages given to the model", bold=True)
        for p in shown:
            mark = "" if p.number in cited or not show_context else "  (not cited)"
            types = f", {', '.join(p.study_types)}" if p.study_types else ""
            typer.echo(f" [{p.number}] {p.title}")
            typer.secho(
                f"     {p.journal or 'journal unknown'}, {p.year or 'year unknown'}{types}. "
                f"PMID {p.pmid}  {p.url}  score {p.score:.3f}{mark}",
                fg=typer.colors.BRIGHT_BLACK,
            )
    if result.check is not None and result.status == "answered":
        typer.echo()
        if result.check.ok:
            typer.secho(
                f"Citations checked: {len(result.citations)} valid, every one matches a passage.",
                fg=typer.colors.GREEN,
            )
    for issue in result.issues:
        typer.secho(f"Check failed: {issue}", fg=typer.colors.RED)


def _print_footer(result: RAGResult, load_s: float) -> None:
    t = result.timings_ms
    stages = "  ".join(
        f"{name} {t[name]:,.0f} ms" for name in ("retrieve", "select", "generate") if name in t
    )
    u = result.usage
    tokens = ""
    if u:
        tokens = (
            f"  tokens {u.get('prompt_tokens', 0):,} in / {u.get('completion_tokens', 0):,} out"
        )
        if "reasoning_tokens" in u:
            tokens += f" ({u['reasoning_tokens']:,} reasoning)"
    model = result.model or "no model call"
    cache = "  cache hit" if result.cached else ""
    typer.secho(
        f"[{model}  prompt {result.prompt_id}  {stages}  total {t.get('total', 0):,.0f} ms"
        f"{tokens}{cache}  load {load_s:.1f} s  run {result.run_id}]",
        fg=typer.colors.BRIGHT_BLACK,
        err=True,
    )
    typer.secho(DISCLAIMER, fg=typer.colors.BRIGHT_BLACK, err=True)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="A research question.")],
    passages: Annotated[
        int | None, typer.Option("--passages", min=1, max=20, help="Papers given to the model.")
    ] = None,
    prompt: Annotated[
        str | None, typer.Option(help="Prompt template id, e.g. answer_v2_question_first.")
    ] = None,
    provider: Annotated[
        str | None, typer.Option(help="Override the configured LLM provider, e.g. gemini.")
    ] = None,
    year_min: Annotated[int | None, typer.Option(help="Only papers from this year on.")] = None,
    year_max: Annotated[int | None, typer.Option(help="Only papers up to this year.")] = None,
    pub_type: Annotated[
        list[str] | None,
        typer.Option("--type", help='Publication type, e.g. "Meta-Analysis". Repeatable.'),
    ] = None,
    show_context: Annotated[
        bool, typer.Option(help="List every passage given to the model, not only the cited ones.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the trace record as JSON.")
    ] = False,
    cache: Annotated[bool, typer.Option(help="Use the LLM disk cache.")] = True,
    device: Annotated[
        str | None, typer.Option(help="Query encoder device: cpu, mps or cuda.")
    ] = None,
) -> None:
    """Answer a research question from PubMed abstracts, citing the papers. Not medical advice."""
    import json
    from dataclasses import replace

    from medrag.index.retriever import SearchFilter
    from medrag.rag import RAGConfig, build_pipeline

    settings = load_settings()
    config = RAGConfig.from_settings(settings)
    if passages is not None:
        config = replace(config, max_passages=passages)
    start = time.perf_counter()
    try:
        pipeline = build_pipeline(
            settings, provider=provider, prompt=prompt, device=device, config=config
        )
    except (LLMError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    load_s = time.perf_counter() - start

    flt = SearchFilter(year_min, year_max, tuple(pub_type or ()))
    result = pipeline.answer(question, flt, use_cache=cache)
    if as_json:
        typer.echo(json.dumps(result.to_trace(pipeline.config), indent=2, ensure_ascii=False))
    else:
        _print_result(result, show_context)
    _print_footer(result, load_s)
    if result.status == "error":
        raise typer.Exit(code=1)


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
    workers: Annotated[int, typer.Option(help="Processes; each loads its own models.")] = 1,
) -> None:
    """Run the HTTP service: /ask (streamed), /search, /healthz, /metrics and the demo page."""
    try:
        import uvicorn
    except ImportError as exc:
        typer.secho("Install the serve extra: uv sync --extra serve", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    uvicorn.run("medrag.serve.app:create_app", factory=True, host=host, port=port, workers=workers)


if __name__ == "__main__":  # pragma: no cover
    app()
