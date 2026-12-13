"""The ``medrag`` command."""

from __future__ import annotations

import time
from typing import Annotated

import typer

from medrag import __version__
from medrag.config import load_settings
from medrag.doctor import run_checks
from medrag.llm import LLMError, build_client
from medrag.logs import configure_logging

app = typer.Typer(
    help="MedRAG: answers research questions from PubMed abstracts, with citations. "
    "Research answers, not medical advice.",
    no_args_is_help=True,
    add_completion=False,
)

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
    messages = [{"role": "system", "content": system}] if system else []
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


if __name__ == "__main__":  # pragma: no cover
    app()
