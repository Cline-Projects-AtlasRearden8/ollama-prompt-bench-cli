"""Command-line interface for ollama-prompt-bench."""

from __future__ import annotations

from pathlib import Path

import typer

from .bench import run_benchmark
from .reports import format_json, format_text

app = typer.Typer(
    add_completion=False,
    help="Benchmark prompt templates against local Ollama or OpenAI-compatible LLM endpoints.",
)


@app.command()
def bench(
    prompts: Path = typer.Option(
        ..., "--prompts", "-p", help="JSONL prompts file (one JSON object per line)"
    ),
    endpoint: str = typer.Option(
        ..., "--endpoint", "-e", help="Base URL of the LLM endpoint"
    ),
    provider: str = typer.Option(
        "ollama", "--provider", help="ollama or openai"
    ),
    model: str = typer.Option("llama3", "--model", "-m", help="Model name"),
    runs: int = typer.Option(3, "--runs", "-n", help="Runs per prompt"),
    timeout: float = typer.Option(120.0, "--timeout", help="Request timeout in seconds"),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="Write JSON report to this file"
    ),
    fmt: str = typer.Option("text", "--format", help="text or json"),
) -> None:
    """Run a benchmark and print a latency / JSON-validity / token-speed report."""
    if not prompts.exists():
        typer.secho(f"prompts file not found: {prompts}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    if provider.lower() not in {"ollama", "openai"}:
        typer.secho(f"unknown provider: {provider!r}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    if fmt.lower() not in {"text", "json"}:
        typer.secho(f"unknown format: {fmt!r}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    outcome = run_benchmark(
        str(prompts), endpoint, provider, model, runs=runs, timeout=timeout
    )

    text = format_json(outcome) if fmt.lower() == "json" else format_text(outcome)
    typer.echo(text)

    if out:
        out.write_text(text + "\n", encoding="utf-8")
        typer.secho(f"report written to {out}", fg=typer.colors.GREEN)

    total_errors = sum(p.errors for p in outcome.prompts)
    raise typer.Exit(code=1 if total_errors else 0)


@app.command()
def version() -> None:
    """Print the installed version."""
    from . import __version__

    typer.echo(f"ollama-prompt-bench {__version__}")