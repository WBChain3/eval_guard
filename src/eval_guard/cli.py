"""Thin CLI wrapper around :mod:`eval_guard.runner`.

Keeps the same command-line interface for backward compatibility while
moving all orchestration logic into the library layer.
"""

import click

from eval_guard.ollama_client import OllamaClient
from eval_guard.runner import run_all


@click.command()
@click.option("--model", default="llama3.1:8b", help="Ollama model name")
@click.option(
    "--benchmark",
    default="factuality",
    type=click.Choice(
        ["factuality", "consistency", "context_adherence", "latency", "all"],
        case_sensitive=False,
    ),
    help="Benchmark to run",
)
@click.option("--db", default="eval_guard.db", help="SQLite database path")
@click.option(
    "--fail-below",
    is_flag=True,
    default=False,
    help="Exit non-zero if any benchmark score falls below the README threshold.",
)
def main(model: str, benchmark: str, db: str, fail_below: bool):
    """Run benchmarks, store results, and optionally fail on low scores."""
    client = OllamaClient()

    benchmarks = [benchmark] if benchmark != "all" else None
    report = run_all(
        client,
        model,
        benchmarks=benchmarks,
        db_path=db,
        fail_below=fail_below,
    )

    for name, result in report["results"].items():
        click.echo(
            f"[{name}] [{model}] score={result['score']} "
            f"latency={result['latency_ms']:.0f}ms"
        )

    if "failures" in report:
        click.echo("Threshold failures:")
        for msg in report["failures"]:
            click.echo(f"  - {msg}")
        raise click.ClickException(
            "One or more benchmarks fell below acceptable thresholds."
        )


if __name__ == "__main__":
    main()
