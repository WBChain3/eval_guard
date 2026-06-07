# CLI entry point. BENCHMARKS is a manual registry — if you add a new benchmark
# file, import it here and add it to the dict.
import click

from eval_guard.benchmarks import consistency, context_adherence, factuality, latency
from eval_guard.ollama_client import OllamaClient
from eval_guard.results_db import init_db, write_result

BENCHMARKS = {
    "factuality": factuality,
    "consistency": consistency,
    "context_adherence": context_adherence,
    "latency": latency,
}

# Thresholds below which the CLI exits non-zero when --fail-below is set.
# Aligned with the README "What a bad score means" table.
THRESHOLDS = {
    "factuality": 0.8,
    "consistency": 0.3,
    "context_adherence": 0.2,
    "latency": 0.3,
}


@click.command()
@click.option("--model", default="llama3.1:8b", help="Ollama model name")
@click.option(
    "--benchmark",
    # Must match keys in BENCHMARKS; Click validates early so the user gets a clean error.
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
    conn = init_db(db)

    # Keep this list in sync with the BENCHMARKS dict above.
    if benchmark == "all":
        names = ["factuality", "consistency", "context_adherence", "latency"]
    else:
        names = [benchmark]

    failures = []
    for name in names:
        module = BENCHMARKS[name]
        result = module.run(client, model)
        write_result(
            conn,
            model=model,
            benchmark=name,
            score=result["score"],
            latency_ms=result["latency_ms"],
            metadata=result["metadata"],
        )
        click.echo(
            f"[{name}] [{model}] score={result['score']} latency={result['latency_ms']:.0f}ms"
        )
        if fail_below:
            threshold = THRESHOLDS.get(name)
            if threshold is not None and result["score"] < threshold:
                failures.append(f"{name} score {result['score']} < threshold {threshold}")

    if failures:
        click.echo("Threshold failures:")
        for msg in failures:
            click.echo(f"  - {msg}")
        raise click.ClickException("One or more benchmarks fell below acceptable thresholds.")


if __name__ == "__main__":
    main()
