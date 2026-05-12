import click

from eval_guard.ollama_client import OllamaClient
from eval_guard.results_db import init_db, write_result
from eval_guard.benchmarks import factuality


@click.command()
@click.option("--model", default="llama3.1:8b", help="Ollama model name")
@click.option(
    "--benchmark",
    default="factuality",
    type=click.Choice(["factuality"], case_sensitive=False),
    help="Benchmark to run",
)
@click.option("--db", default="eval_guard.db", help="SQLite database path")
def main(model: str, benchmark: str, db: str):
    client = OllamaClient()
    conn = init_db(db)

    if benchmark == "factuality":
        result = factuality.run(client, model)

    write_result(
        conn,
        model=model,
        benchmark=benchmark,
        score=result["score"],
        latency_ms=result["latency_ms"],
        metadata=result["metadata"],
    )

    click.echo(
        f"[{benchmark}] [{model}] score={result['score']} latency={result['latency_ms']:.0f}ms"
    )


if __name__ == "__main__":
    main()
