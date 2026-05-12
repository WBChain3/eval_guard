import click

from eval_guard.ollama_client import OllamaClient
from eval_guard.results_db import init_db, write_result
from eval_guard.benchmarks import factuality, consistency, context_adherence, latency


BENCHMARKS = {
    "factuality": factuality,
    "consistency": consistency,
    "context_adherence": context_adherence,
    "latency": latency,
}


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
def main(model: str, benchmark: str, db: str):
    client = OllamaClient()
    conn = init_db(db)

    if benchmark == "all":
        names = ["factuality", "consistency", "context_adherence", "latency"]
    else:
        names = [benchmark]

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


if __name__ == "__main__":
    main()
