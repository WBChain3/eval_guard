"""Library entry-point for running benchmarks and returning structured results.

This module is designed for programmatic use inside agent loops or research
pipelines.  It has no print side-effects; callers decide how to display or
store the returned data.

All functions accept an ``OllamaClient`` instance so the caller controls model,
endpoint, and authentication.
"""

from __future__ import annotations

from eval_guard.benchmarks import (
    consistency,
    context_adherence,
    factuality,
    latency,
)
from eval_guard.ollama_client import OllamaClient
from eval_guard.results_db import init_db, write_result

# Registry of available benchmarks, keyed by the CLI-friendly name.
BENCHMARKS: dict[str, object] = {
    "factuality": factuality,
    "consistency": consistency,
    "context_adherence": context_adherence,
    "latency": latency,
}

# Thresholds below which a score is considered a regression.
# Aligned with the README "What a bad score means" table.
THRESHOLDS: dict[str, float] = {
    "factuality": 0.8,
    "consistency": 0.3,
    "context_adherence": 0.2,
    "latency": 0.3,
}


def run_benchmark(
    name: str,
    client: OllamaClient,
    model: str,
) -> dict:
    """Run a single benchmark by name.

    Args:
        name: Benchmark key (must exist in ``BENCHMARKS``).
        client: Configured Ollama client.
        model: Model tag to evaluate (e.g. ``"llama3.1:8b"``).

    Returns:
        A dict with keys ``score``, ``latency_ms``, and ``metadata``.

    Raises:
        ValueError: If *name* is not a registered benchmark.
    """
    module = BENCHMARKS.get(name)
    if module is None:
        raise ValueError(f"Unknown benchmark: {name}")
    return module.run(client, model)


def run_all(
    client: OllamaClient,
    model: str,
    benchmarks: list[str] | None = None,
    db_path: str | None = None,
    fail_below: bool = False,
) -> dict:
    """Run one or more benchmarks, optionally store results, and return a report.

    Args:
        client: Configured Ollama client.
        model: Model tag to evaluate.
        benchmarks: List of benchmark names, or ``None`` / ``["all"]`` to run
            every registered benchmark.
        db_path: If provided, results are written to this SQLite file via
            :func:`init_db` and :func:`write_result`.
        fail_below: If ``True``, include a ``failures`` list in the report for
            any score that falls below the threshold.

    Returns:
        A dict with keys:

        - ``model`` — model tag that was evaluated.
        - ``results`` — mapping ``benchmark_name -> result dict`` (score,
          latency_ms, metadata).
        - ``failures`` — list of human-readable threshold failure strings
          (only present when *fail_below* is ``True`` and at least one score
          is below threshold).
    """
    names = (
        list(BENCHMARKS.keys())
        if benchmarks is None or benchmarks == ["all"]
        else benchmarks
    )

    report: dict = {
        "model": model,
        "results": {},
    }

    conn = None
    if db_path:
        conn = init_db(db_path)

    failures = []
    for name in names:
        result = run_benchmark(name, client, model)
        report["results"][name] = result

        if conn:
            write_result(
                conn,
                model=model,
                benchmark=name,
                score=result["score"],
                latency_ms=result["latency_ms"],
                metadata=result["metadata"],
            )

        if fail_below:
            threshold = THRESHOLDS.get(name)
            if threshold is not None and result["score"] < threshold:
                failures.append(
                    f"{name} score {result['score']} < threshold {threshold}"
                )

    if conn:
        conn.close()

    if failures:
        report["failures"] = failures

    return report
