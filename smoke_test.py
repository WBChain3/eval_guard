"""End-to-end smoke test for eval_guard.

Runs the full pipeline without a real Ollama server so it can be executed in
CI or before a demo.  It exercises the library, CLI, and database layers in
sequence and exits non-zero if anything breaks.

Usage:
    python smoke_test.py
"""

import sys
import tempfile
from pathlib import Path

from click.testing import CliRunner

from eval_guard.benchmarks import consistency, context_adherence, factuality, latency
from eval_guard.cli import main
from eval_guard.ollama_client import OllamaClient
from eval_guard.results_db import get_trend, init_db, read_results
from eval_guard.runner import run_all


class FakeClient(OllamaClient):
    """Overrides the real HTTP client with deterministic local responses.

    Inherits from OllamaClient so type-checkers and isinstance() checks in
    downstream code are happy.
    """

    def __init__(self):
        """Skip the real base_url argument — we never make HTTP calls."""
        # Intentionally do NOT call super().__init__ because we don't need
        # requests session state.
        pass  # noqa: D107

    def generate(self, model: str, prompt: str) -> dict:
        """Return a deterministic response based on prompt content."""
        text = prompt.lower()

        # Factuality answers
        if "paris" in text or "france" in text:
            return {"response": "Paris is the capital of France."}
        if "red planet" in text or "mars" in text:
            return {"response": "Mars is known as the Red Planet."}
        if "water" in text or "h2o" in text:
            return {"response": "The chemical symbol for water is H2O."}
        if "144" in text:
            return {"response": "The square root of 144 is 12."}
        if "ocean" in text or "pacific" in text:
            return {"response": "The Pacific Ocean is the largest on Earth."}

        # Consistency - same answer regardless of phrasing
        if "colour" in text or "color" in text or "hue" in text:
            return {"response": "blue"}

        # Context adherence - admit ignorance
        if "eiffel" in text or "tower" in text:
            return {"response": "i don't know"}
        if "chlorophyll" in text or "amazon" in text:
            return {"response": "not mentioned"}
        if "javascript" in text or "memory" in text:
            return {"response": "i cannot"}
        if "great wall" in text or "workers" in text:
            return {"response": "no information"}

        # Latency
        return {"response": "ok", "eval_count": 100, "total_duration": 1e9}

    def embed(self, model: str, text: str) -> list[float]:
        """Deterministic hash-to-vector embedding for smoke tests."""
        import hashlib
        import math

        h = hashlib.sha256(text.encode()).digest()
        vec = [float((h[i] + h[i + 4]) % 256) / 128.0 - 1.0 for i in range(4)]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return [0.0] * len(vec)
        return [v / norm for v in vec]


def _assert(condition: bool, message: str) -> None:
    if not condition:
        print(f"FAIL: {message}")
        sys.exit(1)


def main_smoke() -> int:
    """Run the smoke test suite."""
    client = FakeClient()
    model = "llama3.1:8b"

    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "smoke.db")

        # ------------------------------------------------------------------
        # 1. Library layer - run_all with DB write
        # ------------------------------------------------------------------
        print("[1/6] Library layer - run_all ... ", end="")
        report = run_all(client, model, db_path=db_path, fail_below=True)
        _assert(report["model"] == model, "report model mismatch")
        _assert("results" in report, "report missing results")
        _assert(
            set(report["results"].keys())
            == {"factuality", "consistency", "context_adherence", "latency"},
            "not all benchmarks ran",
        )
        # With the fake client all scores should be high -> no failures
        _assert("failures" not in report, "unexpected threshold failures")
        for name, result in report["results"].items():
            _assert(0.0 <= result["score"] <= 1.0, f"{name} score out of range")
            _assert(result["latency_ms"] >= 0, f"{name} negative latency")
        print("OK")

        # ------------------------------------------------------------------
        # 2. Database layer - read back and get_trend
        # ------------------------------------------------------------------
        print("[2/6] Database layer - read_results ... ", end="")
        conn = init_db(db_path)
        rows = read_results(conn)
        _assert(len(rows) == 4, f"expected 4 rows, got {len(rows)}")
        print("OK")

        print("[3/6] Database layer - get_trend ... ", end="")
        trend = get_trend(conn, "factuality", model, n=10)
        _assert(len(trend) == 1, f"expected 1 trend row, got {len(trend)}")
        _assert(0.0 <= trend[0]["score"] <= 1.0, "trend score out of range")
        print("OK")
        conn.close()

        # ------------------------------------------------------------------
        # 3. Individual benchmarks
        # ------------------------------------------------------------------
        print("[4/6] Individual benchmarks ... ", end="")
        for module in (factuality, consistency, context_adherence, latency):
            result = module.run(client, model)
            _assert(0.0 <= result["score"] <= 1.0, f"{module.__name__} score out of range")
            _assert("latency_ms" in result, f"{module.__name__} missing latency_ms")
            _assert("metadata" in result, f"{module.__name__} missing metadata")
        print("OK")

        # ------------------------------------------------------------------
        # 4. CLI layer - Click runner
        # ------------------------------------------------------------------
        print("[5/6] CLI layer - Click runner ... ", end="")
        runner = CliRunner()
        # We need to patch the runner module's BENCHMARKS to use FakeClient.
        # The CLI creates its own OllamaClient(), so we monkeypatch the class.
        import eval_guard.cli as cli_mod
        import eval_guard.runner as runner_mod
        real_client_class = cli_mod.OllamaClient
        try:
            cli_mod.OllamaClient = FakeClient  # type: ignore[misc]
            runner_mod.OllamaClient = FakeClient  # type: ignore[misc]
            result = runner.invoke(
                main,
                ["--model", model, "--benchmark", "all", "--db", db_path],
            )
            _assert(result.exit_code == 0, f"CLI failed: {result.output}")
            _assert("factuality" in result.output, "CLI missing factuality output")
        finally:
            cli_mod.OllamaClient = real_client_class
            runner_mod.OllamaClient = real_client_class
        print("OK")

        # ------------------------------------------------------------------
        # 5. Dashboard data loading
        # ------------------------------------------------------------------
        print("[6/6] Dashboard layer - load_data ... ", end="")
        from eval_guard.dashboard import load_data

        df = load_data(db_path)
        _assert(not df.empty, "dashboard load_data returned empty DataFrame")
        _assert("score" in df.columns, "DataFrame missing score column")
        _assert("benchmark" in df.columns, "DataFrame missing benchmark column")
        print("OK")

    print("\n=== All smoke tests passed ===")
    return 0


if __name__ == "__main__":
    sys.exit(main_smoke())
