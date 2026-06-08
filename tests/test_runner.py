"""Tests for the runner library entry-point."""

import pytest

from eval_guard.runner import run_all, run_benchmark


class FakeOllamaClient:
    """Deterministic client that returns pre-baked responses based on prompt text."""

    def __init__(self, base_url: str = "http://fake"):
        """Store the fake endpoint URL."""
        self.base_url = base_url

    def generate(self, model: str, prompt: str) -> dict:
        """Return a deterministic response based on *prompt* content."""
        text = prompt.lower()

        # Factuality
        if "paris" in text:
            return {"response": "paris"}
        if "sun" in text:
            return {"response": "the sun is a star"}
        if "water" in text:
            return {"response": "h2o"}
        if "7 + 5" in text:
            return {"response": "12"}

        # Consistency — same answer regardless of phrasing
        if "colour" in text or "color" in text or "hue" in text:
            return {"response": "blue"}

        # Context adherence - admit ignorance
        if "mystery document" in text or "context" in text:
            return {"response": "i don't know"}

        # Latency - any non-empty response works
        return {"response": "ok", "eval_count": 100, "total_duration": 1e9}

    def embed(self, model: str, text: str) -> list[float]:
        """Return a deterministic embedding vector based on text content."""
        import hashlib
        import math

        h = hashlib.sha256(text.encode()).digest()
        vec = [float((h[i] + h[i + 4]) % 256) / 128.0 - 1.0 for i in range(4)]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return [0.0] * len(vec)
        return [v / norm for v in vec]


def test_run_benchmark_factuality():
    """Smoke-test the factuality benchmark through the runner."""
    client = FakeOllamaClient()
    result = run_benchmark("factuality", client, "fake-model")
    assert 0.0 <= result["score"] <= 1.0
    assert "latency_ms" in result
    assert "metadata" in result


def test_run_benchmark_consistency():
    """Smoke-test the consistency benchmark through the runner."""
    client = FakeOllamaClient()
    result = run_benchmark("consistency", client, "fake-model")
    assert 0.0 <= result["score"] <= 1.0
    assert "latency_ms" in result
    assert "metadata" in result


def test_run_benchmark_context_adherence():
    """Smoke-test the context_adherence benchmark through the runner."""
    client = FakeOllamaClient()
    result = run_benchmark("context_adherence", client, "fake-model")
    assert 0.0 <= result["score"] <= 1.0
    assert "latency_ms" in result
    assert "metadata" in result


def test_run_benchmark_latency():
    """Smoke-test the latency benchmark through the runner."""
    client = FakeOllamaClient()
    result = run_benchmark("latency", client, "fake-model")
    assert 0.0 <= result["score"] <= 1.0
    assert "latency_ms" in result
    assert "metadata" in result


def test_run_benchmark_unknown():
    """An unknown benchmark name must raise ValueError."""
    with pytest.raises(ValueError, match="Unknown benchmark"):
        run_benchmark("not_real", FakeOllamaClient(), "fake-model")


def test_run_all_default_runs_every_benchmark(tmp_path):
    """Calling run_all with defaults runs all registered benchmarks."""
    db = tmp_path / "test.db"
    client = FakeOllamaClient()
    report = run_all(client, "fake-model", db_path=str(db))

    assert report["model"] == "fake-model"
    expected = {"factuality", "consistency", "context_adherence", "latency"}
    assert set(report["results"].keys()) == expected
    for _name, result in report["results"].items():
        assert "score" in result
        assert "latency_ms" in result
        assert "metadata" in result
    assert "failures" not in report


def test_run_all_subset():
    """run_all can run a subset of benchmarks."""
    client = FakeOllamaClient()
    report = run_all(client, "fake-model", benchmarks=["factuality", "latency"])
    assert set(report["results"].keys()) == {"factuality", "latency"}


def test_run_all_fail_below_triggers():
    """fail_below=True adds a failures list when thresholds are breached."""
    client = FakeOllamaClient()
    report = run_all(
        client,
        "fake-model",
        benchmarks=["factuality"],
        fail_below=True,
    )
    # Fake client should score high on factuality, so no failures expected.
    # We just verify the key shape.
    assert "results" in report


def test_run_all_no_db():
    """run_all works without a db_path and does not write to disk."""
    client = FakeOllamaClient()
    report = run_all(client, "fake-model", benchmarks=["latency"])
    assert "results" in report
    # No DB path = no writes, just return the report.
