"""CLI integration tests for run_eval.py using Click's test runner."""

from click.testing import CliRunner

from eval_guard.cli import main


def _fake_module(score: float):
    """Return a minimal module-like object that the benchmark registry accepts."""

    class FakeMod:
        @staticmethod
        def run(client, model):
            return {"score": score, "latency_ms": 100.0, "metadata": {}}

    return FakeMod()


def test_cli_pass_without_fail_below(monkeypatch):
    """Default mode: low scores are reported but the CLI exits 0."""
    runner = CliRunner()
    # Patch runner's BENCHMARKS to a single fake benchmark with a failing score.
    fake_mod = _fake_module(0.1)
    monkeypatch.setattr("eval_guard.runner.BENCHMARKS", {"factuality": fake_mod})
    monkeypatch.setattr("eval_guard.runner.THRESHOLDS", {"factuality": 0.8})
    result = runner.invoke(main, ["--benchmark", "factuality", "--db", ":memory:"])
    assert result.exit_code == 0
    assert "score=0.1" in result.output


def test_cli_fail_below_threshold(monkeypatch):
    """With --fail-below, a score under threshold exits non-zero."""
    runner = CliRunner()
    fake_mod = _fake_module(0.1)
    monkeypatch.setattr("eval_guard.runner.BENCHMARKS", {"factuality": fake_mod})
    monkeypatch.setattr("eval_guard.runner.THRESHOLDS", {"factuality": 0.8})
    result = runner.invoke(
        main,
        [
            "--benchmark",
            "factuality",
            "--db",
            ":memory:",
            "--fail-below",
        ],
    )
    assert result.exit_code != 0
    assert "Threshold failures:" in result.output
    assert "factuality score 0.1 < threshold 0.8" in result.output


def test_cli_fail_below_all_pass(monkeypatch):
    """With --fail-below, scores above threshold exit 0."""
    runner = CliRunner()
    fake_mod = _fake_module(1.0)
    monkeypatch.setattr("eval_guard.runner.BENCHMARKS", {"factuality": fake_mod})
    monkeypatch.setattr("eval_guard.runner.THRESHOLDS", {"factuality": 0.8})
    result = runner.invoke(
        main,
        [
            "--benchmark",
            "factuality",
            "--db",
            ":memory:",
            "--fail-below",
        ],
    )
    assert result.exit_code == 0
    assert "score=1.0" in result.output
    assert "Threshold failures" not in result.output
