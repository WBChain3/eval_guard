from unittest.mock import MagicMock

import pytest

from eval_guard.benchmarks import latency


def test_latency_score_calculation():
    """TPS at exactly the baseline should yield score 1.0; double should still cap at 1.0."""
    client = MagicMock()
    # eval_count=10, total_duration=200_000_000 ns = 0.2s -> TPS = 50
    client.generate.return_value = {
        "eval_count": 10,
        "total_duration": 200_000_000,
    }
    result = latency.run(client, "llama3.1:8b")
    assert result["score"] == 1.0
    assert result["latency_ms"] > 0
    assert result["metadata"]["tps"] == 50.0
    assert result["metadata"]["token_count"] == 10


def test_latency_half_tps():
    """TPS at half baseline yields score 0.5."""
    client = MagicMock()
    # TPS = 25 -> score 0.5
    client.generate.return_value = {
        "eval_count": 10,
        "total_duration": 400_000_000,
    }
    result = latency.run(client, "llama3.1:8b")
    assert result["score"] == 0.5
    assert result["metadata"]["tps"] == 25.0


def test_latency_no_eval_count():
    """Missing eval_count gracefully yields zero TPS and score."""
    client = MagicMock()
    client.generate.return_value = {"total_duration": 100_000_000}
    result = latency.run(client, "llama3.1:8b")
    assert result["score"] == 0.0
    assert result["metadata"]["tps"] == 0.0
    assert result["metadata"]["token_count"] == 0


def test_latency_no_total_duration():
    """Missing total_duration gracefully yields zero TPS and score."""
    client = MagicMock()
    client.generate.return_value = {"eval_count": 10}
    result = latency.run(client, "llama3.1:8b")
    assert result["score"] == 0.0
    assert result["metadata"]["tps"] == 0.0


def test_latency_gpu_memory_none_on_windows():
    """gpu_memory_mb is None when nvidia-smi is missing, or an int when present."""
    client = MagicMock()
    client.generate.return_value = {
        "eval_count": 10,
        "total_duration": 200_000_000,
    }
    # _get_gpu_memory_mb catches FileNotFoundError gracefully.
    result = latency.run(client, "llama3.1:8b")
    gpu = result["metadata"]["gpu_memory_mb"]
    assert gpu is None or (isinstance(gpu, int) and gpu >= 0)


def test_latency_prompt_sent():
    """Verify the benchmark sends the expected short prompt."""
    client = MagicMock()
    client.generate.return_value = {
        "eval_count": 10,
        "total_duration": 200_000_000,
    }
    latency.run(client, "llama3.1:8b")
    client.generate.assert_called_once_with("llama3.1:8b", latency._prompt())
