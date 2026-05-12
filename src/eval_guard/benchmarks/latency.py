"""
latency.py — Measures response speed and GPU memory usage.

These are infrastructure health metrics, not quality metrics.
- score = tokens per second, normalized against a baseline of 50 TPS
- latency_ms = approximate time to first token (evaluated from Ollama's
  eval_duration, which is the time spent generating tokens)
- metadata includes raw TPS, token count, and GPU memory in MB from nvidia-smi

TPS is derived from eval_count / (total_duration / 1e9). This is an
approximation since Ollama's non-streaming /api/generate returns only the
aggregate total_duration, which includes prompt processing and network overhead.
"""

import subprocess
import time

# Baseline TPS for score normalization.
# A model running at 50 tokens/second or faster gets a score of 1.0.
# Change this constant to adjust the scoring threshold.
BASELINE_TPS = 50.0

# A short factual prompt that any model should answer in a few tokens.
# Kept brief to minimize generation time for this benchmark.
PROMPT = "What is 2 + 2?"


def _get_gpu_memory_mb() -> int | None:
    """Query nvidia-smi for used GPU memory in MB.

    Returns None if nvidia-smi is not available (e.g. no NVIDIA GPU, or
    the tool is not on PATH). This is not treated as an error.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return int(result.stdout.strip().split("\n")[0])
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return None


def run(client, model: str) -> dict:
    """
    Run the latency benchmark.

    Sends a single short prompt. Extracts eval_count and total_duration from
    the Ollama response to compute tokens per second and approximate time to
    first token. Queries nvidia-smi for GPU memory.

    Note on latency_ms: Ollama's /api/generate with stream=False does not
    expose true time-to-first-token separately. We use eval_duration (in
    nanoseconds) which covers model evaluation time for the response tokens.
    This excludes prompt processing time. For a more precise TTFT, use
    streaming mode and time the first chunk.
    """
    start = time.perf_counter()
    resp = client.generate(model, PROMPT)
    elapsed_ms = (time.perf_counter() - start) * 1000

    eval_count = resp.get("eval_count", 0) or 0
    total_duration_ns = resp.get("total_duration", 0) or 0  # nanoseconds
    total_duration_s = total_duration_ns / 1e9

    tps = eval_count / total_duration_s if total_duration_s > 0 else 0.0
    score = min(tps / BASELINE_TPS, 1.0)
    gpu_memory_mb = _get_gpu_memory_mb()

    return {
        "score": score,
        "latency_ms": elapsed_ms,
        "metadata": {
            "tps": tps,
            "token_count": eval_count,
            "gpu_memory_mb": gpu_memory_mb,
        },
    }
