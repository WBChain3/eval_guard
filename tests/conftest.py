# Shared fixtures for all eval_guard tests.
# Mock Ollama client so benchmarks run without a real server.
from __future__ import annotations

from typing import Any

import math
import pytest


class FakeOllamaClient:
    """Minimal fake that returns deterministic responses based on prompt content."""

    def __init__(self, response_map: dict[str, str] | None = None):
        """Build a fake client with an optional substring->response map."""
        # Map from lowercase prompt substring -> response text.
        self._response_map = response_map or {}

    def generate(self, model: str, prompt: str) -> dict[str, Any]:
        """Return a deterministic response matching the prompt."""
        prompt_lower = prompt.lower()
        for key, response in self._response_map.items():
            if key in prompt_lower:
                return {"response": response, "eval_count": 10, "total_duration": 200_000_000}
        # Default fallback: echo the prompt back.
        return {"response": f"Echo: {prompt}", "eval_count": 10, "total_duration": 200_000_000}

    def embed(self, model: str, text: str) -> list[float]:
        """Return a deterministic embedding vector based on text content.

        Identical text yields identical vectors (cosine similarity = 1.0).
        Different texts yield orthogonal-like vectors so cosine similarity
        drops below 1.0.
        """
        # Simple hash-to-vector for deterministic test behaviour.
        import hashlib

        h = hashlib.sha256(text.encode()).digest()
        # Use the first 8 bytes to build a small float vector.
        vec = [float((h[i] + h[i + 4]) % 256) / 128.0 - 1.0 for i in range(4)]
        # Normalise so cosine similarity is well-defined.
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            return [0.0] * len(vec)
        return [v / norm for v in vec]


@pytest.fixture
def fake_client() -> FakeOllamaClient:
    """Returns a FakeOllamaClient with sensible defaults for the factuality bank."""
    return FakeOllamaClient(
        response_map={
            "capital of france": "Paris is the capital of France.",
            "red planet": "Mars is known as the Red Planet.",
            "chemical symbol for water": "The chemical symbol for water is H2O.",
            "square root of 144": "The square root of 144 is 12.",
            "largest ocean": "The Pacific Ocean is the largest on Earth.",
        }
    )
