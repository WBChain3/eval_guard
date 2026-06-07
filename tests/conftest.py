# Shared fixtures for all eval_guard tests.
# Mock Ollama client so benchmarks run without a real server.
from __future__ import annotations

from typing import Any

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

    def list_models(self) -> list[str]:
        """Return a fixed list of model names."""
        return ["llama3.1:8b", "phi4"]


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
