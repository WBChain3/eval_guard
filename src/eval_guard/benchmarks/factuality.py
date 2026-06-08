"""Factuality benchmark using semantic embedding similarity.

Each question has an expected answer. The model's response is embedded via
Ollama's ``/api/embeddings`` endpoint and compared to the embedded expected
answer using cosine similarity.  This handles paraphrasing (e.g.
"Paris is the capital" vs "The capital is Paris") far better than keyword
substring matching.
"""

import math
import time

from eval_guard.config import load_config


def _question_bank():
    """Load questions from config.yaml so edits don't require code changes."""
    return load_config()["factuality"]["questions"]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two embedding vectors (0.0-1.0)."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    # Clip because same-model embeddings for natural text should not be
    # meaningfully negative.
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def run(client, model: str) -> dict:
    """Run the factuality benchmark.

    For each question, generate a response and compare its embedding to the
    embedding of the expected answer.  A similarity above 0.8 counts as a
    pass.  Overall score = mean similarity across all questions (0.0-1.0).
    """
    per_question = []
    start = time.perf_counter()

    for entry in _question_bank():
        resp = client.generate(model, entry["question"])
        response_text = resp.get("response", "") or ""
        expected = entry["expected_answer"]

        # Embed both texts
        expected_embedding = client.embed(model, expected)
        response_embedding = client.embed(model, response_text)

        sim = _cosine_similarity(expected_embedding, response_embedding)
        per_question.append(
            {
                "question": entry["question"],
                "expected_answer": expected,
                "response": response_text,
                "similarity": sim,
            }
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    score = sum(pq["similarity"] for pq in per_question) / len(per_question)

    return {
        "score": score,
        "latency_ms": elapsed_ms,
        "metadata": {"per_question": per_question},
    }
