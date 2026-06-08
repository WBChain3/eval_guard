"""Consistency benchmark using semantic embedding similarity.

Each question group contains several rephrasings of the same question.
The model is prompted with each rephrasing, and the responses are converted
to embedding vectors via Ollama's ``/api/embeddings`` endpoint.
Pairwise cosine similarity across all response embeddings measures how
semantically consistent the answers are.
"""

import math
import time

from eval_guard.config import load_config


def _question_groups():
    """Load consistency question groups from config."""
    return load_config()["consistency"]["groups"]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two embedding vectors (0.0-1.0)."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    # Clip to [0.0, 1.0] because in practice same-model embeddings
    # for natural text should not produce negative cosine similarity.
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def run(client, model: str) -> dict:
    """Run the consistency benchmark.

    For each question group, generate responses for all rephrasings.
    Embed each response via the client's ``embed()`` method.
    Compute pairwise cosine similarity across all (n choose 2) pairs.
    Score for the group = mean pairwise similarity.
    Overall score = mean across all groups.
    """
    start = time.perf_counter()
    per_question = []

    for group in _question_groups():
        responses = []
        for q in group["rephrasings"]:
            resp = client.generate(model, q)
            responses.append(resp.get("response", "") or "")

        # Embed each response
        embeddings = [client.embed(model, r) for r in responses]

        # Pairwise similarity for all (n choose 2) pairs
        pairs = 0
        total_sim = 0.0
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                total_sim += _cosine_similarity(embeddings[i], embeddings[j])
                pairs += 1

        mean_sim = total_sim / pairs if pairs > 0 else 0.0
        per_question.append({"mean_similarity": mean_sim})

    elapsed_ms = (time.perf_counter() - start) * 1000
    score = sum(pq["mean_similarity"] for pq in per_question) / len(per_question)

    return {
        "score": score,
        "latency_ms": elapsed_ms,
        "metadata": {"per_question": per_question},
    }
