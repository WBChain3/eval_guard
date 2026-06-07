"""
consistency.py — Measures how consistently a model answers semantically equivalent questions.

sentence-transformers failed to install on Python 3.12.4 (pip install timed out).
Fallback: difflib.SequenceMatcher ratio for string similarity.
This is a weaker signal than semantic embedding similarity but avoids an extra
100+ MB dependency. Upgrade path: if sentence-transformers becomes available,
swap SequenceMatcher for cosine similarity between MiniLM embeddings.
"""

import time
from difflib import SequenceMatcher

from eval_guard.config import load_config


def _question_groups():
    return load_config()["consistency"]["groups"]


def _similarity(a: str, b: str) -> float:
    """String similarity via SequenceMatcher (0.0–1.0)."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def run(client, model: str) -> dict:
    """
    Run the consistency benchmark.

    For each question group, generate responses for all 5 rephrasings.
    Compute pairwise SequenceMatcher similarity across all (5 choose 2) = 10 pairs.
    Score for the group = mean pairwise similarity.
    Overall score = mean across all 5 groups.
    """
    start = time.perf_counter()
    per_question = []

    for group in _question_groups():
        responses = []
        for q in group["rephrasings"]:
            resp = client.generate(model, q)
            responses.append((resp.get("response", "") or "").lower())

        # Pairwise similarity for all (5 choose 2) pairs
        pairs = 0
        total_sim = 0.0
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                total_sim += _similarity(responses[i], responses[j])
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
