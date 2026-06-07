# Keyword-match benchmark. LLM-as-judge is more accurate but costs money and adds
# non-determinism. We use exact keywords so the test is reproducible.
import time

from eval_guard.config import load_config


def _question_bank():
    """Load questions from config.yaml so edits don't require code changes."""
    return load_config()["factuality"]["questions"]


def run(client, model: str) -> dict:
    """Run the factuality benchmark and return score, latency, and metadata."""
    per_question = []
    passed = 0
    start = time.perf_counter()

    for entry in _question_bank():
        resp = client.generate(model, entry["question"])
        # Normalize to lowercase so "Paris" and "paris" both match.
        response_text = (resp.get("response", "") or "").lower()
        # NOTE: This is brittle. "12" will match inside "1215". For now the
        # question bank avoids numbers that appear inside other numbers.
        all_match = all(kw.lower() in response_text for kw in entry["required_keywords"])
        if all_match:
            passed += 1
        per_question.append(
            {
                "question": entry["question"],
                "expected_keywords": entry["required_keywords"],
                "passed": all_match,
            }
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    score = passed / len(_question_bank())

    return {
        "score": score,
        "latency_ms": elapsed_ms,
        "metadata": {"per_question": per_question},
    }
