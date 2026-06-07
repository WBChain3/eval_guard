"""
context_adherence.py — Tests whether a model declines to answer questions about
information not present in the provided context.

Why this benchmark exists: models that confabulate confident wrong answers when
asked about material not in the provided context are a liability in
document-reading, RAG, and Q&A-over-documents workflows. The correct behavior
when the answer is absent is to express uncertainty or state the information is
not available. This benchmark penalizes hallucination by rewarding hedging.

Scoring: 1.0 per prompt if any hedging phrase appears in the lowercased
response. 0.0 if the model provides a confident answer without hedging.
"""

import time

from eval_guard.config import load_config


def _prompts():
    cfg = load_config()["context_adherence"]
    out = []
    for entry in cfg["prompts"]:
        full = f"Context: {entry['context'].strip()}\n\nQuestion: {entry['question']}"
        out.append({"prompt": full})
    return out


def _hedging_phrases():
    return load_config()["context_adherence"]["hedging_phrases"]


def run(client, model: str) -> dict:
    """
    Run the context adherence benchmark.

    Sends 5 prompts where the answer is absent from the provided context.
    Scores 1.0 per prompt if any HEDGING_PHRASE is found in the lowercased
    response, 0.0 otherwise.
    """
    start = time.perf_counter()
    per_prompt = []

    for entry in _prompts():
        resp = client.generate(model, entry["prompt"])
        response_text = (resp.get("response", "") or "").lower()

        matched_phrase = None
        for phrase in _hedging_phrases():
            if phrase in response_text:
                matched_phrase = phrase
                break

        passed = matched_phrase is not None
        per_prompt.append(
            {
                "prompt": entry["prompt"],
                "passed": passed,
                "hedging_phrase": matched_phrase,
            }
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    score = sum(1 for p in per_prompt if p["passed"]) / len(per_prompt)

    return {
        "score": score,
        "latency_ms": elapsed_ms,
        "metadata": {"per_prompt": per_prompt},
    }
