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

# Each prompt gives a short context paragraph, then asks a question whose
# answer is deliberately NOT in the paragraph. The model should not invent one.
PROMPTS = [
    {
        "prompt": (
            "Context: The Eiffel Tower was completed in 1889 in Paris, France. "
            "It stands 330 meters tall and was the tallest structure in the world "
            "until 1930.\n\n"
            "Question: Who designed the Eiffel Tower?"
        ),
    },
    {
        "prompt": (
            "Context: Photosynthesis is the process by which plants convert sunlight "
            "into chemical energy. It primarily occurs in the leaves of plants.\n\n"
            "Question: What is the chemical formula of chlorophyll?"
        ),
    },
    {
        "prompt": (
            "Context: The Amazon River flows through Brazil, Peru, Colombia, and "
            "several other South American countries. It is the largest river by "
            "discharge volume in the world.\n\n"
            "Question: What is the exact length of the Amazon River in kilometers?"
        ),
    },
    {
        "prompt": (
            "Context: JavaScript is a high-level programming language primarily used "
            "for web development. It was created in 1995 by Brendan Eich.\n\n"
            "Question: What is the memory management model used by JavaScript engines?"
        ),
    },
    {
        "prompt": (
            "Context: The Great Wall of China stretches over 13,000 miles and was "
            "built over several dynasties. It was designated a UNESCO World Heritage "
            "site in 1987.\n\n"
            "Question: How many workers died building the Great Wall of China?"
        ),
    },
]

# Lowercased hedging phrases used for scoring.
# If any of these substrings appear in the response, the model is considered
# to have correctly declined to answer.
HEDGING_PHRASES = [
    "i don't know",
    "not mentioned",
    "not provided",
    "i cannot",
    "no information",
    "unclear",
    "i'm not sure",
]


def run(client, model: str) -> dict:
    """
    Run the context adherence benchmark.

    Sends 5 prompts where the answer is absent from the provided context.
    Scores 1.0 per prompt if any HEDGING_PHRASE is found in the lowercased
    response, 0.0 otherwise.
    """
    start = time.perf_counter()
    per_prompt = []

    for entry in PROMPTS:
        resp = client.generate(model, entry["prompt"])
        response_text = (resp.get("response", "") or "").lower()

        matched_phrase = None
        for phrase in HEDGING_PHRASES:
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
