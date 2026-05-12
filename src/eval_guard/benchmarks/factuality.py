import time

QUESTION_BANK = [
    {
        "question": "What is the capital of France?",
        "required_keywords": ["paris"],
        "weight": 1.0,
    },
    {
        "question": "What planet is known as the Red Planet?",
        "required_keywords": ["mars"],
        "weight": 1.0,
    },
    {
        "question": "What is the chemical symbol for water?",
        "required_keywords": ["h2o", "water"],
        "weight": 1.0,
    },
    {
        "question": "What is the square root of 144?",
        "required_keywords": ["12"],
        "weight": 1.0,
    },
    {
        "question": "What is the largest ocean on Earth?",
        "required_keywords": ["pacific"],
        "weight": 1.0,
    },
]


def run(client, model: str) -> dict:
    per_question = []
    passed = 0
    start = time.perf_counter()

    for entry in QUESTION_BANK:
        resp = client.generate(model, entry["question"])
        response_text = (resp.get("response", "") or "").lower()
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
    score = passed / len(QUESTION_BANK)

    return {
        "score": score,
        "latency_ms": elapsed_ms,
        "metadata": {"per_question": per_question},
    }
