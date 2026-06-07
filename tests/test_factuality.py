import pytest

from eval_guard.benchmarks import factuality


def test_factuality_all_pass(fake_client):
    """When all answers contain required keywords, score is 1.0."""
    result = factuality.run(fake_client, "llama3.1:8b")
    assert result["score"] == 1.0
    assert result["latency_ms"] > 0
    assert len(result["metadata"]["per_question"]) == len(factuality._question_bank())
    for q in result["metadata"]["per_question"]:
        assert q["passed"] is True


def test_factuality_one_fail():
    """If one keyword is missing, score drops proportionally."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={
            "capital of france": "Paris is the capital of France.",
            "red planet": "Mars is known as the Red Planet.",
            "chemical symbol for water": "The chemical symbol for water is H2O.",
            "square root of 144": "The square root of 144 is 11.",  # wrong
            "largest ocean": "The Pacific Ocean is the largest on Earth.",
        }
    )
    result = factuality.run(client, "llama3.1:8b")
    assert result["score"] == 0.8  # 4/5
    per = result["metadata"]["per_question"]
    assert per[3]["passed"] is False
    assert per[3]["expected_keywords"] == ["12"]


def test_factuality_case_insensitive():
    """Uppercase keywords in response should still match."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={"capital of france": "The capital is PARIS."}
    )
    result = factuality.run(client, "llama3.1:8b")
    per = result["metadata"]["per_question"]
    assert per[0]["passed"] is True


def test_factuality_keyword_as_substring():
    """Known brittleness: '12' matches inside '1215'. Documented, not fixed."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={"square root of 144": "The answer is 1215, not 12."}
    )
    result = factuality.run(client, "llama3.1:8b")
    per = result["metadata"]["per_question"]
    # This passes due to substring match — the TODO in the source acknowledges this.
    assert per[3]["passed"] is True


def test_factuality_metadata_structure():
    """Every per-question entry has the expected keys."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={"capital of france": "Paris"}
    )
    result = factuality.run(client, "llama3.1:8b")
    for q in result["metadata"]["per_question"]:
        assert "question" in q
        assert "expected_keywords" in q
        assert "passed" in q
        assert isinstance(q["passed"], bool)
