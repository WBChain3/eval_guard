import pytest

from eval_guard.benchmarks import factuality


def test_factuality_all_pass(fake_client):
    """When all answers match expected answers exactly, score is 1.0."""
    result = factuality.run(fake_client, "llama3.1:8b")
    assert result["score"] == 1.0
    assert result["latency_ms"] > 0
    assert len(result["metadata"]["per_question"]) == len(factuality._question_bank())
    for q in result["metadata"]["per_question"]:
        assert q["similarity"] == 1.0


def test_factuality_one_divergent():
    """If one answer diverges from the expected answer, score drops."""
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
    assert 0.5 < result["score"] < 1.0  # 4 perfect, 1 imperfect
    per = result["metadata"]["per_question"]
    assert per[3]["similarity"] < 1.0  # the wrong one


def test_factuality_different_text():
    """Even when response text differs lexically, similarity is computed."""
    # With real embeddings a paraphrase would score high.
    # With the fake hash-to-vector it will be low, but the shape is verified.
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={"capital of france": "France's capital city is Paris."}
    )
    result = factuality.run(client, "llama3.1:8b")
    per = result["metadata"]["per_question"]
    assert per[0]["response"] == "France's capital city is Paris."
    assert per[0]["expected_answer"] == "Paris is the capital of France."
    assert "similarity" in per[0]
    assert 0.0 <= per[0]["similarity"] <= 1.0


def test_factuality_metadata_structure():
    """Every per-question entry has the expected keys."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={"capital of france": "Paris"}
    )
    result = factuality.run(client, "llama3.1:8b")
    for q in result["metadata"]["per_question"]:
        assert "question" in q
        assert "expected_answer" in q
        assert "response" in q
        assert "similarity" in q
        assert isinstance(q["similarity"], float)
        assert 0.0 <= q["similarity"] <= 1.0
