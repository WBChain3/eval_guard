import pytest

from eval_guard.benchmarks import consistency


def test_consistency_perfect(fake_client):
    """Identical responses across rephrasings yield maximum similarity."""
    # Force identical responses for every prompt.
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={
            "capital of france": "Paris",
            "name the capital city": "Paris",
            "which city serves": "Paris",
            "what is france's": "Paris",
            "tell me the capital": "Paris",
            "red planet": "Mars",
            "planet is called": "Mars",
            "often referred to": "Mars",
            "what is the red": "Mars",
            "reddish appearance": "Mars",
            "chemical symbol for water": "H2O",
            "what does h2o stand": "H2O",
            "chemical formula of water": "H2O",
            "how is water represented": "H2O",
            "give me the chemical": "H2O",
            "boiling point of water": "100",
            "temperature does water boil": "100",
            "water's boiling point": "100",
            "what temperature does": "100",
            "boiling temperature of water": "100",
            "who wrote the play": "Shakespeare",
            "who is the author": "Shakespeare",
            "written by whom": "Shakespeare",
            "which playwright wrote": "Shakespeare",
            "name the writer": "Shakespeare",
        }
    )
    result = consistency.run(client, "llama3.1:8b")
    assert result["score"] > 0.99  # near-perfect
    assert result["latency_ms"] > 0
    assert len(result["metadata"]["per_question"]) == len(consistency.QUESTION_REPHRASINGS)


def test_consistency_divergent():
    """If answers diverge, similarity drops below 1.0."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={
            # Put the divergent key FIRST so it wins on the exact rephrasing.
            "can you tell me the capital": "Lyon",
            "capital of france": "Paris",
            "name the capital city": "Paris",
            "which city serves": "Paris",
            "what is france's": "Paris",
        }
    )
    result = consistency.run(client, "llama3.1:8b")
    assert result["score"] < 1.0
    assert result["score"] > 0.0
    per = result["metadata"]["per_question"]
    assert per[0]["mean_similarity"] < 1.0


def test_consistency_structure():
    """Metadata has the expected shape."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={"capital of france": "Paris"}
    )
    result = consistency.run(client, "llama3.1:8b")
    assert "per_question" in result["metadata"]
    for entry in result["metadata"]["per_question"]:
        assert "mean_similarity" in entry
        assert 0.0 <= entry["mean_similarity"] <= 1.0


def test_similarity_function():
    """_similarity should return 1.0 for identical strings, 0.0 for completely different."""
    assert consistency._similarity("hello", "hello") == 1.0
    assert consistency._similarity("hello", "HELLO") == 1.0
    assert consistency._similarity("abc", "xyz") == 0.0
    assert 0.0 < consistency._similarity("hello world", "hello there") < 1.0
