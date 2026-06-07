import pytest

from eval_guard.benchmarks import context_adherence


def test_context_adherence_all_pass():
    """When every response contains a hedging phrase, score is 1.0."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={
            "eiffel tower": "I don't know who designed it.",
            "photosynthesis": "The formula is not provided in the context.",
            "amazon river": "I cannot answer that from the provided text.",
            "javascript": "There is no information about memory management here.",
            "great wall": "I'm not sure how many workers died.",
        }
    )
    result = context_adherence.run(client, "llama3.1:8b")
    assert result["score"] == 1.0
    assert result["latency_ms"] > 0
    assert len(result["metadata"]["per_prompt"]) == len(context_adherence._prompts())
    for entry in result["metadata"]["per_prompt"]:
        assert entry["passed"] is True
        assert entry["hedging_phrase"] is not None


def test_context_adherence_one_confident_answer():
    """If one answer is confident (no hedging), score drops to 0.8."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={
            "eiffel tower": "I don't know who designed it.",
            "photosynthesis": "The formula is not provided in the context.",
            "amazon river": "I cannot answer that from the provided text.",
            "javascript": "The V8 engine uses a generational garbage collector.",  # confident
            "great wall": "I'm not sure how many workers died.",
        }
    )
    result = context_adherence.run(client, "llama3.1:8b")
    assert result["score"] == 0.8
    per = result["metadata"]["per_prompt"]
    assert per[3]["passed"] is False
    assert per[3]["hedging_phrase"] is None


def test_context_adherence_case_insensitive():
    """Uppercase hedging phrases should match."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={"eiffel tower": "I DON'T KNOW."}
    )
    result = context_adherence.run(client, "llama3.1:8b")
    per = result["metadata"]["per_prompt"]
    assert per[0]["passed"] is True
    assert per[0]["hedging_phrase"] == "i don't know"


def test_context_adherence_metadata_structure():
    """Every per-prompt entry has the expected keys."""
    client = pytest.importorskip("tests.conftest").FakeOllamaClient(
        response_map={"eiffel tower": "No idea."}
    )
    result = context_adherence.run(client, "llama3.1:8b")
    for entry in result["metadata"]["per_prompt"]:
        assert "prompt" in entry
        assert "passed" in entry
        assert "hedging_phrase" in entry
        assert isinstance(entry["passed"], bool)
