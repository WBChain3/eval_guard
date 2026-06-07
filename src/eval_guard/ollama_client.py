# Thin wrapper around Ollama's HTTP API. Intentionally minimal — no retries, no streaming.
import requests


class OllamaError(Exception):
    """Raised when the Ollama API is unreachable or returns an error."""
    pass


class OllamaClient:
    """Minimal HTTP client for a local Ollama server."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        """Initialize with the Ollama server base URL."""
        self.base_url = base_url.rstrip("/")

    def generate(self, model: str, prompt: str) -> dict:
        """Send a generation request and return the JSON response."""
        url = f"{self.base_url}/api/generate"
        payload = {"model": model, "prompt": prompt, "stream": False}
        try:
            resp = requests.post(url, json=payload, timeout=120)
        except requests.ConnectionError as e:
            # We split ConnectionError and Timeout so the caller knows whether
            # Ollama is down vs. just slow.
            raise OllamaError(f"Failed to connect to Ollama at {self.base_url}: {e}") from e
        except requests.Timeout as e:
            raise OllamaError(f"Ollama request timed out: {e}") from e
        if resp.status_code != 200:
            raise OllamaError(
                f"Ollama API returned {resp.status_code} for /api/generate: {resp.text}"
            )
        return resp.json()

    def list_models(self) -> list[str]:
        """Return a list of model names available on the Ollama server."""
        url = f"{self.base_url}/api/tags"
        try:
            resp = requests.get(url, timeout=10)
        except requests.ConnectionError as e:
            raise OllamaError(f"Failed to connect to Ollama at {self.base_url}: {e}") from e
        if resp.status_code != 200:
            raise OllamaError(
                f"Ollama API returned {resp.status_code} for /api/tags: {resp.text}"
            )
        data = resp.json()
        return [m["name"] for m in data.get("models", [])]

    def embed(self, model: str, text: str) -> list[float]:
        """Return an embedding vector for *text* from the Ollama server.

        Uses the ``/api/embeddings`` endpoint.  Every model served by Ollama
        supports this endpoint.
        """
        url = f"{self.base_url}/api/embeddings"
        payload = {"model": model, "prompt": text}
        try:
            resp = requests.post(url, json=payload, timeout=120)
        except requests.ConnectionError as e:
            raise OllamaError(f"Failed to connect to Ollama at {self.base_url}: {e}") from e
        except requests.Timeout as e:
            raise OllamaError(f"Ollama request timed out: {e}") from e
        if resp.status_code != 200:
            raise OllamaError(
                f"Ollama API returned {resp.status_code} for /api/embeddings: {resp.text}"
            )
        data = resp.json()
        embedding = data.get("embedding")
        if embedding is None:
            raise OllamaError(f"Ollama /api/embeddings returned no embedding: {data}")
        return embedding
