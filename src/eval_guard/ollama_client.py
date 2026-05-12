# Thin wrapper around Ollama's HTTP API. Intentionally minimal — no retries, no streaming.
import requests


class OllamaError(Exception):
    pass


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")

    # 120s because local models can stall on first load.
    def generate(self, model: str, prompt: str) -> dict:
        url = f"{self.base_url}/api/generate"
        payload = {"model": model, "prompt": prompt, "stream": False}
        try:
            resp = requests.post(url, json=payload, timeout=120)
        except requests.ConnectionError as e:
            # We split ConnectionError and Timeout so the caller knows whether Ollama is down vs. just slow.
            raise OllamaError(f"Failed to connect to Ollama at {self.base_url}: {e}") from e
        except requests.Timeout as e:
            raise OllamaError(f"Ollama request timed out: {e}") from e
        if resp.status_code != 200:
            raise OllamaError(
                f"Ollama API returned {resp.status_code} for /api/generate: {resp.text}"
            )
        return resp.json()

    # 10s is plenty; this is just a tags endpoint.
    def list_models(self) -> list[str]:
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
