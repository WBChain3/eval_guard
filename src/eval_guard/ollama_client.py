import requests


class OllamaError(Exception):
    pass


class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")

    def generate(self, model: str, prompt: str) -> dict:
        url = f"{self.base_url}/api/generate"
        payload = {"model": model, "prompt": prompt, "stream": False}
        try:
            resp = requests.post(url, json=payload, timeout=120)
        except requests.ConnectionError as e:
            raise OllamaError(f"Failed to connect to Ollama at {self.base_url}: {e}") from e
        except requests.Timeout as e:
            raise OllamaError(f"Ollama request timed out: {e}") from e
        if resp.status_code != 200:
            raise OllamaError(
                f"Ollama API returned {resp.status_code} for /api/generate: {resp.text}"
            )
        return resp.json()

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
