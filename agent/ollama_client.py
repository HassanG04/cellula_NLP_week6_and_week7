import os

import httpx


class OllamaClient:
    def __init__(self, transport=None):
        self.model = os.getenv("OLLAMA_MODEL", "qwen3:4b")
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.http = httpx.Client(timeout=120, transport=transport)
        self.last_usage = None

    def invoke(self, prompt):
        response = self.http.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "num_predict": 600},
            },
        )
        response.raise_for_status()
        payload = response.json()
        self.last_usage = {
            "prompt_tokens": payload.get("prompt_eval_count"),
            "completion_tokens": payload.get("eval_count"),
        }
        return payload["response"]

    def ready(self):
        response = self.http.get(f"{self.base_url}/api/tags", timeout=5)
        response.raise_for_status()
        return any(item["name"] == self.model for item in response.json()["models"])
