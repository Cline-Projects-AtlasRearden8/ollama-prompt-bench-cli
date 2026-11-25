"""HTTP clients for Ollama and OpenAI-compatible LLM endpoints."""

from __future__ import annotations

import time

import requests


class EndpointError(Exception):
    """Raised when the LLM endpoint cannot be reached or returns an error."""


class BaseClient:
    """Shared behaviour for endpoint clients."""

    provider = "base"

    def __init__(self, endpoint: str, model: str, timeout: float = 120.0):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()

    def complete(self, prompt: str) -> dict:
        raise NotImplementedError

    def _post(self, url: str, payload: dict) -> dict:
        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise EndpointError(f"request to {url} failed: {exc}") from exc
        if response.status_code != 200:
            raise EndpointError(
                f"HTTP {response.status_code} from {url}: {response.text[:200]}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise EndpointError(f"invalid JSON from {url}: {exc}") from exc


class OllamaClient(BaseClient):
    """Client for Ollama's ``/api/generate`` endpoint."""

    provider = "ollama"

    def complete(self, prompt: str) -> dict:
        url = f"{self.endpoint}/api/generate"
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        t0 = time.perf_counter()
        data = self._post(url, payload)
        latency = time.perf_counter() - t0

        text = data.get("response", "") or ""
        eval_count = data.get("eval_count")
        eval_duration = data.get("eval_duration")  # nanoseconds
        tokens_per_second = None
        if eval_count and eval_duration:
            tokens_per_second = eval_count / (eval_duration / 1e9)

        return {
            "text": text,
            "latency": latency,
            "tokens": eval_count,
            "tokens_per_second": tokens_per_second,
            "status_code": 200,
        }


class OpenAIClient(BaseClient):
    """Client for OpenAI-compatible ``/v1/chat/completions`` endpoints."""

    provider = "openai"

    def complete(self, prompt: str) -> dict:
        url = f"{self.endpoint}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        t0 = time.perf_counter()
        data = self._post(url, payload)
        latency = time.perf_counter() - t0

        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise EndpointError(f"unexpected response shape from {url}: {exc}") from exc

        usage = data.get("usage") or {}
        tokens = usage.get("completion_tokens")
        tokens_per_second = None
        if tokens and latency > 0:
            tokens_per_second = tokens / latency

        return {
            "text": text,
            "latency": latency,
            "tokens": tokens,
            "tokens_per_second": tokens_per_second,
            "status_code": 200,
        }