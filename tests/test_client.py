"""Unit tests for the endpoint clients (HTTP layer mocked)."""

from __future__ import annotations

from unittest.mock import patch

import requests

from opb.client import EndpointError, OllamaClient, OpenAIClient


class FakeResponse:
    def __init__(self, status_code: int, payload: dict, text: str | None = None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else __import__("json").dumps(payload)

    def json(self) -> dict:
        return self._payload


def fake_post(status_code: int, payload: dict):
    def _fake(self, method, url, **kwargs):
        return FakeResponse(status_code, payload)

    return _fake


def test_ollama_parses_response_and_token_speed():
    payload = {"response": "hello world", "eval_count": 10, "eval_duration": 2_000_000_000}
    with patch("requests.Session.request", fake_post(200, payload)):
        client = OllamaClient("http://localhost:11434", "llama3")
        out = client.complete("Say hi")

    assert out["text"] == "hello world"
    assert out["tokens"] == 10
    # 10 tokens over 2 seconds = 5 tok/s
    assert abs(out["tokens_per_second"] - 5.0) < 1e-9
    assert out["status_code"] == 200


def test_ollama_sends_model_prompt_and_no_stream():
    captured: dict = {}

    def _fake(self, method, url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return FakeResponse(200, {"response": "x", "eval_count": 1, "eval_duration": 1_000_000_000})

    with patch("requests.Session.request", _fake):
        client = OllamaClient("http://localhost:11434", "mistral")
        client.complete("yo")

    assert captured["url"] == "http://localhost:11434/api/generate"
    assert captured["json"]["model"] == "mistral"
    assert captured["json"]["prompt"] == "yo"
    assert captured["json"]["stream"] is False


def test_openai_parses_response_and_token_speed():
    payload = {
        "choices": [{"message": {"content": "hi there"}}],
        "usage": {"completion_tokens": 7},
    }
    with patch("requests.Session.request", fake_post(200, payload)):
        client = OpenAIClient("http://localhost:8000", "gpt-oss")
        out = client.complete("hi")

    assert out["text"] == "hi there"
    assert out["tokens"] == 7
    assert out["tokens_per_second"] == 7 / out["latency"]
    assert out["status_code"] == 200


def test_openai_sends_chat_completions_shape():
    captured: dict = {}

    def _fake(self, method, url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return FakeResponse(
            200, {"choices": [{"message": {"content": "hi"}}], "usage": {"completion_tokens": 2}}
        )

    with patch("requests.Session.request", _fake):
        client = OpenAIClient("http://localhost:8000", "gpt-oss")
        client.complete("hello")

    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["json"]["model"] == "gpt-oss"
    assert captured["json"]["messages"] == [{"role": "user", "content": "hello"}]
    assert captured["json"]["stream"] is False


def test_ollama_non_200_raises_endpoint_error():
    with patch("requests.Session.request", fake_post(500, {"error": "boom"})):
        client = OllamaClient("http://localhost:11434", "llama3")
        try:
            client.complete("x")
        except EndpointError as exc:
            assert "500" in str(exc)
        else:
            raise AssertionError("expected EndpointError")


def test_openai_network_error_raises_endpoint_error():
    with patch("requests.Session.request", side_effect=requests.RequestException("boom")):
        client = OpenAIClient("http://localhost:8000", "gpt-oss")
        try:
            client.complete("x")
        except EndpointError:
            pass
        else:
            raise AssertionError("expected EndpointError")