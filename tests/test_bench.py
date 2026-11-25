"""Tests for the benchmark runner (client layer faked)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from opb.bench import load_prompts, run_benchmark, run_once, validate_json
from opb.client import EndpointError, OllamaClient
from opb.models import PromptCase


class FakeClient:
    """Stand-in client that returns canned completions."""

    provider = "ollama"
    model = "llama3"
    endpoint = "http://mock"

    def __init__(
        self,
        text: str = '"ok"',
        tokens: int = 4,
        latency: float = 0.5,
        status_code: int = 200,
        error: str | None = None,
    ):
        self.text = text
        self.tokens = tokens
        self.latency = latency
        self.status_code = status_code
        self.error = error
        self.calls: list[str] = []

    def complete(self, prompt: str) -> dict:
        self.calls.append(prompt)
        if self.error:
            raise EndpointError(self.error)
        return {
            "text": self.text,
            "latency": self.latency,
            "tokens": self.tokens,
            "tokens_per_second": self.tokens / self.latency,
            "status_code": self.status_code,
        }


def test_load_prompts(tmp_path):
    p = tmp_path / "prompts.jsonl"
    p.write_text(
        '{"name": "a", "template": "Hi {who}!", "vars": {"who": "Dylan"}}\n'
        '{"template": "plain text"}\n'
        "# this is a comment\n"
        "\n",
        encoding="utf-8",
    )
    cases = load_prompts(p)
    assert [c.name for c in cases] == ["a", "prompt-2"]
    assert cases[0].render() == "Hi Dylan!"
    assert cases[1].render() == "plain text"


def test_load_prompts_errors_on_empty(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no prompts found"):
        load_prompts(p)


def test_run_once_records_valid_json():
    client = FakeClient(text='{"answer": 42}')
    result = run_once(client, PromptCase(name="q", template="q"), 0)
    assert result.valid_json is True
    assert result.json_error is None
    assert result.response == '{"answer": 42}'
    assert result.error is None
    assert abs(result.tokens_per_second - (4 / 0.5)) < 1e-9
    assert result.status_code == 200


def test_run_once_records_invalid_json():
    client = FakeClient(text="not json at all")
    result = run_once(client, PromptCase(name="q", template="q"), 0)
    assert result.valid_json is False
    assert result.json_error is not None


def test_run_once_extracts_fenced_json():
    client = FakeClient(text='Here is the result:\n```json\n{"ok": true}\n```\n')
    result = run_once(client, PromptCase(name="q", template="q"), 0)
    assert result.valid_json is True


def test_run_once_captures_endpoint_error():
    client = FakeClient(error="connection refused")
    result = run_once(client, PromptCase(name="q", template="q"), 1)
    assert result.error == "connection refused"
    assert result.valid_json is False
    assert result.latency_seconds == 0.0
    assert result.response == ""


def test_run_benchmark_aggregates(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text('{"name": "a", "template": "t"}\n{"name": "b", "template": "u"}\n', encoding="utf-8")
    client = FakeClient()
    with patch("opb.bench.make_client", return_value=client):
        outcome = run_benchmark(str(p), "http://mock", "ollama", "llama3", runs=2)

    assert outcome.provider == "ollama"
    assert outcome.model == "llama3"
    assert {pr.prompt_name for pr in outcome.prompts} == {"a", "b"}
    assert all(pr.count == 2 for pr in outcome.prompts)
    assert len(client.calls) == 4


def test_validate_json_direct_and_fenced():
    assert validate_json('{"a": 1}')[0] is True
    assert validate_json("[1, 2, 3]")[0] is True
    assert validate_json("```json\n{\"a\": 1}\n```")[0] is True
    assert validate_json("nope")[0] is False
    assert validate_json("")[0] is False