"""Tests for the text and JSON report formatters."""

from __future__ import annotations

import json

from opb.bench import run_benchmark
from opb.client import OllamaClient
from opb.models import BenchmarkOutcome, PromptReport, RunResult
from opb.reports import format_json, format_text


def _outcome() -> BenchmarkOutcome:
    run = RunResult(
        prompt_name="json",
        run_index=0,
        provider="ollama",
        model="llama3",
        endpoint="http://mock",
        latency_seconds=1.0,
        time_to_first_token_seconds=None,
        response='{"ok": true}',
        status_code=200,
        tokens=10,
        tokens_per_second=10.0,
        valid_json=True,
        json_error=None,
        error=None,
    )
    return BenchmarkOutcome(
        endpoint="http://mock",
        provider="ollama",
        model="llama3",
        prompts=[PromptReport(prompt_name="json", runs=[run])],
    )


def test_format_text_contains_key_metrics():
    text = format_text(_outcome())
    assert "ollama-prompt-bench — benchmark report" in text
    assert "Endpoint: http://mock" in text
    assert "Prompt: json" in text
    assert "Latency (s):  mean 1.000" in text
    assert "JSON validity: 1/1 valid (100.0%)" in text
    assert "Token speed (tok/s):  mean 10.000" in text


def test_format_json_is_valid_and_matches():
    text = format_json(_outcome())
    data = json.loads(text)
    assert data["provider"] == "ollama"
    assert data["total_runs"] == 1
    assert data["total_errors"] == 0
    assert data["prompts"][0]["json_validity"]["valid"] == 1
    assert data["prompts"][0]["token_speed_tokens_per_second"]["mean"] == 10.0