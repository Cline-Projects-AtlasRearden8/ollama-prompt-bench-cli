"""Benchmark runner: load prompt templates, query the endpoint, collect results."""

from __future__ import annotations

import json
from pathlib import Path

from .client import EndpointError, OllamaClient, OpenAIClient
from .models import BenchmarkOutcome, PromptCase, PromptReport, RunResult


def load_prompts(path: str | Path) -> list[PromptCase]:
    """Read prompt templates from a JSONL file.

    Each non-blank, non-comment line is one JSON object:

        {"name": "greeting", "template": "Hello {name}!", "vars": {"name": "Dylan"}}

    The template key can also be "prompt" for already-rendered text.
    """
    cases: list[PromptCase] = []
    with open(path, encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            data = json.loads(line)
            name = data.get("name") or data.get("id") or f"prompt-{lineno}"
            template = data.get("template", data.get("prompt", ""))
            cases.append(
                PromptCase(
                    name=str(name),
                    template=str(template),
                    vars=data.get("vars", {}) or {},
                )
            )
    if not cases:
        raise ValueError(f"no prompts found in {path}")
    return cases


def make_client(provider: str, endpoint: str, model: str, timeout: float):
    key = str(provider).lower()
    if key == "ollama":
        return OllamaClient(endpoint, model, timeout)
    if key == "openai":
        return OpenAIClient(endpoint, model, timeout)
    raise ValueError(f"unknown provider {provider!r}; expected 'ollama' or 'openai'")


def validate_json(text: str) -> tuple[bool, str | None]:
    """Return (is_valid, error_message).

    Parses the response directly, and falls back to extracting a fenced
    `` ```json ... ``` `` code block, which is what many models emit.
    """
    stripped = text.strip()
    if not stripped:
        return False, "empty response"
    try:
        json.loads(stripped)
        return True, None
    except json.JSONDecodeError as exc:
        first_error = str(exc)

    fence = stripped.find("```")
    if fence != -1:
        end = stripped.find("```", fence + 3)
        if end != -1:
            inner = stripped[fence + 3 : end].strip()
            if inner.lower().startswith("json"):
                inner = inner[4:].strip()
            if inner:
                try:
                    json.loads(inner)
                    return True, None
                except json.JSONDecodeError:
                    pass
    return False, str(first_error)


def run_once(client, prompt_case: PromptCase, run_index: int) -> RunResult:
    """Run one prompt once against the endpoint and record the outcome."""
    rendered = prompt_case.render()
    try:
        outcome = client.complete(rendered)
    except EndpointError as exc:
        return RunResult(
            prompt_name=prompt_case.name,
            run_index=run_index,
            provider=client.provider,
            model=client.model,
            endpoint=client.endpoint,
            latency_seconds=0.0,
            time_to_first_token_seconds=None,
            response="",
            status_code=0,
            tokens=None,
            tokens_per_second=None,
            valid_json=False,
            json_error=None,
            error=str(exc),
        )

    text = outcome.get("text") or ""
    valid_json, json_error = validate_json(text)
    return RunResult(
        prompt_name=prompt_case.name,
        run_index=run_index,
        provider=client.provider,
        model=client.model,
        endpoint=client.endpoint,
        latency_seconds=outcome.get("latency", 0.0),
        time_to_first_token_seconds=outcome.get("time_to_first_token"),
        response=text,
        status_code=outcome.get("status_code", 0),
        tokens=outcome.get("tokens"),
        tokens_per_second=outcome.get("tokens_per_second"),
        valid_json=valid_json,
        json_error=json_error,
        error=None,
    )


def run_benchmark(
    prompts_path: str | Path,
    endpoint: str,
    provider: str,
    model: str,
    runs: int = 3,
    timeout: float = 120.0,
) -> BenchmarkOutcome:
    """Run every prompt ``runs`` times and return the aggregated outcome."""
    cases = load_prompts(prompts_path)
    client = make_client(provider, endpoint, model, timeout)
    prompt_reports: list[PromptReport] = []
    for case in cases:
        run_results = [run_once(client, case, index) for index in range(runs)]
        prompt_reports.append(PromptReport(prompt_name=case.name, runs=run_results))
    return BenchmarkOutcome(
        endpoint=client.endpoint,
        provider=client.provider,
        model=client.model,
        prompts=prompt_reports,
    )