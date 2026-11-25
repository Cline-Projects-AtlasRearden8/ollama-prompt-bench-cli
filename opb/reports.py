"""Human-readable and JSON reports for benchmark outcomes."""

from __future__ import annotations

import json

from .models import BenchmarkOutcome


def _fmt(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}{suffix}"


def format_text(outcome: BenchmarkOutcome) -> str:
    lines = [
        "ollama-prompt-bench — benchmark report",
        "=" * 42,
        f"Endpoint: {outcome.endpoint}  |  Provider: {outcome.provider}  |  Model: {outcome.model}",
        f"Prompts: {len(outcome.prompts)}  |  Total runs: {sum(p.count for p in outcome.prompts)}  |  Errors: {sum(p.errors for p in outcome.prompts)}",
        "",
    ]
    for prompt in outcome.prompts:
        lines.append(f"Prompt: {prompt.prompt_name}")
        lat = prompt.summary()["latency_seconds"]
        lines.append(
            f"  Latency (s):  mean {_fmt(lat['mean'])}  min {_fmt(lat['min'])}  "
            f"max {_fmt(lat['max'])}  p95 {_fmt(lat['p95'])}"
        )
        j = prompt.summary()["json_validity"]
        lines.append(f"  JSON validity: {j['valid']}/{j['total']} valid ({j['percent']}%)")
        ts = prompt.summary()["token_speed_tokens_per_second"]
        lines.append(
            f"  Token speed (tok/s):  mean {_fmt(ts['mean'])}  min {_fmt(ts['min'])}  "
            f"max {_fmt(ts['max'])}"
        )
        lines.append("")
    return "\n".join(lines)


def format_json(outcome: BenchmarkOutcome) -> str:
    return json.dumps(outcome.to_dict(), indent=2)