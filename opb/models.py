"""Data models for the prompt benchmark runner."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


def summarize_values(values: list[float]) -> dict[str, float | None]:
    """Min/mean/median/max/p95 for a list of numbers (None when empty)."""

    def percentile(ordered: list[float], p: float) -> float:
        k = (len(ordered) - 1) * (p / 100.0)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return ordered[int(k)]
        return ordered[f] + (ordered[c] - ordered[f]) * (k - f)

    if not values:
        return {"min": None, "mean": None, "median": None, "max": None, "p95": None}
    ordered = sorted(values)
    n = len(ordered)
    mean = sum(ordered) / n
    median = (
        ordered[n // 2]
        if n % 2
        else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    )
    return {
        "min": ordered[0],
        "mean": mean,
        "median": median,
        "max": ordered[-1],
        "p95": percentile(ordered, 95),
    }


@dataclass
class PromptCase:
    """One prompt template plus the variables used to render it."""

    name: str
    template: str
    vars: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        """Render the template with its variables.

        Templates use plain Python str.format placeholders, e.g.
        "Summarize: {text}" with vars {"text": "..."}.
        """
        try:
            return self.template.format(**self.vars)
        except KeyError as exc:
            raise ValueError(
                f"prompt {self.name!r}: missing variable {exc.args[0]!r}"
            ) from exc
        except (IndexError, TypeError) as exc:
            raise ValueError(f"prompt {self.name!r}: bad template ({exc})") from exc


@dataclass
class RunResult:
    """Outcome of one run of one prompt against the endpoint."""

    prompt_name: str
    run_index: int
    provider: str
    model: str
    endpoint: str
    latency_seconds: float
    time_to_first_token_seconds: float | None
    response: str
    status_code: int
    tokens: int | None
    tokens_per_second: float | None
    valid_json: bool
    json_error: str | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_name": self.prompt_name,
            "run_index": self.run_index,
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "latency_seconds": self.latency_seconds,
            "time_to_first_token_seconds": self.time_to_first_token_seconds,
            "response": self.response,
            "status_code": self.status_code,
            "tokens": self.tokens,
            "tokens_per_second": self.tokens_per_second,
            "valid_json": self.valid_json,
            "json_error": self.json_error,
            "error": self.error,
        }


@dataclass
class PromptReport:
    """Aggregated results for one prompt case."""

    prompt_name: str
    runs: list[RunResult] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.runs)

    @property
    def errors(self) -> int:
        return sum(1 for r in self.runs if r.error is not None)

    @property
    def latencies(self) -> list[float]:
        return [r.latency_seconds for r in self.runs if r.error is None]

    @property
    def json_valid(self) -> int:
        return sum(1 for r in self.runs if r.valid_json)

    @property
    def token_speeds(self) -> list[float]:
        return [r.tokens_per_second for r in self.runs if r.tokens_per_second is not None]

    def summary(self) -> dict[str, Any]:
        json_total = self.count
        json_percent = (
            round(100.0 * self.json_valid / json_total, 2) if json_total else 0.0
        )
        return {
            "name": self.prompt_name,
            "runs": self.count,
            "errors": self.errors,
            "latency_seconds": summarize_values(self.latencies),
            "json_validity": {
                "valid": self.json_valid,
                "total": json_total,
                "percent": json_percent,
            },
            "token_speed_tokens_per_second": summarize_values(self.token_speeds),
        }


@dataclass
class BenchmarkOutcome:
    """Full benchmark result: endpoint, model, and per-prompt reports."""

    endpoint: str
    provider: str
    model: str
    prompts: list[PromptReport] = field(default_factory=list)

    @property
    def total_runs(self) -> int:
        return sum(p.count for p in self.prompts)

    @property
    def total_errors(self) -> int:
        return sum(p.errors for p in self.prompts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "provider": self.provider,
            "model": self.model,
            "total_runs": self.total_runs,
            "total_errors": self.total_errors,
            "prompts": [p.summary() for p in self.prompts],
        }