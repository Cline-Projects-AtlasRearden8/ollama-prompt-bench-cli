# STATUS

## What was built

`ollama-prompt-bench` (installed as the `opb` command) — a beginner-friendly,
local-first Python CLI that benchmarks prompt templates against any local
Ollama or OpenAI-compatible LLM endpoint. For every prompt it reports:

- **Latency** — min / mean / median / max / p95 seconds per prompt
- **JSON-validity** — valid / total and percent (also extracts fenced
  ````json ... ```` blocks models often emit)
- **Token speed** — tokens per second (from Ollama `eval_count`/`eval_duration`
  or OpenAI `usage.completion_tokens`; `n/a` when the endpoint omits counts)

Providers: `ollama` (`POST /api/generate`) and `openai`
(`POST /v1/chat/completions`). Prompts come from a JSONL file with
`template` + `vars` (plain `{name}` placeholders) or a bare `prompt` key.
Reports print as text; `--format json --out report.json` writes a machine-readable
report. The command exits non-zero when runs error against the endpoint.

Includes mock tests (`pytest tests/`) that run against faked HTTP endpoints —
no model, API key, or network access needed. MIT licensed. No secrets or
personal data anywhere in the repo. Published by Asdale Dynamics, LLC.

## How to run

```bash
pip install -e .                      # or: pip install --break-system-packages -e .
opb bench --prompts prompts.jsonl \
  --endpoint http://localhost:11434 \
  --provider ollama --model llama3 --runs 3
```

OpenAI-compatible example:

```bash
opb bench --prompts prompts.jsonl --endpoint http://localhost:8000 \
  --provider openai --model gpt-oss --runs 3 --format json --out report.json
```

Run the mock test suite:

```bash
pip install -e ".[dev]"
pytest tests/
```

## Verification results

- `pip install -e .` builds and installs cleanly (Python 3.13.5)
- `pytest tests/`: **18 passed** (client unit mocks, benchmark runner, report formatters,
  end-to-end against faked Ollama and OpenAI-compatible HTTP servers)
- End-to-end vs faked Ollama server: exit 0, correct metrics (10 tok/s,
  100 % JSON validity) in text and JSON output
- Dead endpoint: exit 1 with per-prompt errors shown
- Unknown provider: exit 2
- `opb --help` and `opb version` work
- Git repo initialized at this folder, one plain commit, nothing pushed

## Known gaps

- Non-streaming requests only; time-to-first-token is not measured yet
- Token speed is `n/a` when the endpoint omits token counts (no estimator)
- `endpoint` is a base URL; the provider appends its own path (`/api/generate`
  or `/v1/chat/completions`)
- Configuration via CLI flags only (no config file)

Copyright (c) 2026 Asdale Dynamics, LLC — MIT License.