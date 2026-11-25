# ollama-prompt-bench

A small, beginner-friendly command-line tool that benchmarks prompt templates
against any local OpenAI-compatible or Ollama endpoint. For every prompt it
reports **latency** (min/mean/max/p95 seconds), **JSON-validity** (how often
the model returns parseable JSON), and **token speed** (tokens per second).
It ships with mock tests, so you can run the whole suite without a real model
or an API key.

Published by **Asdale Dynamics, LLC** — plain-English AI tools, guides, and
beginner-friendly AI education (dylanasdale.github.io).

## Install

```bash
git clone <this-repo>
cd ollama-prompt-bench-cli
pip install -e .
```

No API keys or secrets are ever required — it talks to a local endpoint you
control (Ollama, llama.cpp, vLLM, or any OpenAI-compatible server).

## Quick start

1. Write a JSONL prompts file (one JSON object per line):

   ```jsonl
   {"name": "greeting", "template": "Write a haiku about {topic}", "vars": {"topic": "coffee"}}
   {"name": "json", "template": "Reply with valid JSON only: {\"rating\": 1-5}", "vars": {}}
   {"name": "plain", "prompt": "Just say hello."}
   ```

   `template` is rendered with `vars` using plain `{name}` placeholders.
   `prompt` is used as-is.

2. Run the benchmark against your local endpoint:

   ```bash
   opb bench --prompts prompts.jsonl --endpoint http://localhost:11434 --provider ollama --model llama3 --runs 3
   ```

   For an OpenAI-compatible endpoint (llama.cpp, vLLM, etc.):

   ```bash
   opb bench --prompts prompts.jsonl --endpoint http://localhost:8000 --provider openai --model gpt-oss --runs 3
   ```

   `endpoint` is the base URL of the server (Ollama appends `/api/generate`;
   OpenAI-compatible appends `/v1/chat/completions`).

3. Read the report: latency, JSON validity, and token speed per prompt.
   Use `--format json --out report.json` to save a machine-readable report.

## Example output

```
ollama-prompt-bench — benchmark report
======================================
Endpoint: http://localhost:11434  |  Provider: ollama  |  Model: llama3
Prompts: 2  |  Total runs: 6  |  Errors: 0

Prompt: greeting
  Latency (s):  mean 0.842  min 0.710  max 0.960  p95 0.943
  JSON validity: 0/3 valid (0.0%)
  Token speed (tok/s):  mean 41.20  min 38.50  max 45.10

Prompt: json
  Latency (s):  mean 1.105  min 0.990  max 1.250  p95 1.224
  JSON validity: 3/3 valid (100.0%)
  Token speed (tok/s):  mean 27.80  min 25.10  max 30.60
```

## Mock tests (no model needed)

```bash
pip install -e ".[dev]"
pytest tests/
```

The tests fake the HTTP endpoint, so nothing needs to be running and no
network access is used.

## License

MIT License. Copyright (c) 2026 Asdale Dynamics, LLC.