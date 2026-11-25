"""End-to-end tests against faked HTTP endpoint servers (no real model needed)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from opb.bench import run_benchmark


class FakeOllamaHandler(BaseHTTPRequestHandler):
    """Pretends to be Ollama's /api/generate, returning valid JSON text."""

    def do_POST(self):
        if self.path != "/api/generate":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps(
            {
                "response": "{\n  \"ok\": true\n}",
                "eval_count": 20,
                "eval_duration": 2_000_000_000,  # 2 seconds -> 10 tok/s
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # keep test output quiet


class FakeOpenAIHandler(BaseHTTPRequestHandler):
    """Pretends to be an OpenAI-compatible /v1/chat/completions endpoint."""

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps(
            {
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"completion_tokens": 5},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def ollama_endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def openai_endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_benchmark_against_mock_ollama(tmp_path, ollama_endpoint):
    p = tmp_path / "prompts.jsonl"
    p.write_text('{"name": "json-prompt", "template": "emit json"}\n', encoding="utf-8")
    outcome = run_benchmark(str(p), ollama_endpoint, "ollama", "llama3", runs=3)

    report = outcome.prompts[0]
    assert report.count == 3
    assert report.errors == 0
    assert report.json_valid == 3
    assert all(r.valid_json for r in report.runs)
    assert all(r.tokens_per_second is not None for r in report.runs)
    assert abs(report.token_speeds[0] - 10.0) < 1e-9
    assert outcome.total_errors == 0


def test_benchmark_against_mock_openai(tmp_path, openai_endpoint):
    p = tmp_path / "prompts.jsonl"
    p.write_text('{"name": "chat", "template": "say hi"}\n', encoding="utf-8")
    outcome = run_benchmark(str(p), openai_endpoint, "openai", "gpt-oss", runs=2)

    report = outcome.prompts[0]
    assert report.count == 2
    assert report.errors == 0
    assert all(r.tokens_per_second is not None for r in report.runs)
    assert outcome.total_errors == 0