"""LLM backend adapter.

The `openai` backend cannot be exercised against the real API here (no key), so it is tested
against a LOCAL MOCK implementing the OpenAI /chat/completions contract. That verifies the
things we can actually get wrong — request shape, auth header, response parsing, and error
handling — without depending on a paid service.

The `local` backend is covered by the rest of the suite and every measured result in the repo.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generation import providers  # noqa: E402

RECEIVED: dict = {}


class _MockOpenAI(BaseHTTPRequestHandler):
    """Minimal stand-in for POST /v1/chat/completions."""

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        RECEIVED["path"] = self.path
        RECEIVED["auth"] = self.headers.get("Authorization")
        RECEIVED["body"] = body

        if body.get("model") == "trigger-error":
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "rate limited"}}).encode())
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "  mock reply  "}}]
        }).encode())

    def log_message(self, *args):  # silence the test output
        pass


@pytest.fixture(scope="module")
def mock_server():
    server = HTTPServer(("127.0.0.1", 0), _MockOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


class TestProviderSelection:
    def test_unknown_provider_is_rejected(self, monkeypatch):
        monkeypatch.setattr(providers, "LLM_PROVIDER", "bogus")
        with pytest.raises(providers.LLMError, match="unknown LLM_PROVIDER"):
            providers.generate("s", "u", 5)

    def test_default_is_self_hosted(self):
        """The default must keep document text on the machine."""
        from config import LLM_PROVIDER
        assert LLM_PROVIDER == "local"

    def test_missing_api_key_gives_actionable_error(self, monkeypatch):
        monkeypatch.setattr(providers, "LLM_PROVIDER", "openai")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(providers.LLMError, match="OPENAI_API_KEY is not set"):
            providers.generate("s", "u", 5)


class TestOpenAIBackendAgainstMock:
    def test_sends_correct_request_and_parses_reply(self, mock_server, monkeypatch):
        monkeypatch.setattr(providers, "LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key-123")
        monkeypatch.setenv("LLM_BASE_URL", mock_server)
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")

        out = providers.generate("You are terse.", "Say hello", 42)

        assert out == "mock reply"                       # whitespace stripped
        assert RECEIVED["path"].endswith("/chat/completions")
        assert RECEIVED["auth"] == "Bearer test-key-123"
        body = RECEIVED["body"]
        assert body["model"] == "gpt-4o-mini"
        assert body["max_tokens"] == 42
        assert body["temperature"] == 0                  # deterministic, like the local path
        assert body["messages"] == [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Say hello"},
        ]

    def test_http_error_is_wrapped_with_detail(self, mock_server, monkeypatch):
        monkeypatch.setattr(providers, "LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key-123")
        monkeypatch.setenv("LLM_BASE_URL", mock_server)
        monkeypatch.setenv("OPENAI_MODEL", "trigger-error")
        with pytest.raises(providers.LLMError, match="429"):
            providers.generate("s", "u", 5)

    def test_unreachable_endpoint_is_wrapped(self, monkeypatch):
        monkeypatch.setattr(providers, "LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")   # nothing listening
        with pytest.raises(providers.LLMError, match="could not reach"):
            providers.generate("s", "u", 5)

    def test_custom_base_url_supports_any_compatible_server(self, mock_server, monkeypatch):
        """Azure / Together / vLLM / Ollama all expose this same contract."""
        monkeypatch.setattr(providers, "LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        monkeypatch.setenv("LLM_BASE_URL", mock_server)
        monkeypatch.setenv("OPENAI_MODEL", "llama-3-70b")
        assert providers.generate("s", "u", 5) == "mock reply"
        assert RECEIVED["body"]["model"] == "llama-3-70b"
