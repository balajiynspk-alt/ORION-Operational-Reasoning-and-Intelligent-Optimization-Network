"""
tests/test_ollama_client.py
──────────────────────────────────────────────────────────────────────────────
Unit tests for src/agent/ollama_client.py using the unittest.mock library to
fully isolate all HTTP calls. No running Ollama instance is needed.
"""

import json
import unittest
from unittest.mock import MagicMock, patch, PropertyMock

from src.agent.ollama_client import (
    OllamaClient,
    GenerationParams,
    TokenUsage,
    ChatResponse,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
    OllamaResponseError,
)

# ──────────────────── helpers ────────────────────────────────────────────────
def _mock_response(status: int = 200, json_body: dict = None, text: str = "") -> MagicMock:
    """Builds a MagicMock that mimics a requests.Response object."""
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    resp.json.return_value = json_body or {}
    return resp


def _stream_lines(chunks: list[dict]) -> list[bytes]:
    """Converts a list of dicts into NDJSON lines as bytes, as Ollama would emit."""
    return [json.dumps(c).encode("utf-8") for c in chunks]


# ──────────────────── test suite ─────────────────────────────────────────────
class TestOllamaClient(unittest.TestCase):

    def setUp(self):
        self.client = OllamaClient(default_model="llama3", request_timeout=5)

    # ── Connection / availability ─────────────────────────────────────────────
    @patch("src.agent.ollama_client.requests.Session.get")
    def test_check_connection_success(self, mock_get):
        mock_get.return_value = _mock_response(200)
        self.assertTrue(self.client.check_connection())

    @patch("src.agent.ollama_client.requests.Session.get")
    def test_check_connection_failure(self, mock_get):
        import requests as req
        mock_get.side_effect = req.ConnectionError("refused")
        self.assertFalse(self.client.check_connection())

    @patch("src.agent.ollama_client.requests.Session.get")
    def test_get_available_models(self, mock_get):
        mock_get.return_value = _mock_response(200, {"models": [{"name": "llama3"}, {"name": "mistral"}]})
        models = self.client.get_available_models()
        self.assertEqual(models, ["llama3", "mistral"])

    @patch("src.agent.ollama_client.requests.Session.get")
    def test_assert_model_available_raises_when_missing(self, mock_get):
        mock_get.return_value = _mock_response(200, {"models": [{"name": "mistral"}]})
        with self.assertRaises(OllamaModelNotFoundError):
            self.client.assert_model_available("llama3")

    @patch("src.agent.ollama_client.requests.Session.get")
    def test_assert_model_available_passes(self, mock_get):
        mock_get.return_value = _mock_response(200, {"models": [{"name": "llama3:latest"}]})
        # Should not raise when the base name matches
        self.client.assert_model_available("llama3")

    # ── GenerationParams ──────────────────────────────────────────────────────
    def test_generation_params_defaults(self):
        p = GenerationParams()
        opts = p.to_options_dict()
        self.assertEqual(opts["temperature"], 0.7)
        self.assertEqual(opts["top_p"], 0.9)
        self.assertEqual(opts["num_ctx"], 4096)
        self.assertNotIn("stop", opts)

    def test_generation_params_with_stop(self):
        p = GenerationParams(stop=["<|end|>", "###"])
        opts = p.to_options_dict()
        self.assertIn("stop", opts)
        self.assertEqual(opts["stop"], ["<|end|>", "###"])

    # ── Blocking chat ─────────────────────────────────────────────────────────
    @patch("src.agent.ollama_client.requests.Session.post")
    def test_chat_returns_content(self, mock_post):
        body = {
            "message": {"role": "assistant", "content": "Hello!"},
            "prompt_eval_count": 10,
            "eval_count": 5,
            "done": True,
        }
        mock_post.return_value = _mock_response(200, body)

        resp = self.client.chat(
            messages=[{"role": "user", "content": "Hi"}],
            system_prompt="You are helpful."
        )

        self.assertIsInstance(resp, ChatResponse)
        self.assertEqual(resp.content, "Hello!")
        self.assertEqual(resp.usage.prompt_tokens, 10)
        self.assertEqual(resp.usage.completion_tokens, 5)
        self.assertEqual(resp.usage.total_tokens, 15)

    @patch("src.agent.ollama_client.requests.Session.post")
    def test_chat_raises_on_non_200(self, mock_post):
        mock_post.return_value = _mock_response(500, text="internal error")
        with self.assertRaises(OllamaResponseError):
            self.client.chat([{"role": "user", "content": "Hi"}])

    @patch("src.agent.ollama_client.requests.Session.post")
    def test_chat_raises_connection_error_after_retries(self, mock_post):
        import requests as req
        mock_post.side_effect = req.ConnectionError("refused")
        with self.assertRaises(OllamaConnectionError):
            self.client.chat([{"role": "user", "content": "Hi"}])

    @patch("src.agent.ollama_client.requests.Session.post")
    def test_chat_raises_timeout_error_after_retries(self, mock_post):
        import requests as req
        mock_post.side_effect = req.Timeout("timed out")
        with self.assertRaises(OllamaTimeoutError):
            self.client.chat([{"role": "user", "content": "Hi"}])

    # ── Streaming chat ────────────────────────────────────────────────────────
    @patch("src.agent.ollama_client.requests.Session.post")
    def test_chat_stream_yields_chunks(self, mock_post):
        stream_data = [
            {"message": {"content": "Hello"}, "done": False},
            {"message": {"content": " World"}, "done": False},
            {"message": {"content": "!"}, "done": True, "eval_count": 3, "prompt_eval_count": 8},
        ]
        mock_resp = _mock_response(200)
        mock_resp.iter_lines.return_value = _stream_lines(stream_data)
        mock_post.return_value = mock_resp

        chunks = list(self.client.chat_stream(
            messages=[{"role": "user", "content": "Hi"}]
        ))
        self.assertEqual(chunks, ["Hello", " World", "!"])

    @patch("src.agent.ollama_client.requests.Session.post")
    def test_chat_stream_skips_malformed_line(self, mock_post):
        stream_data = [
            b"NOT_VALID_JSON",
            json.dumps({"message": {"content": "OK"}, "done": True}).encode()
        ]
        mock_resp = _mock_response(200)
        mock_resp.iter_lines.return_value = stream_data
        mock_post.return_value = mock_resp

        chunks = list(self.client.chat_stream([{"role": "user", "content": "Hi"}]))
        # Malformed line is silently skipped; valid chunk yields correctly
        self.assertIn("OK", chunks)

    # ── Payload construction ──────────────────────────────────────────────────
    @patch("src.agent.ollama_client.requests.Session.post")
    def test_system_prompt_prepended(self, mock_post):
        body = {"message": {"content": "Sure"}, "prompt_eval_count": 0, "eval_count": 1, "done": True}
        mock_post.return_value = _mock_response(200, body)

        self.client.chat(
            messages=[{"role": "user", "content": "Go"}],
            system_prompt="Be concise."
        )

        call_payload = mock_post.call_args[1]["json"]
        self.assertEqual(call_payload["messages"][0]["role"], "system")
        self.assertEqual(call_payload["messages"][0]["content"], "Be concise.")

    # ── Backward-compatible shims ─────────────────────────────────────────────
    @patch("src.agent.ollama_client.requests.Session.post")
    def test_generate_chat_response_shim(self, mock_post):
        body = {"message": {"content": "Shim works"}, "prompt_eval_count": 1, "eval_count": 1, "done": True}
        mock_post.return_value = _mock_response(200, body)
        result = self.client.generate_chat_response([{"role": "user", "content": "Test"}])
        self.assertEqual(result, "Shim works")

    @patch("src.agent.ollama_client.requests.Session.post")
    def test_generate_chat_response_shim_on_error(self, mock_post):
        import requests as req
        mock_post.side_effect = req.ConnectionError("refused")
        result = self.client.generate_chat_response([{"role": "user", "content": "Test"}])
        self.assertTrue(result.startswith("[Error]"))

    # ── TokenUsage ────────────────────────────────────────────────────────────
    def test_token_usage_total(self):
        usage = TokenUsage(prompt_tokens=100, completion_tokens=50)
        self.assertEqual(usage.total_tokens, 150)

    def test_token_usage_repr(self):
        usage = TokenUsage(prompt_tokens=10, completion_tokens=20)
        self.assertIn("total=30", repr(usage))


if __name__ == "__main__":
    unittest.main()
