
import unittest
from unittest.mock import patch, Mock
import requests
import json
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from llm_provider import (
    generate,
    _positive_int_env,
    _nonempty_text,
    _post_json,
)


class TestPositiveIntEnv(unittest.TestCase):

    @patch.dict("os.environ", {"TEST_VALUE": "30"})
    def test_valid_integer(self):
        self.assertEqual(_positive_int_env("TEST_VALUE", 10), 30)

    @patch.dict("os.environ", {"TEST_VALUE": "abc"})
    def test_invalid_integer(self):
        with self.assertRaises(ValueError):
            _positive_int_env("TEST_VALUE", 10)

    @patch.dict("os.environ", {"TEST_VALUE": "0"})
    def test_value_below_minimum(self):
        with self.assertRaises(ValueError):
            _positive_int_env("TEST_VALUE", 10)


class TestNonemptyText(unittest.TestCase):

    def test_valid_text(self):
        self.assertEqual(_nonempty_text("  Hello  ", "Test"), "Hello")

    def test_empty_text(self):
        with self.assertRaises(RuntimeError):
            _nonempty_text("   ", "Test")

    def test_non_string_text(self):
        with self.assertRaises(RuntimeError):
            _nonempty_text(None, "Test")


class ProviderCallTestCase(unittest.TestCase):
    def setUp(self):
        self._log_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._log_path = Path(self._log_dir.name) / "provider.jsonl"
        self._log_env = patch.dict(
            "os.environ", {"LLM_DIAGNOSTICS_PATH": str(self._log_path)}
        )
        self._log_env.start()

    def tearDown(self):
        self._log_env.stop()
        self._log_dir.cleanup()


class TestPostJson(unittest.TestCase):

    @patch("llm_provider.requests.post")
    def test_successful_request(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"response": "Hello"}
        mock_post.return_value = response

        result = _post_json(
            "http://test.com",
            provider="Test",
            timeout=10,
        )

        self.assertEqual(result, {"response": "Hello"})

    @patch(
        "llm_provider.requests.post",
        side_effect=requests.Timeout()
    )
    def test_request_timeout(self, mock_post):
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            _post_json(
                "http://test.com",
                provider="Test",
                timeout=10,
            )

    @patch(
        "llm_provider.requests.post",
        side_effect=requests.ConnectionError()
    )
    def test_connection_failure(self, mock_post):
        with self.assertRaisesRegex(RuntimeError, "Could not connect"):
            _post_json(
                "http://test.com",
                provider="Test",
                timeout=10,
            )

    @patch("llm_provider.requests.post")
    def test_http_error(self, mock_post):
        response = Mock()
        response.ok = False
        response.status_code = 500
        mock_post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            _post_json(
                "http://test.com",
                provider="Test",
                timeout=10,
            )

    @patch("llm_provider.requests.post")
    def test_invalid_json(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.side_effect = ValueError()
        mock_post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            _post_json(
                "http://test.com",
                provider="Test",
                timeout=10,
            )

    @patch("llm_provider.requests.post")
    def test_unexpected_response_format(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = ["unexpected"]
        mock_post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "unexpected response"):
            _post_json(
                "http://test.com",
                provider="Test",
                timeout=10,
            )


class TestOllamaProvider(ProviderCallTestCase):

    @patch.dict("os.environ", {"LLM_TIMEOUT": "30"})
    @patch("llm_provider.requests.post")
    def test_successful_ollama_response(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"response": "Hello"}
        mock_post.return_value = response

        result = generate("Say hello", provider="ollama")

        self.assertEqual(result, "Hello")
        self.assertEqual(mock_post.call_args.kwargs["timeout"], 30)
        self.assertEqual(
            mock_post.call_args.kwargs["json"]["options"],
            {"temperature": 0.0, "seed": 42, "num_ctx": 8192, "num_predict": 1024},
        )

    @patch.dict(
        "os.environ",
        {
            "OLLAMA_TEMPERATURE": "0.25",
            "OLLAMA_SEED": "7",
            "OLLAMA_NUM_CTX": "4096",
            "OLLAMA_NUM_PREDICT": "512",
        },
    )
    @patch("llm_provider.requests.post")
    def test_ollama_options_environment_overrides(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"response": "Hello"}
        mock_post.return_value = response

        generate("Say hello", provider="ollama")

        payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(
            payload["options"],
            {"temperature": 0.25, "seed": 7, "num_ctx": 4096, "num_predict": 512},
        )
        self.assertEqual(payload["model"], "llama3.2:3b")
        self.assertEqual(payload["prompt"], "Say hello")
        self.assertFalse(payload["stream"])

    @patch("llm_provider.requests.post")
    def test_ollama_structured_output(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"response": '{"total": 10}'}
        mock_post.return_value = response

        result = generate(
            "Return JSON",
            provider="ollama",
            format={"type": "object"},
        )

        self.assertEqual(result, '{"total": 10}')
        self.assertIn("format", mock_post.call_args.kwargs["json"])

    @patch("llm_provider.requests.post")
    def test_ollama_empty_response(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"response": ""}
        mock_post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "returned no text"):
            generate("Say hello", provider="ollama")


class TestGenerateValidation(ProviderCallTestCase):

    def test_empty_prompt_is_rejected(self):
        with self.assertRaises(ValueError):
            generate("   ")

    def test_non_string_prompt_is_rejected(self):
        with self.assertRaises(ValueError):
            generate(None)

    @patch.dict("os.environ", {"LLM_TIMEOUT": "invalid"})
    def test_invalid_timeout_is_rejected(self):
        with self.assertRaises(ValueError):
            generate("Hello", provider="ollama")

    def test_unknown_provider_is_rejected(self):
        with self.assertRaises(ValueError):
            generate("Hello", provider="unknown")

    def test_structured_output_rejected_for_claude(self):
        with self.assertRaisesRegex(ValueError, "only by Ollama"):
            generate(
                "Hello",
                provider="claude",
                format={"type": "object"},
            )


class TestClaudeProvider(ProviderCallTestCase):

    def test_missing_api_key(self):
        with patch.dict(
            "os.environ",
            {"LLM_DIAGNOSTICS_PATH": str(self._log_path)},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "ANTHROPIC_API_KEY"):
                generate("Hello", provider="claude")

    @patch.dict(
        "os.environ",
        {"ANTHROPIC_API_KEY": "test-key"},
    )
    @patch("llm_provider.requests.post")
    def test_successful_claude_response(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": " there"},
            ]
        }
        mock_post.return_value = response

        result = generate("Say hello", provider="claude")

        self.assertEqual(result, "Hello there")
        self.assertEqual(mock_post.call_args.kwargs["json"]["temperature"], 0)

    @patch.dict(
        "os.environ",
        {"ANTHROPIC_API_KEY": "test-key"},
    )
    @patch("llm_provider.requests.post")
    def test_invalid_claude_content(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"content": "invalid"}
        mock_post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "unexpected response"):
            generate("Hello", provider="claude")


class TestGeminiProvider(ProviderCallTestCase):

    def test_missing_api_key(self):
        with patch.dict(
            "os.environ",
            {"LLM_DIAGNOSTICS_PATH": str(self._log_path)},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
                generate("Hello", provider="gemini")

    @patch.dict(
        "os.environ",
        {"GEMINI_API_KEY": "test-key"},
    )
    @patch("llm_provider.requests.post")
    def test_successful_gemini_response(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Hello"},
                            {"text": " there"},
                        ]
                    }
                }
            ]
        }
        mock_post.return_value = response

        result = generate("Say hello", provider="gemini")

        self.assertEqual(result, "Hello there")
        self.assertEqual(
            mock_post.call_args.kwargs["json"]["generationConfig"]["temperature"],
            0,
        )

    @patch.dict(
        "os.environ",
        {"GEMINI_API_KEY": "test-key"},
    )
    @patch("llm_provider.requests.post")
    def test_gemini_without_candidates(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"candidates": []}
        mock_post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "no candidates"):
            generate("Hello", provider="gemini")

    @patch.dict(
        "os.environ",
        {"GEMINI_API_KEY": "test-key"},
    )
    @patch("llm_provider.requests.post")
    def test_invalid_gemini_parts(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "candidates": [
                {"content": {"parts": "invalid"}}
            ]
        }
        mock_post.return_value = response

        with self.assertRaisesRegex(RuntimeError, "unexpected response"):
            generate("Hello", provider="gemini")


class TestProviderDiagnostics(unittest.TestCase):
    def setUp(self):
        self._log_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.log_path = Path(self._log_dir.name) / "calls.jsonl"
        self._log_env = patch.dict(
            "os.environ", {"LLM_DIAGNOSTICS_PATH": str(self.log_path)}
        )
        self._log_env.start()

    def tearDown(self):
        self._log_env.stop()
        self._log_dir.cleanup()

    def _records(self):
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines()]

    @patch("llm_provider.requests.post")
    def test_successful_call_logs_metadata_and_raw_output_only(self, mock_post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"response": "Model answer"}
        mock_post.return_value = response
        prompt = "PRIVATE FULL PROMPT; do not log this"

        self.assertEqual(generate(prompt, provider="ollama"), "Model answer")

        record = self._records()[0]
        serialized = json.dumps(record)
        self.assertEqual(record["provider"], "ollama")
        self.assertEqual(record["model"], "llama3.2:3b")
        self.assertEqual(record["status"], "success")
        self.assertEqual(record["raw_output"], "Model answer")
        self.assertEqual(record["validation_result"], "not_validated")
        self.assertIsInstance(record["latency_ms"], (int, float))
        self.assertIn("timestamp", record)
        self.assertNotIn(prompt, serialized)
        self.assertNotIn("prompt", record)

    @patch.dict("os.environ", {"ANTHROPIC_API_KEY": "secret-claude-key"})
    @patch("llm_provider.requests.post", side_effect=requests.ConnectionError())
    def test_failed_call_logs_failure_without_credentials_or_prompt(self, mock_post):
        prompt = "PRIVATE PROMPT CONTENT"
        with self.assertRaisesRegex(RuntimeError, "Could not connect"):
            generate(prompt, provider="claude")

        record = self._records()[0]
        serialized = json.dumps(record)
        self.assertEqual(record["status"], "failure")
        self.assertEqual(record["provider"], "claude")
        self.assertEqual(record["raw_output"], None)
        self.assertNotIn("secret-claude-key", serialized)
        self.assertNotIn(prompt, serialized)

    @patch("llm_provider.Path.open", side_effect=PermissionError("read only"))
    @patch("llm_provider.requests.post")
    def test_logging_failure_does_not_interrupt_generation(self, mock_post, mock_open):
        response = Mock()
        response.ok = True
        response.json.return_value = {"response": "Still works"}
        mock_post.return_value = response

        self.assertEqual(generate("short prompt", provider="ollama"), "Still works")

    @patch("llm_provider.requests.post")
    def test_validation_event_records_failure_type_without_exception_text(self, mock_post):
        from llm_provider import record_plan_validation

        response = Mock()
        response.ok = True
        response.json.return_value = {"response": "{}"}
        mock_post.return_value = response
        generate("private prompt", provider="ollama")
        record_plan_validation("failed", error_type="ValueError")

        records = self._records()
        validation = records[-1]
        self.assertEqual(validation["event"], "plan_validation")
        self.assertEqual(validation["validation_result"], "failed")
        self.assertEqual(validation["validation_failure_type"], "ValueError")
        self.assertEqual(validation["call_id"], records[0]["call_id"])
        self.assertNotIn("private prompt", json.dumps(records))

    @patch("llm_provider.requests.post")
    def test_concurrent_validation_events_stay_with_their_generation(self, mock_post):
        from llm_provider import record_plan_validation

        barrier = Barrier(2)

        def respond(*args, **kwargs):
            response = Mock()
            response.ok = True
            response.json.return_value = {
                "response": "output-" + kwargs["json"]["prompt"]
            }
            return response

        mock_post.side_effect = respond

        def run(prompt, status):
            output = generate(prompt, provider="ollama")
            barrier.wait(timeout=5)
            record_plan_validation(status, error_type="ValueError" if status == "failed" else None)
            return output

        with ThreadPoolExecutor(max_workers=2) as executor:
            outputs = list(executor.map(
                lambda args: run(*args),
                [("alpha", "passed"), ("beta", "failed")],
            ))

        self.assertEqual(set(outputs), {"output-alpha", "output-beta"})
        records = self._records()
        generated = {record["call_id"]: record["raw_output"] for record in records if "call_id" in record and "raw_output" in record}
        validations = {record["call_id"]: record["validation_result"] for record in records if record.get("event") == "plan_validation"}
        self.assertEqual(
            {generated[call_id]: validation for call_id, validation in validations.items()},
            {"output-alpha": "passed", "output-beta": "failed"},
        )


if __name__ == "__main__":
    unittest.main()

