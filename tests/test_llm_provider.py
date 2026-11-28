
import unittest
from unittest.mock import patch, Mock
import requests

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


class TestOllamaProvider(unittest.TestCase):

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


class TestGenerateValidation(unittest.TestCase):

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


class TestClaudeProvider(unittest.TestCase):

    @patch.dict("os.environ", {}, clear=True)
    def test_missing_api_key(self):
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


class TestGeminiProvider(unittest.TestCase):

    @patch.dict("os.environ", {}, clear=True)
    def test_missing_api_key(self):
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


if __name__ == "__main__":
    unittest.main()

