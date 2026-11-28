"""Small provider adapter for Ollama, Anthropic Claude, and Google Gemini.

Configure LLM_PROVIDER and the matching API key in the environment. API keys
are never stored in the source tree.
"""
import os

import requests


def _positive_int_env(name, default, minimum=1):
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _post_json(url, *, provider, timeout, **kwargs):
    try:
        response = requests.post(url, timeout=timeout, **kwargs)
    except requests.Timeout as exc:
        raise RuntimeError(f"{provider} request timed out after {timeout} seconds.") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not connect to {provider}.") from exc

    if not response.ok:
        # Avoid forwarding response URLs/bodies, which may contain credentials.
        raise RuntimeError(f"{provider} returned HTTP {response.status_code}.")
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(f"{provider} returned an invalid JSON response.") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{provider} returned an unexpected response format.")
    return payload


def _nonempty_text(text, provider):
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"{provider} returned no text. Check the model response and configuration.")
    return text.strip()



def generate(prompt, provider=None, format=None):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
    timeout = _positive_int_env("LLM_TIMEOUT", 90)

    if provider == "ollama":
        request_data = {
            "model": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            "prompt": prompt,
            "stream": False,
        }

        if format is not None:
            request_data["format"] = format

        payload = _post_json(
            os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate"),
            provider="Ollama",
            timeout=timeout,
            json=request_data,
        )
        return _nonempty_text(payload.get("response"), "Ollama")

    if format is not None:
        raise ValueError(
            "Structured output format is currently supported only by Ollama."
        )

        return _nonempty_text(payload.get("response"), "Ollama")

    if provider == "claude":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY to use Claude.")
        payload = _post_json(
            "https://api.anthropic.com/v1/messages",
            provider="Claude",
            timeout=timeout,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
                "max_tokens": _positive_int_env("LLM_MAX_TOKENS", 1024),
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        blocks = payload.get("content")
        if not isinstance(blocks, list):
            raise RuntimeError("Claude returned an unexpected response format.")
        text = "".join(
            block["text"]
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
        return _nonempty_text(text, "Claude")

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY to use Gemini.")
        model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        payload = _post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            provider="Gemini",
            timeout=timeout,
            headers={"x-goog-api-key": api_key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
        )
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
            raise RuntimeError("Gemini returned no candidates. The prompt may have been blocked or the model may be unavailable.")
        content = candidates[0].get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise RuntimeError("Gemini returned an unexpected response format.")
        text = "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        return _nonempty_text(text, "Gemini")

    raise ValueError("LLM_PROVIDER must be 'ollama', 'claude', or 'gemini'.")
