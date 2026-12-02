"""Small provider adapter for Ollama, Anthropic Claude, and Google Gemini.

Configure LLM_PROVIDER and the matching API key in the environment. API keys
are never stored in the source tree.
"""
from datetime import datetime, timezone
from contextvars import ContextVar
import json
import os
from pathlib import Path
import threading
import time
import uuid

import requests


_DIAGNOSTIC_CALL = ContextVar("llm_diagnostic_call", default=None)
_BENCHMARK_CONTEXT = ContextVar("llm_benchmark_context", default=None)

_DIAGNOSTIC_LOCK = threading.Lock()


def set_benchmark_context(benchmark_id=None, dataset=None):
    """Attach benchmark identity to provider diagnostics."""
    return _BENCHMARK_CONTEXT.set({
        "benchmark_id": benchmark_id,
        "dataset": dataset,
    })


def reset_benchmark_context(token):
    """Restore the previous benchmark diagnostic context."""
    _BENCHMARK_CONTEXT.reset(token)


def classify_provider_error(exc):
    """Return a safe, consistent provider error category."""
    message = str(exc).lower()

    if isinstance(exc, requests.Timeout) or "timed out" in message:
        return "timeout"

    if isinstance(exc, requests.ConnectionError) or "could not connect" in message:
        return "connection"

    if "http " in message:
        return "http_status"

    if "invalid json" in message or "unexpected response format" in message:
        return "invalid_json"

    if "returned no text" in message:
        return "empty_response"

    return "other"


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



def _diagnostic_model(provider):
    return {
        "ollama": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        "claude": os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
        "gemini": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    }.get(provider)


def _write_diagnostic(record, path=None):
    """Append one safe provider diagnostic without affecting generation."""
    try:
        path = Path(path or os.getenv("LLM_DIAGNOSTICS_PATH", "logs/llm_provider.jsonl"))
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _DIAGNOSTIC_LOCK:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(line)
    except Exception:
        # Diagnostics are best effort and must never block a query.
        pass


def _float_env(name, default, minimum=0.0):
    raw_value = os.getenv(name, str(default))
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _integer_env(name, default, minimum=0):
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def record_plan_validation(result, error_type=None):
    """Append a validation event for this context's latest generation call."""
    if result not in {"passed", "failed", "not_validated"}:
        return
    diagnostic_call = _DIAGNOSTIC_CALL.get()
    if not diagnostic_call:
        return

    failure_type = None
    if result == "failed" and isinstance(error_type, str):
        # Store only a type token, never exception text or dataset values.
        if error_type.replace("_", "").isalnum():
            failure_type = error_type

    call_id, log_path = diagnostic_call
    benchmark_context = _BENCHMARK_CONTEXT.get() or {}

    _write_diagnostic({
        "event": "plan_validation",
        "call_id": call_id,
        "benchmark_id": benchmark_context.get("benchmark_id"),
        "dataset": benchmark_context.get("dataset"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "validation_result": result,
        "validation_failure_type": failure_type,
    }, path=log_path)


def generate(prompt, provider=None, format=None):
    resolved_provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
    started = time.perf_counter()
    captured = {"raw_output": None}
    call_id = uuid.uuid4().hex
    log_path = os.getenv("LLM_DIAGNOSTICS_PATH", "logs/llm_provider.jsonl")
    benchmark_context = _BENCHMARK_CONTEXT.get() or {}

    _DIAGNOSTIC_CALL.set((call_id, log_path))
    try:
        result = _generate(prompt, provider=resolved_provider, format=format, _captured=captured)
    except Exception as exc:
        _write_diagnostic({
            "provider": resolved_provider,
            "call_id": call_id,
            "benchmark_id": benchmark_context.get("benchmark_id"),
            "dataset": benchmark_context.get("dataset"),
            "model": _diagnostic_model(resolved_provider),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "raw_output": captured["raw_output"],
            "status": "failure",
            "error_type": type(exc).__name__,
            "error_subtype": classify_provider_error(exc),
            "validation_result": "not_validated",
        }, path=log_path)
        raise

    _write_diagnostic({
        "provider": resolved_provider,
        "call_id": call_id,
        "benchmark_id": benchmark_context.get("benchmark_id"),
        "dataset": benchmark_context.get("dataset"),
        "model": _diagnostic_model(resolved_provider),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "raw_output": captured["raw_output"],
        "status": "success",
        "validation_result": "not_validated",
    }, path=log_path)
    return result


def _generate(prompt, provider=None, format=None, _captured=None):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
    timeout = _positive_int_env("LLM_TIMEOUT", 90)

    if provider == "ollama":
        request_data = {
            "model": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": _float_env("OLLAMA_TEMPERATURE", 0),
                "seed": _integer_env("OLLAMA_SEED", 42),
                "num_ctx": _positive_int_env("OLLAMA_NUM_CTX", 8192),
                "num_predict": _positive_int_env("OLLAMA_NUM_PREDICT", 1024),
            },
        }

        if format is not None:
            request_data["format"] = format

        payload = _post_json(
            os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate"),
            provider="Ollama",
            timeout=timeout,
            json=request_data,
        )
        text = payload.get("response")
        if _captured is not None:
            _captured["raw_output"] = text
        return _nonempty_text(text, "Ollama")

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
                "temperature": 0,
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
        if _captured is not None:
            _captured["raw_output"] = text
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
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0},
            },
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
        if _captured is not None:
            _captured["raw_output"] = text
        return _nonempty_text(text, "Gemini")

    raise ValueError("LLM_PROVIDER must be 'ollama', 'claude', or 'gemini'.")
