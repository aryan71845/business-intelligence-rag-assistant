
import pytest

from evaluation import run_frozen_heldout as runner


def test_ollama_preflight_fails_when_server_is_unreachable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise runner.urllib.error.URLError("Connection refused")

    monkeypatch.setattr(runner.urllib.request, "urlopen", unavailable)

    with pytest.raises(RuntimeError, match="Ollama preflight failed"):
        runner._preflight_ollama()


def test_ollama_preflight_fails_when_model_is_missing(monkeypatch):
    class MockResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b'{"models": [{"name": "another-model"}]}'

    monkeypatch.setattr(
        runner.urllib.request,
        "urlopen",
        lambda *args, **kwargs: MockResponse(),
    )
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")

    with pytest.raises(RuntimeError, match="model 'llama3.2:3b' is not installed"):
        runner._preflight_ollama()


def test_dry_run_skips_ollama_preflight(monkeypatch):
    def unexpected_preflight():
        pytest.fail("Ollama preflight must not run during dry-run")

    monkeypatch.setattr(runner, "_preflight_ollama", unexpected_preflight)

    # Stop immediately after the preflight decision, without loading
    # benchmark files or invoking the actual pipeline.
    def stop_before_benchmark(*args, **kwargs):
        raise RuntimeError("Reached benchmark loading")

    monkeypatch.setattr(runner, "_load_json", stop_before_benchmark)

    with pytest.raises(RuntimeError, match="Reached benchmark loading"):
        runner.run(provider="ollama", dry_run=True)
