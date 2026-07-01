from llmfit.backends.base import BackendMissingError
from llmfit.backends.ollama import OllamaBackend


def test_ollama_backend_builds_pull_and_run_commands() -> None:
    backend = OllamaBackend(executable="ollama")

    assert backend.build_pull_command("llama3.2:3b") == ["ollama", "pull", "llama3.2:3b"]
    assert backend.build_run_command("llama3.2:3b", prompt="Hello") == [
        "ollama",
        "run",
        "llama3.2:3b",
        "Hello",
    ]
    assert backend.build_run_command("llama3.2:3b", prompt=None) == [
        "ollama",
        "run",
        "llama3.2:3b",
    ]


def test_ollama_backend_reports_missing_executable() -> None:
    backend = OllamaBackend(executable=None, executable_resolver=lambda: None)

    try:
        backend.resolve_executable()
    except BackendMissingError as exc:
        assert "Ollama was not found" in str(exc)
    else:
        raise AssertionError("expected missing Ollama executable")
