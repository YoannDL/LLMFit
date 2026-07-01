from pathlib import Path

from typer.testing import CliRunner

from llmfit.backends.base import BackendMissingError, BackendResult
from llmfit.cli.app import app
from llmfit.models.registry import DownloadedModel, ModelRegistry


def test_run_command_executes_local_model_with_prompt(monkeypatch, tmp_path) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"model")

    class FakeBackend:
        def __init__(self, executable=None):
            assert executable is None

        def run_model(self, *, model_path, settings, prompt, n_predict, interactive):
            assert model_path == Path(model_path)
            assert prompt == "Hello"
            assert n_predict == 16
            assert interactive is False
            return BackendResult(
                command=["llama-cli", "-m", str(model_path)],
                returncode=0,
                stdout="hello back",
                stderr="",
                elapsed_seconds=0.1,
            )

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("llmfit.cli.commands.run.LlamaCppBackend", FakeBackend)

    result = CliRunner().invoke(
        app,
        ["run", str(model_path), "--prompt", "Hello", "--n-predict", "16"],
    )

    assert result.exit_code == 0
    assert "hello back" in result.stdout
    assert "llama-cli" in result.stdout


def test_run_command_accepts_recent_model_number(monkeypatch, tmp_path) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"model")
    home = tmp_path / "home"
    registry = ModelRegistry(home / "registry.json")
    registry.add(
        DownloadedModel.create(
            repo_id="org/model",
            filename="model.gguf",
            local_path=model_path,
            size_bytes=5,
            quantization="unknown",
        )
    )

    class FakeBackend:
        def __init__(self, executable=None):
            assert executable is None

        def run_model(self, *, model_path, settings, prompt, n_predict, interactive):
            assert model_path == Path(model_path)
            assert prompt == "Hello"
            return BackendResult(
                command=["llama-cli", "-m", str(model_path)],
                returncode=0,
                stdout="hello back",
                stderr="",
                elapsed_seconds=0.1,
            )

    monkeypatch.setenv("LLMFIT_HOME", str(home))
    monkeypatch.setattr("llmfit.cli.commands.run.LlamaCppBackend", FakeBackend)

    result = CliRunner().invoke(app, ["run", "1", "--prompt", "Hello"])

    assert result.exit_code == 0
    assert "hello back" in result.stdout


def test_run_command_uses_ollama_for_ollama_registry_entry(monkeypatch, tmp_path) -> None:
    home = tmp_path / "home"
    registry = ModelRegistry(home / "registry.json")
    registry.add(
        DownloadedModel.create_ollama(
            repo_id="ollama/llama3.2:3b",
            filename="llama3.2:3b",
            ollama_model="llama3.2:3b",
            size_bytes=0,
            quantization="managed",
        )
    )

    class FakeOllama:
        def run_model(self, *, model_name, prompt):
            assert model_name == "llama3.2:3b"
            assert prompt == "Hello"
            return BackendResult(
                command=["ollama", "run", "llama3.2:3b", "Hello"],
                returncode=0,
                stdout="hello from ollama",
                stderr="",
                elapsed_seconds=0.1,
            )

    class FailingLlamaCppBackend:
        def __init__(self, executable=None):
            raise AssertionError("llama.cpp should not run Ollama registry entries")

    monkeypatch.setenv("LLMFIT_HOME", str(home))
    monkeypatch.setattr("llmfit.cli.commands.run.OllamaBackend", lambda: FakeOllama())
    monkeypatch.setattr("llmfit.cli.commands.run.LlamaCppBackend", FailingLlamaCppBackend)

    result = CliRunner().invoke(app, ["run", "1", "--prompt", "Hello"])

    assert result.exit_code == 0
    assert "hello from ollama" in result.stdout
    assert "ollama run llama3.2:3b" in result.stdout


def test_run_command_shows_runtime_setup_guidance_when_llama_cpp_is_missing(
    monkeypatch, tmp_path
) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"model")

    class MissingBackend:
        def __init__(self, executable=None):
            assert executable is None

        def run_model(self, *, model_path, settings, prompt, n_predict, interactive):
            raise BackendMissingError("llama.cpp executable was not found")

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("llmfit.cli.commands.run.LlamaCppBackend", MissingBackend)

    result = CliRunner().invoke(app, ["run", str(model_path), "--prompt", "Hello"])

    assert result.exit_code == 1
    assert "Install Ollama" in result.stdout
    assert "LLMFIT_LLAMA_CPP" in result.stdout
