from typer.testing import CliRunner

from llmfit.backends.base import BackendMissingError, BackendResult
from llmfit.cli.app import app
from llmfit.models.registry import DownloadedModel, ModelRegistry


def test_benchmark_command_runs_backend_and_stores_result(monkeypatch, tmp_path) -> None:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"model")

    class FakeBackend:
        def __init__(self, executable=None):
            assert executable is None

        def run_model(self, *, model_path, settings, prompt, n_predict, interactive):
            return BackendResult(
                command=["llama-cli", "-m", str(model_path)],
                returncode=0,
                stdout="eval time = 3000 ms / 128 runs (23.42 tokens per second)",
                stderr="",
                elapsed_seconds=3.0,
            )

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("llmfit.cli.commands.benchmark.LlamaCppBackend", FakeBackend)

    result = CliRunner().invoke(app, ["benchmark", str(model_path), "--n-predict", "32"])

    assert result.exit_code == 0
    assert "23.42" in result.stdout
    assert (tmp_path / "home" / "benchmarks.json").is_file()


def test_bench_command_accepts_recent_model_number(monkeypatch, tmp_path) -> None:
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
            return BackendResult(
                command=["llama-cli", "-m", str(model_path)],
                returncode=0,
                stdout="eval time = 3000 ms / 128 runs (23.42 tokens per second)",
                stderr="",
                elapsed_seconds=3.0,
            )

    monkeypatch.setenv("LLMFIT_HOME", str(home))
    monkeypatch.setattr("llmfit.cli.commands.benchmark.LlamaCppBackend", FakeBackend)

    result = CliRunner().invoke(app, ["bench", "1", "--n-predict", "32"])

    assert result.exit_code == 0
    assert "23.42" in result.stdout
    assert (home / "benchmarks.json").is_file()


def test_benchmark_command_shows_runtime_setup_guidance_when_llama_cpp_is_missing(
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
    monkeypatch.setattr("llmfit.cli.commands.benchmark.LlamaCppBackend", MissingBackend)

    result = CliRunner().invoke(app, ["bench", str(model_path)])

    assert result.exit_code == 1
    assert "Install Ollama" in result.stdout
    assert "LLMFIT_LLAMA_CPP" in result.stdout
