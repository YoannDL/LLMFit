from typer.testing import CliRunner

from llmfit.benchmark.results import BenchmarkResult, append_benchmark_result
from llmfit.cli.app import app
from llmfit.hardware.models import HardwareProfile
from llmfit.models.gguf import parse_gguf_file
from llmfit.models.registry import DownloadedModel, ModelRegistry


def _profile() -> HardwareProfile:
    return HardwareProfile(
        os_name="TestOS",
        os_version="1.0",
        architecture="x86_64",
        cpu_name="Test CPU",
        logical_cores=8,
        physical_cores=4,
        total_ram_bytes=32 * 1024**3,
        accelerator="CPU-only",
        gpus=[],
    )


def test_start_command_guides_first_run(monkeypatch, tmp_path) -> None:
    model = parse_gguf_file(
        "unsloth/Qwen3.5-9B-GGUF",
        "Qwen3.5-9B-Q5_K_M.gguf",
        6_100_000_000,
        downloads=900_000,
    )

    class FakeSource:
        def search_gguf_files(self, query: str, max_results: int):
            assert query == "instruct"
            assert max_results == 5
            return [model]

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.search.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.search.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(app, ["start"])

    assert result.exit_code == 0
    assert "Step 1" in result.stdout
    assert "Step 2" in result.stdout
    assert "Recommended models for this PC" in result.stdout
    assert "llmfit show 1" in result.stdout
    assert "llmfit get 1" in result.stdout


def test_status_command_shows_local_dashboard(monkeypatch, tmp_path) -> None:
    home = tmp_path / "home"
    model_path = tmp_path / "models" / "qwen.gguf"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"model")
    registry = ModelRegistry(home / "registry.json")
    registry.add(
        DownloadedModel.create(
            repo_id="unsloth/Qwen3.5-9B-GGUF",
            filename="Qwen3.5-9B-Q5_K_M.gguf",
            local_path=model_path,
            size_bytes=6_100_000_000,
            quantization="Q5_K_M",
            downloaded_at="2026-01-02T00:00:00+00:00",
        )
    )
    append_benchmark_result(
        home / "benchmarks.json",
        BenchmarkResult.create(
            model=str(model_path),
            backend="llama.cpp",
            command=["llama-cli"],
            context_size=4096,
            generated_tokens=128,
            tokens_per_second=12.5,
            succeeded=True,
            elapsed_seconds=10.0,
        ),
    )

    monkeypatch.setenv("LLMFIT_HOME", str(home))
    monkeypatch.setattr("llmfit.cli.commands.status.detect_hardware", _profile)

    result = CliRunner().invoke(app, ["status"])

    assert result.exit_code == 0
    assert "LLMFit Status" in result.stdout
    assert "32.0 GiB RAM" in result.stdout
    assert "Downloaded models" in result.stdout
    assert "Qwen3.5-9B-Q5_K_M.gguf" in result.stdout
    assert "12.50 tok/s" in result.stdout
    assert "llmfit run 1" in result.stdout


def test_status_command_shows_runtime_guidance(monkeypatch, tmp_path) -> None:
    home = tmp_path / "home"

    class FakeOllama:
        def is_available(self):
            return True

    class FakeLlamaCpp:
        def resolve_executable(self):
            raise RuntimeError("missing")

    monkeypatch.setenv("LLMFIT_HOME", str(home))
    monkeypatch.setattr("llmfit.cli.commands.status.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.status.OllamaBackend", lambda: FakeOllama())
    monkeypatch.setattr("llmfit.cli.commands.status.LlamaCppBackend", lambda: FakeLlamaCpp())

    result = CliRunner().invoke(app, ["status"])

    assert result.exit_code == 0
    assert "Ollama: ready" in result.stdout
    assert "llama.cpp: not found" in result.stdout
    assert "llmfit get 1" in result.stdout


def test_status_command_does_not_suggest_benchmark_for_ollama_model(monkeypatch, tmp_path) -> None:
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
        def is_available(self):
            return True

    class FakeLlamaCpp:
        def resolve_executable(self):
            raise RuntimeError("missing")

    monkeypatch.setenv("LLMFIT_HOME", str(home))
    monkeypatch.setattr("llmfit.cli.commands.status.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.status.OllamaBackend", lambda: FakeOllama())
    monkeypatch.setattr("llmfit.cli.commands.status.LlamaCppBackend", lambda: FakeLlamaCpp())

    result = CliRunner().invoke(app, ["status"])

    assert result.exit_code == 0
    assert "llmfit run 1" in result.stdout
    assert "llmfit bench 1" not in result.stdout
    assert "Use Hugging Face + llama.cpp for benchmarking" in result.stdout
