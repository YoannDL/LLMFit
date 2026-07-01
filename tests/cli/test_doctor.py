from typer.testing import CliRunner

from llmfit.cli.app import app
from llmfit.hardware.models import HardwareProfile


def _profile() -> HardwareProfile:
    return HardwareProfile(
        os_name="TestOS",
        os_version="1.0",
        architecture="x86_64",
        cpu_name="Test CPU",
        logical_cores=8,
        physical_cores=4,
        total_ram_bytes=16 * 1024**3,
        accelerator="CPU-only",
        gpus=[],
    )


def test_doctor_reports_python_paths_network_and_runtime_status(monkeypatch, tmp_path) -> None:
    class FakeOllama:
        def is_available(self):
            return True

        def resolve_executable(self):
            return "ollama"

    class FakeLlamaCpp:
        def resolve_executable(self):
            return "llama-cli"

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("llmfit.cli.commands.doctor.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.doctor.OllamaBackend", lambda: FakeOllama())
    monkeypatch.setattr("llmfit.cli.commands.doctor.LlamaCppBackend", lambda: FakeLlamaCpp())
    monkeypatch.setattr(
        "llmfit.cli.commands.doctor.check_huggingface_access",
        lambda: (True, "reachable"),
    )

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert "LLMFit Doctor" in result.stdout
    assert "Python:" in result.stdout
    assert "Data directory:" in result.stdout
    assert "Models directory:" in result.stdout
    assert "Hugging Face: reachable" in result.stdout
    assert "Ollama: ready" in result.stdout
    assert "llama.cpp: ready" in result.stdout
    assert "llmfit start" in result.stdout
