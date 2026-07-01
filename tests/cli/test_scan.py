from typer.testing import CliRunner

from llmfit.cli.app import app
from llmfit.hardware.models import HardwareProfile


def test_scan_renders_detected_hardware(monkeypatch) -> None:
    profile = HardwareProfile(
        os_name="TestOS",
        os_version="1.0",
        architecture="x86_64",
        cpu_name="Test CPU",
        logical_cores=8,
        physical_cores=4,
        total_ram_bytes=16 * 1024**3,
        accelerator="CPU-only",
        gpus=[],
        warnings=["No supported GPU was detected"],
    )
    monkeypatch.setattr("llmfit.cli.commands.scan.detect_hardware", lambda: profile)

    result = CliRunner().invoke(app, ["check"])

    assert result.exit_code == 0
    assert "Test CPU" in result.stdout
    assert "16.0 GiB" in result.stdout
    assert "CPU-only" in result.stdout
    assert "No supported GPU was detected" in result.stdout
