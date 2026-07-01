from llmfit.hardware.detect import detect_hardware
from llmfit.hardware.models import GPUDevice, format_bytes


def test_format_bytes_uses_binary_units() -> None:
    assert format_bytes(16 * 1024**3) == "16.0 GiB"
    assert format_bytes(1536 * 1024**2) == "1.5 GiB"
    assert format_bytes(None) == "unknown"


def test_detect_hardware_returns_cpu_only_profile_when_probe_finds_no_gpu() -> None:
    profile = detect_hardware(
        os_name="TestOS",
        os_version="1.0",
        architecture="x86_64",
        cpu_name="Test CPU",
        logical_cores=8,
        physical_cores=4,
        total_ram_bytes=32 * 1024**3,
        gpu_probe=lambda: [],
    )

    assert profile.os_name == "TestOS"
    assert profile.cpu_name == "Test CPU"
    assert profile.total_ram_bytes == 32 * 1024**3
    assert profile.accelerator == "CPU-only"
    assert profile.gpus == []
    assert "No supported GPU was detected" in profile.warnings


def test_detect_hardware_prefers_cuda_when_nvidia_gpu_is_present() -> None:
    profile = detect_hardware(
        os_name="TestOS",
        os_version="1.0",
        architecture="x86_64",
        cpu_name="Test CPU",
        logical_cores=12,
        physical_cores=6,
        total_ram_bytes=64 * 1024**3,
        gpu_probe=lambda: [
            GPUDevice(
                name="NVIDIA RTX 4060",
                vendor="NVIDIA",
                vram_bytes=8 * 1024**3,
                accelerator="CUDA",
                source="fixture",
            )
        ],
    )

    assert profile.accelerator == "CUDA"
    assert profile.best_vram_bytes == 8 * 1024**3
    assert profile.warnings == []
