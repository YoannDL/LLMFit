from __future__ import annotations

import os
import platform
import subprocess
from collections.abc import Callable

from llmfit.hardware import linux, macos, windows
from llmfit.hardware.models import GPUDevice, HardwareProfile

GPUProbe = Callable[[], list[GPUDevice]]


def detect_hardware(
    *,
    os_name: str | None = None,
    os_version: str | None = None,
    architecture: str | None = None,
    cpu_name: str | None = None,
    logical_cores: int | None = None,
    physical_cores: int | None = None,
    total_ram_bytes: int | None = None,
    gpu_probe: GPUProbe | None = None,
) -> HardwareProfile:
    detected_os = os_name or platform.system() or "Unknown"
    gpus = gpu_probe() if gpu_probe is not None else _probe_gpus(detected_os)
    accelerator = _select_accelerator(detected_os, gpus)
    warnings: list[str] = []

    if not gpus:
        warnings.append("No supported GPU was detected")
    if total_ram_bytes is None:
        total_ram_bytes = get_total_ram_bytes()
    if total_ram_bytes is None:
        warnings.append("Total system RAM could not be detected.")

    return HardwareProfile(
        os_name=detected_os,
        os_version=os_version or platform.release() or "Unknown",
        architecture=architecture or platform.machine() or "Unknown",
        cpu_name=cpu_name or get_cpu_name(),
        logical_cores=logical_cores or os.cpu_count() or 1,
        physical_cores=physical_cores,
        total_ram_bytes=total_ram_bytes,
        accelerator=accelerator,
        gpus=gpus,
        warnings=warnings,
    )


def get_cpu_name() -> str:
    name = platform.processor() or platform.uname().processor
    return name.strip() if name else "Unknown CPU"


def get_total_ram_bytes() -> int | None:
    if platform.system() == "Windows":
        return windows.get_total_ram_bytes()
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            return None
        if isinstance(pages, int) and isinstance(page_size, int):
            return pages * page_size
    return None


def run_text_command(command: list[str], timeout: int = 5) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _probe_gpus(os_name: str) -> list[GPUDevice]:
    if os_name == "Windows":
        return windows.probe_gpus(run_text_command)
    if os_name == "Linux":
        return linux.probe_gpus(run_text_command)
    if os_name == "Darwin":
        return macos.probe_gpus(run_text_command)
    return []


def _select_accelerator(os_name: str, gpus: list[GPUDevice]) -> str:
    accelerators = {gpu.accelerator for gpu in gpus if gpu.accelerator != "unknown"}
    for preferred in ("CUDA", "ROCm", "Metal"):
        if preferred in accelerators:
            return preferred
    if os_name == "Darwin" and gpus:
        return "Metal"
    return "CPU-only"
