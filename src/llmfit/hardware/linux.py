from __future__ import annotations

import csv
from collections.abc import Callable

from llmfit.hardware.models import GPUDevice

CommandRunner = Callable[[list[str]], str | None]


def probe_gpus(command_runner: CommandRunner) -> list[GPUDevice]:
    nvidia = _probe_nvidia_smi(command_runner)
    if nvidia:
        return nvidia
    return _probe_lspci(command_runner)


def _probe_nvidia_smi(command_runner: CommandRunner) -> list[GPUDevice]:
    output = command_runner(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return []
    devices: list[GPUDevice] = []
    for row in csv.reader(output.splitlines()):
        if len(row) < 2:
            continue
        memory_mib = _safe_int(row[1].strip())
        devices.append(
            GPUDevice(
                name=row[0].strip(),
                vendor="NVIDIA",
                vram_bytes=memory_mib * 1024**2 if memory_mib is not None else None,
                accelerator="CUDA",
                source="nvidia-smi",
            )
        )
    return devices


def _probe_lspci(command_runner: CommandRunner) -> list[GPUDevice]:
    output = command_runner(["lspci"])
    if not output:
        return []
    devices: list[GPUDevice] = []
    for line in output.splitlines():
        lower = line.lower()
        if "vga compatible controller" not in lower and "3d controller" not in lower:
            continue
        vendor = _vendor_from_name(line)
        devices.append(
            GPUDevice(
                name=line.split(":", 2)[-1].strip(),
                vendor=vendor,
                accelerator="ROCm" if vendor == "AMD" else "unknown",
                source="lspci",
            )
        )
    return devices


def _safe_int(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def _vendor_from_name(name: str) -> str:
    lower = name.lower()
    if "nvidia" in lower:
        return "NVIDIA"
    if "amd" in lower or "advanced micro devices" in lower or "radeon" in lower:
        return "AMD"
    if "intel" in lower:
        return "Intel"
    return "unknown"
