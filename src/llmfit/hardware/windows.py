from __future__ import annotations

import csv
import ctypes
from collections.abc import Callable

from llmfit.hardware.models import GPUDevice

CommandRunner = Callable[[list[str]], str | None]


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_total_ram_bytes() -> int | None:
    try:
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
    except (AttributeError, OSError):
        return None
    return None


def probe_gpus(command_runner: CommandRunner) -> list[GPUDevice]:
    nvidia = _probe_nvidia_smi(command_runner)
    if nvidia:
        return nvidia
    return _probe_wmic(command_runner)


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
        name = row[0].strip()
        memory_mib = _safe_int(row[1].strip())
        devices.append(
            GPUDevice(
                name=name,
                vendor="NVIDIA",
                vram_bytes=memory_mib * 1024**2 if memory_mib is not None else None,
                accelerator="CUDA",
                source="nvidia-smi",
            )
        )
    return devices


def _probe_wmic(command_runner: CommandRunner) -> list[GPUDevice]:
    output = command_runner(["wmic", "path", "win32_VideoController", "get", "name,AdapterRAM"])
    if not output:
        return []

    devices: list[GPUDevice] = []
    for line in output.splitlines()[1:]:
        text = line.strip()
        if not text:
            continue
        parts = text.rsplit(" ", 1)
        name = parts[0].strip()
        vram = _safe_int(parts[1]) if len(parts) > 1 else None
        devices.append(
            GPUDevice(
                name=name,
                vendor=_vendor_from_name(name),
                vram_bytes=vram,
                accelerator=_accelerator_from_name(name),
                source="wmic",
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
    if "amd" in lower or "radeon" in lower:
        return "AMD"
    if "intel" in lower:
        return "Intel"
    return "unknown"


def _accelerator_from_name(name: str) -> str:
    lower = name.lower()
    if "nvidia" in lower:
        return "CUDA"
    if "amd" in lower or "radeon" in lower:
        return "ROCm"
    return "unknown"
