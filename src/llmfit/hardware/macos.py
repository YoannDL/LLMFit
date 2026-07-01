from __future__ import annotations

import re
from collections.abc import Callable

from llmfit.hardware.models import GPUDevice

CommandRunner = Callable[[list[str]], str | None]


def probe_gpus(command_runner: CommandRunner) -> list[GPUDevice]:
    output = command_runner(["system_profiler", "SPDisplaysDataType"])
    if not output:
        return []
    devices: list[GPUDevice] = []
    current_name: str | None = None
    current_vram: int | None = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("Chipset Model:"):
            if current_name:
                devices.append(_device(current_name, current_vram))
            current_name = line.split(":", 1)[1].strip()
            current_vram = None
        elif line.startswith("VRAM") and current_name:
            current_vram = _parse_vram(line)
    if current_name:
        devices.append(_device(current_name, current_vram))
    return devices


def _device(name: str, vram_bytes: int | None) -> GPUDevice:
    return GPUDevice(
        name=name,
        vendor=_vendor_from_name(name),
        vram_bytes=vram_bytes,
        accelerator="Metal",
        source="system_profiler",
    )


def _parse_vram(line: str) -> int | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(GB|MB)", line, flags=re.IGNORECASE)
    if not match:
        return None
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "gb":
        return int(amount * 1024**3)
    return int(amount * 1024**2)


def _vendor_from_name(name: str) -> str:
    lower = name.lower()
    if "apple" in lower:
        return "Apple"
    if "amd" in lower or "radeon" in lower:
        return "AMD"
    if "intel" in lower:
        return "Intel"
    return "unknown"
