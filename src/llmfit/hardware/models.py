from __future__ import annotations

from dataclasses import dataclass, field


def format_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    if value < 0:
        return "unknown"

    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(amount)} B"
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} TiB"


@dataclass(frozen=True)
class GPUDevice:
    name: str
    vendor: str
    vram_bytes: int | None = None
    accelerator: str = "unknown"
    source: str = "unknown"


@dataclass(frozen=True)
class HardwareProfile:
    os_name: str
    os_version: str
    architecture: str
    cpu_name: str
    logical_cores: int
    physical_cores: int | None
    total_ram_bytes: int | None
    accelerator: str
    gpus: list[GPUDevice] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def best_vram_bytes(self) -> int | None:
        values = [gpu.vram_bytes for gpu in self.gpus if gpu.vram_bytes is not None]
        if not values:
            return None
        return max(values)

    @property
    def total_ram_display(self) -> str:
        return format_bytes(self.total_ram_bytes)

    @property
    def best_vram_display(self) -> str:
        return format_bytes(self.best_vram_bytes)
