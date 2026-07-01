from __future__ import annotations

from rich.console import Console
from rich.table import Table

from llmfit.hardware.detect import detect_hardware
from llmfit.hardware.models import HardwareProfile, format_bytes


def scan_command() -> None:
    profile = detect_hardware()
    render_hardware_profile(profile)


def render_hardware_profile(profile: HardwareProfile, console: Console | None = None) -> None:
    output = console or Console()
    table = Table(title="Hardware Profile")
    table.add_column("Field", style="cyan")
    table.add_column("Value")

    table.add_row("OS", f"{profile.os_name} {profile.os_version}".strip())
    table.add_row("Architecture", profile.architecture)
    table.add_row("CPU", profile.cpu_name)
    table.add_row("Logical cores", str(profile.logical_cores))
    table.add_row("Physical cores", str(profile.physical_cores or "unknown"))
    table.add_row("RAM", format_bytes(profile.total_ram_bytes))
    table.add_row("Accelerator", profile.accelerator)
    table.add_row("Best VRAM", format_bytes(profile.best_vram_bytes))
    output.print(table)

    if profile.gpus:
        gpu_table = Table(title="Detected GPUs")
        gpu_table.add_column("Name", style="cyan")
        gpu_table.add_column("Vendor")
        gpu_table.add_column("VRAM")
        gpu_table.add_column("Accelerator")
        gpu_table.add_column("Source")
        for gpu in profile.gpus:
            gpu_table.add_row(
                gpu.name,
                gpu.vendor,
                format_bytes(gpu.vram_bytes),
                gpu.accelerator,
                gpu.source,
            )
        output.print(gpu_table)

    for warning in profile.warnings:
        output.print(f"[yellow]Warning:[/yellow] {warning}")
