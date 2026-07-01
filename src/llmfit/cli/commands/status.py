from __future__ import annotations

from rich.console import Console
from rich.table import Table

from llmfit.backends.base import BackendMissingError
from llmfit.backends.llama_cpp import LlamaCppBackend
from llmfit.backends.ollama import OllamaBackend
from llmfit.benchmark.results import load_benchmark_results
from llmfit.config.paths import get_app_paths
from llmfit.hardware.detect import detect_hardware
from llmfit.hardware.models import format_bytes
from llmfit.models.registry import ModelRegistry


def status_command() -> None:
    paths = get_app_paths()
    hardware = detect_hardware()
    registry = ModelRegistry(paths.registry_path)
    models = [registry.get_by_number(index) for index in range(1, 6)]
    models = [model for model in models if model is not None]
    benchmarks = load_benchmark_results(paths.benchmarks_path)
    latest_benchmark = sorted(benchmarks, key=lambda item: item.created_at, reverse=True)[:1]

    console = Console(width=160)
    console.print("[bold]LLMFit Status[/bold]")
    console.print(f"Hardware: {format_bytes(hardware.total_ram_bytes)} RAM, {hardware.accelerator}")
    console.print(f"Ollama: {_ollama_status()}")
    console.print(f"llama.cpp: {_llama_cpp_status()}")
    console.print(f"Downloaded models: {len(registry.list_models())}")
    console.print()

    if models:
        table = Table(title="Recent Models")
        table.add_column("#", justify="right")
        table.add_column("Model")
        table.add_column("Quant")
        table.add_column("Size")
        for index, model in enumerate(models, start=1):
            table.add_row(
                str(index),
                model.filename,
                f"{model.quantization} ({model.source})",
                format_bytes(model.size_bytes),
            )
        console.print(table)
    else:
        console.print("No downloaded models yet.")

    if latest_benchmark:
        result = latest_benchmark[0]
        speed = (
            "unknown"
            if result.tokens_per_second is None
            else f"{result.tokens_per_second:.2f} tok/s"
        )
        console.print(f"Last benchmark: {speed}")
    else:
        console.print("Last benchmark: none")

    console.print()
    console.print("[bold]Next:[/bold]")
    if models:
        console.print("  llmfit run 1      run your most recent model")
        if models[0].source == "ollama":
            console.print("  Use Hugging Face + llama.cpp for benchmarking.")
        else:
            console.print("  llmfit bench 1    benchmark your most recent model")
    else:
        console.print("  llmfit find       get model recommendations for this PC")
        console.print("  llmfit get 1      download the first recommendation")


def _ollama_status() -> str:
    return "ready" if OllamaBackend().is_available() else "not found"


def _llama_cpp_status() -> str:
    try:
        LlamaCppBackend().resolve_executable()
    except (BackendMissingError, RuntimeError):
        return "not found"
    return "ready"
