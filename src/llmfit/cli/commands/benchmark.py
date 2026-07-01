from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from llmfit.backends.base import BackendMissingError
from llmfit.backends.llama_cpp import LlamaCppBackend
from llmfit.benchmark.results import append_benchmark_result
from llmfit.benchmark.runner import run_benchmark
from llmfit.cli.commands._resolve import resolve_model_path
from llmfit.cli.runtime_guidance import print_runtime_setup_guidance
from llmfit.config.paths import get_app_paths
from llmfit.estimator.fit import estimate_fit
from llmfit.hardware.detect import detect_hardware
from llmfit.models.gguf import parse_gguf_file
from llmfit.models.registry import ModelRegistry


def benchmark_command(
    target: Annotated[str, typer.Argument(help="Local GGUF path or downloaded model id.")],
    n_predict: Annotated[int, typer.Option("--n-predict", min=1)] = 128,
    context: Annotated[int, typer.Option("--context", min=512)] = 4096,
    llama_cpp_path: Annotated[str | None, typer.Option("--llama-cpp-path")] = None,
) -> None:
    paths = get_app_paths()
    paths.ensure_directories()
    registry = ModelRegistry(paths.registry_path)
    model_path = resolve_model_path(target, registry)
    settings = _settings_for_model(model_path, context)
    backend = LlamaCppBackend(executable=llama_cpp_path)
    console = Console(width=160)

    try:
        result = run_benchmark(
            model_path=model_path,
            backend=backend,
            settings=settings,
            n_predict=n_predict,
        )
    except BackendMissingError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        print_runtime_setup_guidance(console)
        raise typer.Exit(1) from exc

    append_benchmark_result(paths.benchmarks_path, result)
    speed = "unknown" if result.tokens_per_second is None else f"{result.tokens_per_second:.2f}"
    console.print(f"Benchmark complete: {speed} tokens/sec")
    console.print("[dim]Command:[/dim] " + " ".join(result.command))
    if not result.succeeded:
        raise typer.Exit(1)


def _settings_for_model(model_path: Path, context: int):
    model = parse_gguf_file("local", model_path.name, model_path.stat().st_size)
    return estimate_fit(model, detect_hardware(), context_size=context).llama_cpp
