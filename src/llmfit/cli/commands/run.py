from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from llmfit.backends.base import BackendMissingError
from llmfit.backends.llama_cpp import LlamaCppBackend
from llmfit.backends.ollama import OllamaBackend
from llmfit.cli.commands._resolve import resolve_model_path
from llmfit.cli.runtime_guidance import print_runtime_setup_guidance
from llmfit.config.paths import get_app_paths
from llmfit.estimator.fit import estimate_fit
from llmfit.hardware.detect import detect_hardware
from llmfit.models.gguf import parse_gguf_file
from llmfit.models.registry import ModelRegistry


def run_command(
    target: Annotated[
        str,
        typer.Argument(help="Model number, Ollama tag, local GGUF path, or id."),
    ],
    prompt: Annotated[str | None, typer.Option("--prompt", "-p")] = None,
    n_predict: Annotated[int, typer.Option("--n-predict", min=1)] = 128,
    context: Annotated[int, typer.Option("--context", min=512)] = 4096,
    llama_cpp_path: Annotated[str | None, typer.Option("--llama-cpp-path")] = None,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Runtime backend: auto, ollama, or llama.cpp."),
    ] = "auto",
) -> None:
    normalized_backend = backend.lower()
    if normalized_backend not in {"auto", "ollama", "llama.cpp"}:
        raise typer.BadParameter("backend must be one of: auto, ollama, llama.cpp")
    paths = get_app_paths()
    registry = ModelRegistry(paths.registry_path)
    console = Console(width=160)

    registered = _resolve_registry_model(target, registry)
    if normalized_backend == "ollama" or (
        normalized_backend == "auto" and registered is not None and registered.source == "ollama"
    ):
        model_name = (
            registered.ollama_model if registered is not None else target.removeprefix("ollama/")
        )
        if not model_name:
            raise typer.BadParameter(
                "selected registry entry does not include an Ollama model name"
            )
        _run_ollama(model_name=model_name, prompt=prompt, console=console)
        return

    if normalized_backend == "ollama":
        _run_ollama(model_name=target.removeprefix("ollama/"), prompt=prompt, console=console)
        return

    model_path = resolve_model_path(target, registry)
    settings = _settings_for_model(model_path, context)
    backend = LlamaCppBackend(executable=llama_cpp_path)

    try:
        result = backend.run_model(
            model_path=model_path,
            settings=settings,
            prompt=prompt,
            n_predict=n_predict,
            interactive=prompt is None,
        )
    except BackendMissingError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        print_runtime_setup_guidance(console)
        raise typer.Exit(1) from exc

    console.print("[dim]Command:[/dim] " + " ".join(result.command))
    if result.stdout:
        console.print(result.stdout)
    if result.stderr:
        console.print(f"[yellow]{result.stderr}[/yellow]")
    if not result.succeeded:
        raise typer.Exit(result.returncode)


def _resolve_registry_model(target: str, registry: ModelRegistry):
    if target.isdigit():
        return registry.get_by_number(int(target))
    return registry.get(target)


def _run_ollama(*, model_name: str, prompt: str | None, console: Console) -> None:
    backend = OllamaBackend()
    try:
        result = backend.run_model(model_name=model_name, prompt=prompt)
    except BackendMissingError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        print_runtime_setup_guidance(console)
        raise typer.Exit(1) from exc
    console.print("[dim]Command:[/dim] " + " ".join(result.command))
    if result.stdout:
        console.print(result.stdout)
    if result.stderr:
        console.print(f"[yellow]{result.stderr}[/yellow]")
    if not result.succeeded:
        raise typer.Exit(result.returncode)


def _settings_for_model(model_path: Path, context: int):
    model = parse_gguf_file("local", model_path.name, model_path.stat().st_size)
    return estimate_fit(model, detect_hardware(), context_size=context).llama_cpp
