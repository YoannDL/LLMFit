from __future__ import annotations

import re
from typing import Annotated

import typer
from rich.console import Console

from llmfit.backends.base import BackendMissingError
from llmfit.backends.ollama import OllamaBackend
from llmfit.config.paths import get_app_paths
from llmfit.models.gguf import GGUFFile
from llmfit.models.huggingface import HuggingFaceModelSource
from llmfit.models.registry import ModelRegistry
from llmfit.models.search_cache import load_search_results

SOURCE_CHOICES = {"auto", "ollama", "hf"}


def download_command(
    target: Annotated[
        str,
        typer.Argument(help="Model number, Ollama tag, repository id, or repo:file."),
    ],
    filename: Annotated[
        str | None,
        typer.Option("--file", help="GGUF filename inside the repo."),
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Force a fresh download.")] = False,
    source: Annotated[
        str,
        typer.Option("--source", help="Download source: auto, ollama, or hf."),
    ] = "auto",
) -> None:
    paths = get_app_paths()
    paths.ensure_directories()
    normalized_source = source.lower()
    if normalized_source not in SOURCE_CHOICES:
        raise typer.BadParameter("source must be one of: auto, ollama, hf")
    registry = ModelRegistry(paths.registry_path)
    console = Console()

    if normalized_source == "ollama":
        model_name = _resolve_ollama_target(
            target,
            filename,
            paths.search_cache_path,
            paths.model_choices_cache_path,
        )
        _pull_with_ollama(model_name, registry, console)
        return

    repo_id, selected_file, cached_model = _resolve_huggingface_target(
        target,
        filename,
        paths.search_cache_path,
        paths.model_choices_cache_path,
    )

    if normalized_source == "auto":
        ollama_model = _ollama_model_for(cached_model or selected_file, repo_id)
        if ollama_model:
            ollama = OllamaBackend()
            if ollama.is_available():
                _pull_with_ollama(ollama_model, registry, console, backend=ollama)
                return

    downloaded = HuggingFaceModelSource().download_model(
        repo_id=repo_id,
        filename=selected_file,
        paths=paths,
        registry=registry,
        force=force,
    )
    console.print("[green]Downloaded with Hugging Face[/green]")
    console.print(f"{downloaded.repo_id} / {downloaded.filename}")
    console.print(f"[dim]{downloaded.local_path}[/dim]")
    console.print("[dim]Next: llmfit run 1[/dim]")


def _pull_with_ollama(
    model_name: str,
    registry: ModelRegistry,
    console: Console,
    *,
    backend: OllamaBackend | None = None,
) -> None:
    backend = backend or OllamaBackend()
    try:
        model = backend.pull_model(model_name=model_name, registry=registry)
    except BackendMissingError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        console.print("[dim]Install Ollama from https://ollama.com/download")
        console.print("or run `llmfit get 1 --source hf`.[/dim]")
        raise typer.Exit(1) from exc
    console.print(f"[green]Pulled with Ollama[/green] {model.ollama_model}")
    console.print("[dim]Next: llmfit run 1[/dim]")


def _resolve_huggingface_target(
    target: str,
    filename: str | None,
    cache_path,
    model_choices_cache_path=None,
) -> tuple[str, str, GGUFFile | None]:
    if filename:
        return target, filename, None

    if target.isdigit():
        index = int(target) - 1
        results = _load_cached_results(cache_path, model_choices_cache_path)
        if index < 0 or index >= len(results):
            raise typer.BadParameter("cached search result number is out of range")
        selected = results[index]
        return selected.repo_id, selected.filename, selected

    if ":" in target:
        repo_id, selected_file = target.split(":", 1)
        if repo_id and selected_file:
            return repo_id, selected_file, None

    raise typer.BadParameter("pass --file with a repo id, a cached result number, or repo:file")


def _resolve_ollama_target(
    target: str,
    filename: str | None,
    cache_path,
    model_choices_cache_path=None,
) -> str:
    if filename:
        raise typer.BadParameter("--file is only used with --source hf")
    if target.isdigit():
        index = int(target) - 1
        results = _load_cached_results(cache_path, model_choices_cache_path)
        if index < 0 or index >= len(results):
            raise typer.BadParameter("cached search result number is out of range")
        model_name = _ollama_model_for(results[index], results[index].repo_id)
        if not model_name:
            raise typer.BadParameter(
                "no beginner Ollama match found for this result; use `llmfit get 1 --source hf`"
            )
        return model_name
    return target.removeprefix("ollama/")


def _load_cached_results(cache_path, model_choices_cache_path=None) -> list[GGUFFile]:
    results = load_search_results(cache_path)
    if results:
        return results
    if model_choices_cache_path is not None:
        return load_search_results(model_choices_cache_path)
    return []


def _ollama_model_for(model_or_filename: GGUFFile | str, repo_id: str) -> str | None:
    text = (
        f"{model_or_filename.repo_id} {model_or_filename.filename}"
        if isinstance(model_or_filename, GGUFFile)
        else f"{repo_id} {model_or_filename}"
    ).lower()
    compact = text.replace("-", "").replace("_", "").replace(" ", "")
    parameter_match = None
    match = re.search(r"(\d+(?:\.\d+)?)b", text)
    if match:
        parameter_match = _normalize_parameter_count(match.group(1))

    if "llama3.2" in compact and parameter_match:
        return f"llama3.2:{parameter_match}b"
    if "llama3.1" in compact and parameter_match:
        return f"llama3.1:{parameter_match}b"
    if "llama3" in compact and parameter_match:
        return f"llama3:{parameter_match}b"
    if "qwen2.5" in compact and parameter_match:
        return f"qwen2.5:{parameter_match}b"
    if "qwen3" in compact and parameter_match:
        return f"qwen3:{parameter_match}b"
    if "phi3" in compact:
        return "phi3:mini"
    if "mistral" in compact and parameter_match:
        return f"mistral:{parameter_match}b"
    return None


def _normalize_parameter_count(value: str) -> str:
    return value[:-2] if value.endswith(".0") else value
