from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from llmfit.cli.commands.search import _quality_label, _render_models, _render_recommendations
from llmfit.config.paths import get_app_paths
from llmfit.estimator.fit import rank_models
from llmfit.hardware.detect import detect_hardware
from llmfit.models.huggingface import HuggingFaceModelSource
from llmfit.models.search_cache import load_search_results, save_search_results


def files_command(
    target: Annotated[
        str,
        typer.Argument(help="Cached model choice number from search, or a Hugging Face repo id."),
    ],
    fits_my_pc: Annotated[
        bool,
        typer.Option(
            "--fits-my-pc/--no-fits-my-pc",
            help="Rank files against this machine's detected hardware.",
        ),
    ] = True,
    max_results: Annotated[int, typer.Option("--max-results", min=1, max=100)] = 30,
    context: Annotated[int, typer.Option("--context", min=512)] = 4096,
) -> None:
    paths = get_app_paths()
    paths.ensure_directories()
    repo_id, downloads = _resolve_model_choice(target, paths.model_choices_cache_path)

    source = HuggingFaceModelSource()
    models = source.repo_gguf_files(repo_id, downloads=downloads)
    if not models:
        raise typer.BadParameter(f"no GGUF files found for {repo_id}")

    console = Console(width=200)
    if fits_my_pc:
        recommendations = rank_models(models, detect_hardware(), context_size=context)[:max_results]
        save_search_results(paths.search_cache_path, [item.model for item in recommendations])
        if recommendations:
            _render_recommended_download(recommendations[0], console)
        _render_recommendations(
            recommendations,
            console,
            title="GGUF Files Ranked For This PC",
        )
        cached_count = len(recommendations)
    else:
        display_models = models[:max_results]
        save_search_results(paths.search_cache_path, display_models)
        _render_models(display_models, console, title="GGUF Files")
        cached_count = len(display_models)

    console.print(f"[dim]Cached {cached_count} file result(s).[/dim]")
    console.print("[bold]Next:[/bold]")
    console.print("  llmfit get 1      download the recommended file")
    console.print("  llmfit run 1      run it after download")
    console.print("  llmfit bench 1    benchmark it after download")


def _render_recommended_download(recommendation, console: Console) -> None:
    console.print("[bold]Recommended download[/bold]")
    console.print(
        f"1. {recommendation.model.filename} "
        f"({recommendation.model.quantization}, {recommendation.rating.value})"
    )
    console.print(
        f"   Balanced choice: {_quality_label(recommendation.model.quantization)} quality"
    )
    console.print()


def _resolve_model_choice(target: str, cache_path: Path) -> tuple[str, int | None]:
    if target.isdigit():
        index = int(target) - 1
        choices = load_search_results(cache_path)
        if index < 0 or index >= len(choices):
            raise typer.BadParameter("cached model choice number is out of range")
        selected = choices[index]
        return selected.repo_id, selected.downloads

    return target, None
