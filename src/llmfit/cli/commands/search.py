from __future__ import annotations

import re
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from llmfit.config.paths import get_app_paths
from llmfit.estimator.fit import (
    FitRating,
    ModelRecommendation,
    rank_models,
    select_representative_recommendations,
)
from llmfit.hardware.detect import detect_hardware
from llmfit.hardware.models import HardwareProfile, format_bytes
from llmfit.models.gguf import GGUFFile
from llmfit.models.huggingface import HuggingFaceModelSource
from llmfit.models.search_cache import save_search_results


def search_command(
    query: Annotated[str, typer.Option("--query", "-q", help="Search text for Hugging Face.")] = "",
    fits_my_pc: Annotated[
        bool,
        typer.Option("--fits-my-pc", help="Rank results against this machine's detected hardware."),
    ] = False,
    max_results: Annotated[int, typer.Option("--max-results", min=1, max=100)] = 10,
    context: Annotated[int, typer.Option("--context", min=512)] = 4096,
    variants: Annotated[
        bool,
        typer.Option("--variants", help="Show every GGUF file instead of one choice per model."),
    ] = False,
) -> None:
    _run_search(
        query=query,
        fits_my_pc=fits_my_pc,
        max_results=max_results,
        context=context,
        variants=variants,
        recommendation_mode=False,
        use_case="chat",
        include_all=False,
    )


def find_command(
    query: Annotated[str | None, typer.Argument(help="Search text for Hugging Face.")] = None,
    query_option: Annotated[
        str,
        typer.Option("--query", "-q", help="Search text for Hugging Face."),
    ] = "",
    fits_my_pc: Annotated[
        bool,
        typer.Option(
            "--fits-my-pc/--no-fits-my-pc",
            help="Rank results against this machine's detected hardware.",
        ),
    ] = True,
    max_results: Annotated[int, typer.Option("--max-results", min=1, max=100)] = 10,
    context: Annotated[int, typer.Option("--context", min=512)] = 4096,
    variants: Annotated[
        bool,
        typer.Option("--variants", help="Show every GGUF file instead of one choice per model."),
    ] = False,
    use_case: Annotated[
        str,
        typer.Option("--use", help="Recommendation category: chat, coding, fast, or low-ram."),
    ] = "chat",
    include_all: Annotated[
        bool,
        typer.Option(
            "--all", help="Include embeddings, auxiliary files, and less curated results."
        ),
    ] = False,
) -> None:
    effective_query = query or query_option or _default_query_for_use_case(use_case)
    _run_search(
        query=effective_query,
        fits_my_pc=fits_my_pc,
        max_results=max_results,
        context=context,
        variants=variants,
        recommendation_mode=True,
        use_case=use_case,
        include_all=include_all,
    )


def _run_search(
    *,
    query: str,
    fits_my_pc: bool,
    max_results: int,
    context: int,
    variants: bool,
    recommendation_mode: bool,
    use_case: str,
    include_all: bool,
) -> None:
    paths = get_app_paths()
    paths.ensure_directories()
    source = HuggingFaceModelSource()
    models = source.search_gguf_files(query=query, max_results=max_results)

    console = Console(width=200)
    if fits_my_pc:
        hardware = detect_hardware()
        recommendations = rank_models(models, hardware, context_size=context)
        if recommendation_mode and not variants and not include_all:
            recommendations = [
                item
                for item in recommendations
                if _is_recommended_model_choice(item.model, use_case)
                and item.rating != FitRating.NOT_RECOMMENDED
            ]
        if not variants:
            recommendations = select_representative_recommendations(recommendations)
            if recommendation_mode:
                recommendations = _prioritize_for_use_case(recommendations, use_case)
        recommendations = recommendations[:max_results]
        cache_path = paths.search_cache_path if variants else paths.model_choices_cache_path
        save_search_results(cache_path, [item.model for item in recommendations])
        if recommendation_mode and not variants:
            _render_recommendation_shortlist(
                recommendations,
                console,
                hardware=hardware,
                use_case=use_case,
            )
        else:
            title = (
                "GGUF File Variants Ranked For This PC"
                if variants
                else "GGUF Model Choices Ranked For This PC"
            )
            _render_recommendations(recommendations, console, title=title)
        cached_count = len(recommendations)
    else:
        display_models = models if variants else select_representative_models(models)
        display_models = display_models[:max_results]
        cache_path = paths.search_cache_path if variants else paths.model_choices_cache_path
        save_search_results(cache_path, display_models)
        title = "GGUF File Variants" if variants else "GGUF Model Choices"
        _render_models(display_models, console, title=title)
        cached_count = len(display_models)

    if variants:
        console.print(
            f"[dim]Cached {cached_count} file result(s). "
            "Run `llmfit get 1` to download a file.[/dim]"
        )
    else:
        console.print(f"[dim]Cached {cached_count} model choice(s).[/dim]")
        console.print("[bold]Next:[/bold]")
        console.print("  llmfit show 1    inspect GGUF files for a model")
        console.print("  llmfit get 1     download the recommended file after show")


def select_representative_models(models: list[GGUFFile]) -> list[GGUFFile]:
    by_repo: dict[str, list[GGUFFile]] = {}
    for model in models:
        by_repo.setdefault(model.repo_id, []).append(model)
    selected = [_best_model_variant(items) for items in by_repo.values()]
    return sorted(selected, key=lambda item: (-(item.downloads or 0), item.repo_id, item.filename))


def _best_model_variant(models: list[GGUFFile]) -> GGUFFile:
    return sorted(
        models,
        key=lambda item: (
            -_quantization_quality(item.quantization),
            item.size_bytes,
            item.filename,
        ),
    )[0]


def _quantization_quality(quantization: str) -> int:
    normalized = quantization.upper()
    if normalized.startswith("IQ"):
        return _first_digit(normalized)
    if normalized.startswith("Q"):
        return _first_digit(normalized) * 10
    return 0


def _default_query_for_use_case(use_case: str) -> str:
    if use_case == "coding":
        return "coder"
    if use_case == "chat":
        return "instruct"
    return ""


def _is_recommended_model_choice(model: GGUFFile, use_case: str) -> bool:
    haystack = f"{model.repo_id}/{model.filename}".lower()
    blocked_tokens = (
        "embed",
        "embedding",
        "rerank",
        "mmproj",
        "/mtp/",
        "-mtp",
        "_mtp",
        "draft",
        "speculative",
        "uncensored",
        "heretic",
        "abliterated",
        "nsfw",
    )
    if any(token in haystack for token in blocked_tokens):
        return False
    if model.size_bytes < 250 * 1024**2:
        return False
    if model.quantization == "unknown":
        return False
    if use_case == "coding":
        return any(token in haystack for token in ("code", "coder", "deepseek", "starcoder"))
    return True


def _prioritize_for_use_case(
    recommendations: list[ModelRecommendation],
    use_case: str,
) -> list[ModelRecommendation]:
    if use_case == "low-ram":
        return sorted(
            recommendations,
            key=lambda item: (
                item.required_memory_bytes,
                -_quantization_quality(item.model.quantization),
                -(item.model.downloads or 0),
            ),
        )
    if use_case == "fast":
        return sorted(
            recommendations,
            key=lambda item: (
                item.model.size_bytes,
                RATING_ORDER_FOR_UI[item.rating],
                -(item.model.downloads or 0),
            ),
        )
    return recommendations


RATING_ORDER_FOR_UI = {
    FitRating.EXCELLENT: 0,
    FitRating.GOOD: 1,
    FitRating.POSSIBLE: 2,
    FitRating.RISKY: 3,
    FitRating.NOT_RECOMMENDED: 4,
}


def _render_recommendation_shortlist(
    recommendations: list[ModelRecommendation],
    console: Console,
    *,
    hardware: HardwareProfile,
    use_case: str,
) -> None:
    console.print("[bold]Recommended models for this PC[/bold]")
    console.print(f"Your PC: {format_bytes(hardware.total_ram_bytes)} RAM, {hardware.accelerator}")
    console.print(f"Use: {use_case}")
    console.print()

    table = Table(title=None)
    table.add_column("#", justify="right")
    table.add_column("Fit")
    table.add_column("Model")
    table.add_column("Size")
    table.add_column("Quality")
    table.add_column("Why")
    for index, item in enumerate(recommendations, start=1):
        table.add_row(
            str(index),
            _friendly_fit(item.rating),
            _display_model_name(item.model),
            format_bytes(item.model.size_bytes),
            _quality_label(item.model.quantization),
            _short_reason(item),
        )
    console.print(table)


def _friendly_fit(rating: FitRating) -> str:
    return {
        FitRating.EXCELLENT: "Best",
        FitRating.GOOD: "Good",
        FitRating.POSSIBLE: "Possible",
        FitRating.RISKY: "Risky",
        FitRating.NOT_RECOMMENDED: "Avoid",
    }[rating]


def _quality_label(quantization: str) -> str:
    score = _quantization_quality(quantization)
    if score >= 80:
        return "High"
    if score >= 50:
        return "Good"
    if score >= 40:
        return "Balanced"
    if score > 0:
        return "Small"
    return "Unknown"


def _short_reason(item: ModelRecommendation) -> str:
    if item.rating == FitRating.EXCELLENT:
        return "Best balance"
    if item.rating == FitRating.GOOD:
        return "Safe fit"
    if item.rating == FitRating.POSSIBLE:
        return "May need lower context"
    if item.rating == FitRating.RISKY:
        return "Close to memory limit"
    return "Too large for this PC"


def _display_model_name(model: GGUFFile) -> str:
    source = model.repo_id.rsplit("/", 1)[-1]
    source = re.sub(r"(?i)-?gguf$", "", source)
    source = re.sub(r"(?i)-?(?:UD-)?(?:IQ|Q)\d(?:[_-][A-Z0-9]+)*$", "", source)
    source = re.sub(r"(?i)-?(instruct|it)$", r" \1", source)
    source = source.replace("_", "-").replace("-", " ")
    source = re.sub(r"\s+", " ", source).strip()
    return source


def _first_digit(value: str) -> int:
    for char in value:
        if char.isdigit():
            return int(char)
    return 0


def _render_models(
    models: list[GGUFFile],
    console: Console,
    *,
    title: str = "GGUF Search Results",
) -> None:
    table = Table(title=title)
    table.add_column("#", justify="right")
    table.add_column("Repository")
    table.add_column("File")
    table.add_column("Size")
    table.add_column("Quant")
    table.add_column("Downloads", justify="right")
    for index, model in enumerate(models, start=1):
        table.add_row(
            str(index),
            model.repo_id,
            model.filename,
            format_bytes(model.size_bytes),
            model.quantization,
            format_count(model.downloads),
        )
    console.print(table)


def _render_recommendations(
    recommendations: list[ModelRecommendation],
    console: Console,
    *,
    title: str = "GGUF Search Results Ranked For This PC",
) -> None:
    table = Table(title=title)
    table.add_column("#", justify="right")
    table.add_column("Fit")
    table.add_column("Repository")
    table.add_column("File")
    table.add_column("Size")
    table.add_column("Quant")
    table.add_column("Downloads", justify="right")
    table.add_column("Why")
    for index, item in enumerate(recommendations, start=1):
        table.add_row(
            str(index),
            item.rating.value,
            item.model.repo_id,
            item.model.filename,
            format_bytes(item.model.size_bytes),
            item.model.quantization,
            format_count(item.model.downloads),
            item.explanation,
        )
    console.print(table)


def format_count(value: int | None) -> str:
    if value is None:
        return "unknown"
    return f"{value:,}"
