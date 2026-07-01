from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from llmfit.hardware.models import HardwareProfile
from llmfit.models.gguf import GGUFFile

GIB = 1024**3


class FitRating(StrEnum):
    EXCELLENT = "excellent"
    GOOD = "good"
    POSSIBLE = "possible"
    RISKY = "risky"
    NOT_RECOMMENDED = "not recommended"


@dataclass(frozen=True)
class LlamaCppSettings:
    context_size: int
    threads: int
    batch_size: int
    gpu_layers: int


@dataclass(frozen=True)
class ModelRecommendation:
    model: GGUFFile
    rating: FitRating
    required_memory_bytes: int
    context_size: int
    llama_cpp: LlamaCppSettings
    explanation: str


RATING_ORDER = {
    FitRating.EXCELLENT: 0,
    FitRating.GOOD: 1,
    FitRating.POSSIBLE: 2,
    FitRating.RISKY: 3,
    FitRating.NOT_RECOMMENDED: 4,
}


def estimate_fit(
    model: GGUFFile,
    hardware: HardwareProfile,
    *,
    context_size: int = 4096,
) -> ModelRecommendation:
    required_memory = estimate_required_memory_bytes(model.size_bytes, context_size)
    usable_ram = estimate_usable_ram_bytes(hardware.total_ram_bytes)
    rating = _rate(required_memory, usable_ram)
    gpu_layers = _recommend_gpu_layers(model, hardware, rating)
    threads = max(1, min(hardware.logical_cores, 8))
    batch_size = 512 if rating in {FitRating.EXCELLENT, FitRating.GOOD} else 256

    return ModelRecommendation(
        model=model,
        rating=rating,
        required_memory_bytes=required_memory,
        context_size=context_size,
        llama_cpp=LlamaCppSettings(
            context_size=context_size,
            threads=threads,
            batch_size=batch_size,
            gpu_layers=gpu_layers,
        ),
        explanation=_explain(rating, gpu_layers, hardware),
    )


def rank_models(
    models: list[GGUFFile],
    hardware: HardwareProfile,
    *,
    context_size: int = 4096,
) -> list[ModelRecommendation]:
    recommendations = [estimate_fit(model, hardware, context_size=context_size) for model in models]
    return sorted(
        recommendations,
        key=lambda item: (
            RATING_ORDER[item.rating],
            -(item.model.downloads or 0),
            -_quantization_quality(item.model.quantization),
            item.required_memory_bytes,
            item.model.filename,
        ),
    )


def select_representative_recommendations(
    recommendations: list[ModelRecommendation],
) -> list[ModelRecommendation]:
    by_repo: dict[str, list[ModelRecommendation]] = {}
    for recommendation in recommendations:
        by_repo.setdefault(recommendation.model.repo_id, []).append(recommendation)

    selected = [_best_variant(items) for items in by_repo.values()]
    return sorted(
        selected,
        key=lambda item: (
            RATING_ORDER[item.rating],
            -(item.model.downloads or 0),
            item.required_memory_bytes,
            item.model.filename,
        ),
    )


def estimate_required_memory_bytes(model_size_bytes: int, context_size: int) -> int:
    file_and_runtime_overhead = int(model_size_bytes * 1.15)
    context_overhead = max(512 * 1024**2, context_size * 256 * 1024)
    return file_and_runtime_overhead + context_overhead


def estimate_usable_ram_bytes(total_ram_bytes: int | None) -> int | None:
    if total_ram_bytes is None:
        return None
    reserve = max(2 * GIB, int(total_ram_bytes * 0.20))
    return max(0, total_ram_bytes - reserve)


def _best_variant(recommendations: list[ModelRecommendation]) -> ModelRecommendation:
    acceptable = [
        item
        for item in recommendations
        if item.rating
        in {
            FitRating.EXCELLENT,
            FitRating.GOOD,
            FitRating.POSSIBLE,
        }
    ]
    pool = acceptable or recommendations
    return sorted(
        pool,
        key=lambda item: (
            -_quantization_quality(item.model.quantization),
            RATING_ORDER[item.rating],
            item.required_memory_bytes,
            item.model.filename,
        ),
    )[0]


def _quantization_quality(quantization: str) -> int:
    normalized = quantization.upper()
    if normalized.startswith("IQ"):
        return _first_digit(normalized)
    if normalized.startswith("Q"):
        return _first_digit(normalized) * 10
    return 0


def _first_digit(value: str) -> int:
    for char in value:
        if char.isdigit():
            return int(char)
    return 0


def _rate(required_memory: int, usable_ram: int | None) -> FitRating:
    if usable_ram is None or usable_ram == 0:
        return FitRating.RISKY
    ratio = required_memory / usable_ram
    if ratio <= 0.45:
        return FitRating.EXCELLENT
    if ratio <= 0.70:
        return FitRating.GOOD
    if ratio <= 0.95:
        return FitRating.POSSIBLE
    if ratio <= 1.15:
        return FitRating.RISKY
    return FitRating.NOT_RECOMMENDED


def _recommend_gpu_layers(
    model: GGUFFile,
    hardware: HardwareProfile,
    rating: FitRating,
) -> int:
    if rating == FitRating.NOT_RECOMMENDED:
        return 0
    best_vram = hardware.best_vram_bytes
    if best_vram is None:
        return 0
    usable_vram = best_vram * 0.85
    if usable_vram >= model.size_bytes * 0.95:
        return 35
    if usable_vram >= model.size_bytes * 0.50:
        return 20
    if usable_vram >= model.size_bytes * 0.25:
        return 10
    return 0


def _explain(rating: FitRating, gpu_layers: int, hardware: HardwareProfile) -> str:
    if rating == FitRating.EXCELLENT:
        base = "This model should be a comfortable fit with the selected context size."
    elif rating == FitRating.GOOD:
        base = "This model is a good fit, with some memory headroom reserved for the OS."
    elif rating == FitRating.POSSIBLE:
        base = "This model may run, but reducing context size can improve stability."
    elif rating == FitRating.RISKY:
        base = "This model is close to the estimated memory limit and may fail under load."
    else:
        base = (
            "This model is not recommended on this machine; choose a smaller model or quantization."
        )

    if gpu_layers > 0:
        return f"{base} GPU offload is recommended via {hardware.accelerator}."
    return f"{base} CPU execution will be used unless a compatible GPU backend is configured."
