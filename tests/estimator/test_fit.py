from llmfit.estimator.fit import (
    FitRating,
    estimate_fit,
    rank_models,
    select_representative_recommendations,
)
from llmfit.hardware.models import GPUDevice, HardwareProfile
from llmfit.models.gguf import parse_gguf_file


def _profile(ram_gib: int, vram_gib: int | None = None) -> HardwareProfile:
    gpus = []
    accelerator = "CPU-only"
    if vram_gib is not None:
        gpus.append(
            GPUDevice(
                name="Fixture GPU",
                vendor="NVIDIA",
                vram_bytes=vram_gib * 1024**3,
                accelerator="CUDA",
                source="fixture",
            )
        )
        accelerator = "CUDA"
    return HardwareProfile(
        os_name="TestOS",
        os_version="1.0",
        architecture="x86_64",
        cpu_name="Test CPU",
        logical_cores=8,
        physical_cores=4,
        total_ram_bytes=ram_gib * 1024**3,
        accelerator=accelerator,
        gpus=gpus,
    )


def test_estimate_fit_rates_small_model_as_excellent() -> None:
    model = parse_gguf_file("org/model", "qwen2.5-3b-instruct-q4_k_m.gguf", 2_500_000_000)

    recommendation = estimate_fit(model, _profile(ram_gib=32, vram_gib=8), context_size=4096)

    assert recommendation.rating == FitRating.EXCELLENT
    assert recommendation.context_size == 4096
    assert recommendation.llama_cpp.gpu_layers > 0
    assert "comfortable" in recommendation.explanation


def test_estimate_fit_marks_oversized_model_not_recommended() -> None:
    model = parse_gguf_file("org/model", "llama-3.1-70b-instruct-q4_k_m.gguf", 42_000_000_000)

    recommendation = estimate_fit(model, _profile(ram_gib=16), context_size=4096)

    assert recommendation.rating == FitRating.NOT_RECOMMENDED
    assert recommendation.llama_cpp.gpu_layers == 0
    assert "smaller model" in recommendation.explanation


def test_rank_models_orders_better_fits_first() -> None:
    profile = _profile(ram_gib=24, vram_gib=6)
    small = parse_gguf_file("org/small", "phi-3.5-mini-q4_k_m.gguf", 2_200_000_000)
    large = parse_gguf_file("org/large", "mixtral-8x7b-q4_k_m.gguf", 26_000_000_000)

    ranked = rank_models([large, small], profile)

    assert [item.model.filename for item in ranked] == [small.filename, large.filename]


def test_rank_models_uses_popularity_within_same_fit_rating() -> None:
    profile = _profile(ram_gib=32)
    less_popular = parse_gguf_file(
        "org/less-popular",
        "alpha-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=100,
    )
    more_popular = parse_gguf_file(
        "org/more-popular",
        "beta-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=50_000,
    )

    ranked = rank_models([less_popular, more_popular], profile)

    assert [item.model.repo_id for item in ranked] == ["org/more-popular", "org/less-popular"]


def test_rank_models_prefers_known_higher_quality_quantization_within_same_fit() -> None:
    profile = _profile(ram_gib=32)
    auxiliary = parse_gguf_file(
        "org/model",
        "mmproj-F16.gguf",
        900_000_000,
        downloads=10_000,
    )
    model_weights = parse_gguf_file(
        "org/model",
        "model-9b-q8_0.gguf",
        9_500_000_000,
        downloads=10_000,
    )

    ranked = rank_models([auxiliary, model_weights], profile)

    assert [item.model.filename for item in ranked] == [
        model_weights.filename,
        auxiliary.filename,
    ]


def test_select_representative_recommendations_keeps_one_best_variant_per_repo() -> None:
    profile = _profile(ram_gib=32)
    low_quality = parse_gguf_file(
        "org/qwen",
        "qwen-35b-iq2_m.gguf",
        10_900_000_000,
        downloads=3_000_000,
    )
    balanced = parse_gguf_file(
        "org/qwen",
        "qwen-35b-q4_k_m.gguf",
        19_700_000_000,
        downloads=3_000_000,
    )
    other = parse_gguf_file(
        "org/other",
        "other-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=500_000,
    )

    ranked = rank_models([low_quality, balanced, other], profile)
    representatives = select_representative_recommendations(ranked)

    assert [item.model.repo_id for item in representatives] == ["org/other", "org/qwen"]
    assert representatives[1].model.filename == "qwen-35b-q4_k_m.gguf"
