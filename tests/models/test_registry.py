from llmfit.models.registry import DownloadedModel, ModelRegistry


def test_registry_round_trips_downloaded_models(tmp_path) -> None:
    registry = ModelRegistry(tmp_path / "registry.json")
    model = DownloadedModel.create(
        repo_id="org/model",
        filename="model-q4_k_m.gguf",
        local_path=tmp_path / "models" / "model-q4_k_m.gguf",
        size_bytes=1234,
        quantization="Q4_K_M",
    )

    registry.add(model)
    loaded = ModelRegistry(tmp_path / "registry.json")

    assert loaded.get(model.id) == model
    assert loaded.get_by_path(model.local_path) == model
    assert loaded.list_models() == [model]


def test_registry_round_trips_ollama_models(tmp_path) -> None:
    registry = ModelRegistry(tmp_path / "registry.json")
    model = DownloadedModel.create_ollama(
        repo_id="ollama/llama3.2:3b",
        filename="llama3.2:3b",
        ollama_model="llama3.2:3b",
        size_bytes=0,
        quantization="managed",
    )

    registry.add(model)
    loaded = ModelRegistry(tmp_path / "registry.json")

    assert loaded.get(model.id) == model
    assert loaded.get_by_ollama_model("llama3.2:3b") == model
    assert loaded.list_models() == [model]


def test_registry_returns_none_for_missing_model(tmp_path) -> None:
    registry = ModelRegistry(tmp_path / "registry.json")

    assert registry.get("missing") is None


def test_registry_can_resolve_recent_models_by_number(tmp_path) -> None:
    registry = ModelRegistry(tmp_path / "registry.json")
    older = DownloadedModel.create(
        repo_id="org/older",
        filename="older-q4_k_m.gguf",
        local_path=tmp_path / "models" / "older-q4_k_m.gguf",
        size_bytes=1234,
        quantization="Q4_K_M",
        downloaded_at="2026-01-01T00:00:00+00:00",
    )
    newer = DownloadedModel.create(
        repo_id="org/newer",
        filename="newer-q4_k_m.gguf",
        local_path=tmp_path / "models" / "newer-q4_k_m.gguf",
        size_bytes=1234,
        quantization="Q4_K_M",
        downloaded_at="2026-01-02T00:00:00+00:00",
    )

    registry.add(older)
    registry.add(newer)

    assert registry.get_by_number(1) == newer
    assert registry.get_by_number(2) == older
    assert registry.get_by_number(3) is None
