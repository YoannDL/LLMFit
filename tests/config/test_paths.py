from llmfit.config.paths import get_app_paths


def test_get_app_paths_uses_environment_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))

    paths = get_app_paths()

    assert paths.data_dir == tmp_path
    assert paths.models_dir == tmp_path / "models"
    assert paths.cache_dir == tmp_path / "cache"
    assert paths.registry_path == tmp_path / "registry.json"
    assert paths.benchmarks_path == tmp_path / "benchmarks.json"
    assert paths.model_choices_cache_path == tmp_path / "cache" / "last-model-choices.json"


def test_ensure_directories_creates_required_directories(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))

    paths = get_app_paths()
    paths.ensure_directories()

    assert paths.models_dir.is_dir()
    assert paths.cache_dir.is_dir()
