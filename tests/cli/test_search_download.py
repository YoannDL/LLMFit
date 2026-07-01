from typer.testing import CliRunner

from llmfit.cli.app import app
from llmfit.hardware.models import HardwareProfile
from llmfit.models.gguf import parse_gguf_file
from llmfit.models.registry import DownloadedModel


def _profile() -> HardwareProfile:
    return HardwareProfile(
        os_name="TestOS",
        os_version="1.0",
        architecture="x86_64",
        cpu_name="Test CPU",
        logical_cores=8,
        physical_cores=4,
        total_ram_bytes=32 * 1024**3,
        accelerator="CPU-only",
        gpus=[],
    )


def test_search_command_shows_model_choices_by_default(monkeypatch, tmp_path) -> None:
    low_quality = parse_gguf_file(
        "org/alpha",
        "alpha-7b-iq2_m.gguf",
        2_000_000_000,
        downloads=12_345,
    )
    balanced = parse_gguf_file(
        "org/alpha",
        "alpha-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=12_345,
    )
    other = parse_gguf_file(
        "org/beta",
        "beta-7b-q4_k_m.gguf",
        4_100_000_000,
        downloads=10_000,
    )

    class FakeSource:
        def search_gguf_files(self, query: str, max_results: int):
            assert query == "alpha"
            assert max_results == 5
            return [low_quality, balanced, other]

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.search.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.search.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(
        app,
        ["search", "--query", "alpha", "--max-results", "5", "--fits-my-pc"],
    )

    assert result.exit_code == 0
    assert "alpha-7b-q4_k_m.gguf" in result.stdout
    assert "alpha-7b-iq2_m.gguf" not in result.stdout
    assert "beta-7b-q4_k_m.gguf" in result.stdout
    assert "excellent" in result.stdout
    assert "12,345" in result.stdout
    assert "llmfit show 1" in result.stdout
    assert (tmp_path / "cache" / "last-model-choices.json").is_file()
    assert not (tmp_path / "cache" / "last-search.json").exists()


def test_find_command_accepts_positional_query_and_ranks_by_default(monkeypatch, tmp_path) -> None:
    balanced = parse_gguf_file(
        "org/alpha",
        "alpha-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=12_345,
    )

    class FakeSource:
        def search_gguf_files(self, query: str, max_results: int):
            assert query == "alpha"
            assert max_results == 5
            return [balanced]

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.search.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.search.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(app, ["find", "alpha", "--max-results", "5"])

    assert result.exit_code == 0
    assert "alpha" in result.stdout
    assert "Best" in result.stdout
    assert "llmfit show 1" in result.stdout
    assert (tmp_path / "cache" / "last-model-choices.json").is_file()


def test_find_command_is_recommendation_first_by_default(monkeypatch, tmp_path) -> None:
    embedding = parse_gguf_file(
        "mixedbread-ai/mxbai-embed-large-v1",
        "gguf/mxbai-embed-large-v1-f16.gguf",
        638_000_000,
        downloads=5_000_000,
    )
    auxiliary = parse_gguf_file(
        "org/gemma",
        "MTP/gemma-4-12b-it-q8_0-MTP.gguf",
        443_000_000,
        downloads=1_000_000,
    )
    chat = parse_gguf_file(
        "unsloth/Qwen3.5-9B-GGUF",
        "Qwen3.5-9B-Q5_K_M.gguf",
        6_100_000_000,
        downloads=900_000,
    )

    class FakeSource:
        def search_gguf_files(self, query: str, max_results: int):
            assert query == "instruct"
            assert max_results == 10
            return [embedding, auxiliary, chat]

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.search.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.search.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(app, ["find"])

    assert result.exit_code == 0
    assert "Your PC" in result.stdout
    assert "Recommended models for this PC" in result.stdout
    assert "Best balance" in result.stdout
    assert "Qwen3.5 9B" in result.stdout
    assert "mxbai" not in result.stdout
    assert "MTP/" not in result.stdout
    assert "Repository" not in result.stdout
    assert "File" not in result.stdout
    assert "llmfit show 1" in result.stdout


def test_find_command_supports_model_categories(monkeypatch, tmp_path) -> None:
    coding_model = parse_gguf_file(
        "unsloth/DeepSeek-Coder-6.7B-GGUF",
        "DeepSeek-Coder-6.7B-Q4_K_M.gguf",
        4_000_000_000,
        downloads=200_000,
    )

    class FakeSource:
        def search_gguf_files(self, query: str, max_results: int):
            assert query == "coder"
            assert max_results == 10
            return [coding_model]

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.search.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.search.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(app, ["find", "--use", "coding"])

    assert result.exit_code == 0
    assert "Use: coding" in result.stdout
    assert "DeepSeek Coder 6.7B" in result.stdout


def test_search_command_can_show_variants(monkeypatch, tmp_path) -> None:
    low_quality = parse_gguf_file(
        "org/alpha",
        "alpha-7b-iq2_m.gguf",
        2_000_000_000,
        downloads=12_345,
    )
    balanced = parse_gguf_file(
        "org/alpha",
        "alpha-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=12_345,
    )

    class FakeSource:
        def search_gguf_files(self, query: str, max_results: int):
            assert query == "alpha"
            assert max_results == 5
            return [low_quality, balanced]

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.search.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.search.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(
        app,
        ["search", "--query", "alpha", "--max-results", "5", "--fits-my-pc", "--variants"],
    )

    assert result.exit_code == 0
    assert "alpha-7b-iq2_m.gguf" in result.stdout
    assert "alpha-7b-q4_k_m.gguf" in result.stdout
    assert "llmfit get 1" in result.stdout
    assert (tmp_path / "cache" / "last-search.json").is_file()


def test_files_command_ranks_files_for_selected_model_and_caches_downloads(
    monkeypatch,
    tmp_path,
) -> None:
    choice = parse_gguf_file(
        "org/alpha",
        "alpha-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=12_345,
    )
    variant_low = parse_gguf_file(
        "org/alpha",
        "alpha-7b-iq2_m.gguf",
        2_000_000_000,
        downloads=12_345,
    )
    variant_balanced = parse_gguf_file(
        "org/alpha",
        "alpha-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=12_345,
    )

    from llmfit.models.search_cache import save_search_results

    choices_path = tmp_path / "cache" / "last-model-choices.json"
    save_search_results(choices_path, [choice])

    class FakeSource:
        def repo_gguf_files(self, repo_id: str, downloads=None):
            assert repo_id == "org/alpha"
            assert downloads == 12_345
            return [variant_low, variant_balanced]

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.files.detect_hardware", _profile)
    monkeypatch.setattr("llmfit.cli.commands.files.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(app, ["show", "1"])

    assert result.exit_code == 0
    assert "Recommended download" in result.stdout
    assert "Balanced choice" in result.stdout
    assert "alpha-7b-q4_k_m.gguf" in result.stdout
    assert "alpha-7b-iq2_m.gguf" in result.stdout
    assert "llmfit get 1" in result.stdout
    assert "llmfit run 1" in result.stdout
    assert "llmfit bench 1" in result.stdout
    assert (tmp_path / "cache" / "last-search.json").is_file()


def test_download_command_accepts_explicit_repo_and_file(monkeypatch, tmp_path) -> None:
    downloaded = DownloadedModel.create(
        repo_id="org/alpha",
        filename="alpha-7b-q4_k_m.gguf",
        local_path=tmp_path / "models" / "alpha-7b-q4_k_m.gguf",
        size_bytes=4_000_000_000,
        quantization="Q4_K_M",
    )

    class FakeSource:
        def download_model(self, *, repo_id, filename, paths, registry, force=False):
            assert repo_id == "org/alpha"
            assert filename == "alpha-7b-q4_k_m.gguf"
            assert force is False
            registry.add(downloaded)
            return downloaded

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.download.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(
        app,
        ["download", "org/alpha", "--file", "alpha-7b-q4_k_m.gguf"],
    )

    assert result.exit_code == 0
    assert "Downloaded" in result.stdout
    assert "alpha-7b-q4_k_m.gguf" in result.stdout


def test_get_command_downloads_cached_file(monkeypatch, tmp_path) -> None:
    cached = parse_gguf_file(
        "org/alpha",
        "alpha-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=12_345,
    )
    downloaded = DownloadedModel.create(
        repo_id="org/alpha",
        filename="alpha-7b-q4_k_m.gguf",
        local_path=tmp_path / "models" / "alpha-7b-q4_k_m.gguf",
        size_bytes=4_000_000_000,
        quantization="Q4_K_M",
    )

    from llmfit.models.search_cache import save_search_results

    save_search_results(tmp_path / "cache" / "last-search.json", [cached])

    class FakeSource:
        def download_model(self, *, repo_id, filename, paths, registry, force=False):
            assert repo_id == "org/alpha"
            assert filename == "alpha-7b-q4_k_m.gguf"
            assert force is False
            registry.add(downloaded)
            return downloaded

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.download.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(app, ["get", "1"])

    assert result.exit_code == 0
    assert "Downloaded" in result.stdout
    assert "alpha-7b-q4_k_m.gguf" in result.stdout


def test_get_command_prefers_ollama_when_available(monkeypatch, tmp_path) -> None:
    cached = parse_gguf_file(
        "unsloth/Llama-3.2-3B-Instruct-GGUF",
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        2_400_000_000,
        downloads=90_000,
    )

    from llmfit.models.search_cache import save_search_results

    save_search_results(tmp_path / "cache" / "last-search.json", [cached])

    pulled = DownloadedModel.create_ollama(
        repo_id="ollama/llama3.2:3b",
        filename="llama3.2:3b",
        ollama_model="llama3.2:3b",
        size_bytes=0,
        quantization="managed",
    )

    class FakeOllama:
        def is_available(self):
            return True

        def pull_model(self, *, model_name, registry):
            assert model_name == "llama3.2:3b"
            registry.add(pulled)
            return pulled

    class FailingHuggingFaceSource:
        def download_model(self, **kwargs):
            raise AssertionError("Hugging Face should not be used when Ollama is available")

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.download.OllamaBackend", lambda: FakeOllama())
    monkeypatch.setattr(
        "llmfit.cli.commands.download.HuggingFaceModelSource",
        lambda: FailingHuggingFaceSource(),
    )

    result = CliRunner().invoke(app, ["get", "1"])

    assert result.exit_code == 0
    assert "Pulled with Ollama" in result.stdout
    assert "llama3.2:3b" in result.stdout
    assert "llmfit run 1" in result.stdout


def test_get_command_can_force_huggingface_source(monkeypatch, tmp_path) -> None:
    cached = parse_gguf_file(
        "org/alpha",
        "alpha-7b-q4_k_m.gguf",
        4_000_000_000,
        downloads=12_345,
    )
    downloaded = DownloadedModel.create(
        repo_id="org/alpha",
        filename="alpha-7b-q4_k_m.gguf",
        local_path=tmp_path / "models" / "alpha-7b-q4_k_m.gguf",
        size_bytes=4_000_000_000,
        quantization="Q4_K_M",
    )

    from llmfit.models.search_cache import save_search_results

    save_search_results(tmp_path / "cache" / "last-search.json", [cached])

    class FakeSource:
        def download_model(self, *, repo_id, filename, paths, registry, force=False):
            assert repo_id == "org/alpha"
            assert filename == "alpha-7b-q4_k_m.gguf"
            registry.add(downloaded)
            return downloaded

    monkeypatch.setenv("LLMFIT_HOME", str(tmp_path))
    monkeypatch.setattr("llmfit.cli.commands.download.HuggingFaceModelSource", lambda: FakeSource())

    result = CliRunner().invoke(app, ["get", "1", "--source", "hf"])

    assert result.exit_code == 0
    assert "Downloaded with Hugging Face" in result.stdout
