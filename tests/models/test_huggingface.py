from dataclasses import dataclass
from pathlib import Path

from llmfit.config.paths import AppPaths
from llmfit.models.huggingface import HuggingFaceModelSource
from llmfit.models.registry import ModelRegistry


@dataclass
class _ModelInfo:
    modelId: str
    siblings: list[object] | None = None
    downloads: int | None = None


@dataclass
class _Sibling:
    rfilename: str
    size: int


class _FakeApi:
    def list_models(self, **kwargs):
        assert kwargs["filter"] == "gguf"
        assert kwargs["sort"] == "downloads"
        return [_ModelInfo("org/alpha", downloads=10_000), _ModelInfo("org/beta", downloads=100)]

    def model_info(self, repo_id: str, **kwargs):
        assert kwargs["files_metadata"] is True
        if repo_id == "org/alpha":
            return _ModelInfo(
                "org/alpha",
                [
                    _Sibling("alpha-7b-q4_k_m.gguf", 4_000_000_000),
                    _Sibling("README.md", 1000),
                ],
            )
        return _ModelInfo("org/beta", [_Sibling("beta-70b-q4_k_m.gguf", 42_000_000_000)])


def test_search_gguf_files_uses_model_info_file_sizes() -> None:
    source = HuggingFaceModelSource(api=_FakeApi())

    results = source.search_gguf_files(query="alpha", max_results=10)

    assert [result.filename for result in results] == [
        "alpha-7b-q4_k_m.gguf",
        "beta-70b-q4_k_m.gguf",
    ]
    assert results[0].repo_id == "org/alpha"
    assert results[0].quantization == "Q4_K_M"
    assert results[0].size_bytes == 4_000_000_000
    assert results[0].downloads == 10_000


def test_search_gguf_files_does_not_let_first_repo_variants_starve_later_repos() -> None:
    class VariantHeavyApi:
        def list_models(self, **kwargs):
            return [
                _ModelInfo("org/alpha", downloads=10_000),
                _ModelInfo("org/beta", downloads=9_000),
            ]

        def model_info(self, repo_id: str, **kwargs):
            if repo_id == "org/alpha":
                return _ModelInfo(
                    "org/alpha",
                    [
                        _Sibling("alpha-q2_k.gguf", 2_000_000_000),
                        _Sibling("alpha-q3_k_m.gguf", 3_000_000_000),
                        _Sibling("alpha-q4_k_m.gguf", 4_000_000_000),
                    ],
                    downloads=10_000,
                )
            return _ModelInfo(
                "org/beta",
                [_Sibling("beta-q4_k_m.gguf", 4_000_000_000)],
                downloads=9_000,
            )

    source = HuggingFaceModelSource(api=VariantHeavyApi())

    results = source.search_gguf_files(query="qwen", max_results=2)

    assert {result.repo_id for result in results} == {"org/alpha", "org/beta"}


def test_download_model_records_download_in_registry(tmp_path) -> None:
    target_file = tmp_path / "models" / "org--alpha" / "alpha-7b-q4_k_m.gguf"

    def fake_downloader(**kwargs) -> str:
        assert kwargs["repo_id"] == "org/alpha"
        assert kwargs["filename"] == "alpha-7b-q4_k_m.gguf"
        target_file.parent.mkdir(parents=True)
        target_file.write_bytes(b"model")
        return str(target_file)

    paths = AppPaths(tmp_path)
    registry = ModelRegistry(paths.registry_path)
    source = HuggingFaceModelSource(api=_FakeApi(), downloader=fake_downloader)

    downloaded = source.download_model(
        repo_id="org/alpha",
        filename="alpha-7b-q4_k_m.gguf",
        paths=paths,
        registry=registry,
    )

    assert downloaded.local_path == Path(target_file)
    assert downloaded.size_bytes == 5
    assert downloaded.quantization == "Q4_K_M"
    assert ModelRegistry(paths.registry_path).get(downloaded.id) == downloaded
