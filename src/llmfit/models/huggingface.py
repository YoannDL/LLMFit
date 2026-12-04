from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from llmfit.config.paths import AppPaths
from llmfit.models.gguf import GGUFFile, is_gguf_filename, parse_gguf_file
from llmfit.models.registry import DownloadedModel, ModelRegistry

Downloader = Callable[..., str]


class HuggingFaceModelSource:
    def __init__(self, *, api: Any | None = None, downloader: Downloader | None = None) -> None:
        self.api = api or HfApi()
        self.downloader = downloader or hf_hub_download

    def search_gguf_files(self, *, query: str = "", max_results: int = 10) -> list[GGUFFile]:
        models = self.api.list_models(
            filter="gguf",
            search=query or None,
            sort="downloads",
            limit=max_results,
        )

        results: list[GGUFFile] = []
        for model_info in models:
            repo_id = _repo_id(model_info)
            if not repo_id:
                continue
            results.extend(self._repo_gguf_files(repo_id, downloads=_downloads(model_info)))
        return results

    def repo_gguf_files(self, repo_id: str, *, downloads: int | None = None) -> list[GGUFFile]:
        return self._repo_gguf_files(repo_id, downloads=downloads)

    def download_model(
        self,
        *,
        repo_id: str,
        filename: str,
        paths: AppPaths,
        registry: ModelRegistry,
        force: bool = False,
    ) -> DownloadedModel:
        paths.ensure_directories()
        repo_dir = paths.models_dir / _safe_repo_dir(repo_id)
        local_path = Path(
            self.downloader(
                repo_id=repo_id,
                filename=filename,
                repo_type="model",
                local_dir=repo_dir,
                force_download=force,
            )
        )
        size_bytes = local_path.stat().st_size if local_path.exists() else 0
        metadata = parse_gguf_file(repo_id=repo_id, filename=filename, size_bytes=size_bytes)
        downloaded = DownloadedModel.create(
            repo_id=repo_id,
            filename=filename,
            local_path=local_path,
            size_bytes=size_bytes,
            quantization=metadata.quantization,
        )
        registry.add(downloaded)
        return downloaded

    def _repo_gguf_files(self, repo_id: str, *, downloads: int | None) -> list[GGUFFile]:
        try:
            info = self.api.model_info(repo_id, files_metadata=True)
        except Exception:
            return []

        results: list[GGUFFile] = []
        for sibling in getattr(info, "siblings", []) or []:
            filename = getattr(sibling, "rfilename", None)
            if not filename or not is_gguf_filename(str(filename)):
                continue
            size = getattr(sibling, "size", None)
            if size is None:
                continue
            results.append(parse_gguf_file(repo_id, str(filename), int(size), downloads=downloads))
        return results


def _repo_id(model_info: Any) -> str | None:
    value = getattr(model_info, "modelId", None) or getattr(model_info, "id", None)
    return str(value) if value else None


def _downloads(model_info: Any) -> int | None:
    value = getattr(model_info, "downloads", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_repo_dir(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", repo_id).strip("-")
