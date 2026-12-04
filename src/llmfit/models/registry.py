from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DownloadedModel:
    id: str
    repo_id: str
    filename: str
    local_path: Path
    size_bytes: int
    quantization: str
    downloaded_at: str
    source: str = "huggingface"
    ollama_model: str | None = None

    @classmethod
    def create(
        cls,
        *,
        repo_id: str,
        filename: str,
        local_path: Path,
        size_bytes: int,
        quantization: str,
        downloaded_at: str | None = None,
    ) -> DownloadedModel:
        return cls(
            id=stable_model_id(repo_id, filename),
            repo_id=repo_id,
            filename=filename,
            local_path=Path(local_path),
            size_bytes=size_bytes,
            quantization=quantization,
            downloaded_at=downloaded_at or datetime.now(UTC).isoformat(),
            source="huggingface",
            ollama_model=None,
        )

    @classmethod
    def create_ollama(
        cls,
        *,
        repo_id: str,
        filename: str,
        ollama_model: str,
        size_bytes: int,
        quantization: str,
        downloaded_at: str | None = None,
    ) -> DownloadedModel:
        return cls(
            id=stable_model_id(repo_id, filename),
            repo_id=repo_id,
            filename=filename,
            local_path=Path("ollama") / ollama_model,
            size_bytes=size_bytes,
            quantization=quantization,
            downloaded_at=downloaded_at or datetime.now(UTC).isoformat(),
            source="ollama",
            ollama_model=ollama_model,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "repo_id": self.repo_id,
            "filename": self.filename,
            "local_path": str(self.local_path),
            "size_bytes": self.size_bytes,
            "quantization": self.quantization,
            "downloaded_at": self.downloaded_at,
            "source": self.source,
            "ollama_model": self.ollama_model,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> DownloadedModel:
        return cls(
            id=str(data["id"]),
            repo_id=str(data["repo_id"]),
            filename=str(data["filename"]),
            local_path=Path(str(data["local_path"])),
            size_bytes=int(data["size_bytes"]),
            quantization=str(data.get("quantization", "unknown")),
            downloaded_at=str(data["downloaded_at"]),
            source=str(data.get("source", "huggingface")),
            ollama_model=None if data.get("ollama_model") is None else str(data["ollama_model"]),
        )


class ModelRegistry:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._models = self._load()

    def add(self, model: DownloadedModel) -> None:
        self._models[model.id] = model
        self.save()

    def get(self, model_id: str) -> DownloadedModel | None:
        return self._models.get(model_id)

    def get_by_number(self, number: int) -> DownloadedModel | None:
        if number < 1:
            return None
        models = sorted(
            self._models.values(),
            key=lambda item: (item.downloaded_at, item.id),
            reverse=True,
        )
        index = number - 1
        if index >= len(models):
            return None
        return models[index]

    def get_by_path(self, path: Path) -> DownloadedModel | None:
        target = Path(path)
        for model in self._models.values():
            if model.local_path == target:
                return model
        return None

    def get_by_ollama_model(self, model_name: str) -> DownloadedModel | None:
        for model in self._models.values():
            if model.source == "ollama" and model.ollama_model == model_name:
                return model
        return None

    def list_models(self) -> list[DownloadedModel]:
        return sorted(self._models.values(), key=lambda item: item.id)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"models": [model.to_json() for model in self.list_models()]}
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def _load(self) -> dict[str, DownloadedModel]:
        if not self.path.exists():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        models = {}
        for item in payload.get("models", []):
            try:
                model = DownloadedModel.from_json(item)
            except (KeyError, TypeError, ValueError):
                continue
            models[model.id] = model
        return models


def stable_model_id(repo_id: str, filename: str) -> str:
    raw = f"{repo_id}--{Path(filename).name}"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-").lower()
    return re.sub(r"-+", "-", slug)
