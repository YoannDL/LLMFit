from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_data_path

LLMFIT_HOME_ENV = "LLMFIT_HOME"


@dataclass(frozen=True)
class AppPaths:
    data_dir: Path

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.json"

    @property
    def settings_path(self) -> Path:
        return self.data_dir / "settings.json"

    @property
    def benchmarks_path(self) -> Path:
        return self.data_dir / "benchmarks.json"

    @property
    def search_cache_path(self) -> Path:
        return self.cache_dir / "last-search.json"

    @property
    def model_choices_cache_path(self) -> Path:
        return self.cache_dir / "last-model-choices.json"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


def get_app_paths() -> AppPaths:
    override = os.environ.get(LLMFIT_HOME_ENV)
    if override:
        return AppPaths(Path(override).expanduser().resolve())
    return AppPaths(user_data_path(appname="llmfit", appauthor=False))
