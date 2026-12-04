from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llmfit.models.gguf import GGUFFile, parse_gguf_file


def save_search_results(path: Path, models: list[GGUFFile]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "results": [
            {
                "repo_id": model.repo_id,
                "filename": model.filename,
                "size_bytes": model.size_bytes,
                "downloads": model.downloads,
            }
            for model in models
        ]
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_search_results(path: Path) -> list[GGUFFile]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    results = []
    for item in payload.get("results", []):
        model = _parse_cache_item(item)
        if model is not None:
            results.append(model)
    return results


def _parse_cache_item(item: dict[str, Any]) -> GGUFFile | None:
    try:
        return parse_gguf_file(
            repo_id=str(item["repo_id"]),
            filename=str(item["filename"]),
            size_bytes=int(item["size_bytes"]),
            downloads=None if item.get("downloads") is None else int(item["downloads"]),
        )
    except (KeyError, TypeError, ValueError):
        return None
