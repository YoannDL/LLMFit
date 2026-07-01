from __future__ import annotations

from pathlib import Path

import typer

from llmfit.models.registry import ModelRegistry


def resolve_model_path(target: str, registry: ModelRegistry) -> Path:
    path = Path(target).expanduser()
    if path.exists():
        return path.resolve()

    if target.isdigit():
        registered_by_number = registry.get_by_number(int(target))
        if registered_by_number is not None:
            return registered_by_number.local_path

    registered = registry.get(target)
    if registered is not None:
        return registered.local_path

    raise typer.BadParameter(f"model '{target}' is neither a local path nor a registry id")
