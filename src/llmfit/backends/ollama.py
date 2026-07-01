from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from llmfit.backends.base import BackendMissingError, BackendResult
from llmfit.models.registry import DownloadedModel, ModelRegistry

Runner = Callable[..., subprocess.CompletedProcess[str]]


class OllamaBackend:
    def __init__(
        self,
        *,
        executable: str | Path | None = None,
        executable_resolver: Callable[[], str | None] | None = None,
        runner: Runner | None = None,
    ) -> None:
        self.executable = str(executable) if executable is not None else None
        self.executable_resolver = executable_resolver or _find_ollama_executable
        self.runner = runner or subprocess.run

    def resolve_executable(self) -> str:
        if self.executable:
            return self.executable
        resolved = self.executable_resolver()
        if resolved:
            return resolved
        raise BackendMissingError(
            "Ollama was not found. Install it from https://ollama.com/download"
        )

    def is_available(self) -> bool:
        try:
            self.resolve_executable()
        except BackendMissingError:
            return False
        return True

    def build_pull_command(self, model_name: str) -> list[str]:
        return [self.resolve_executable(), "pull", model_name]

    def build_run_command(self, model_name: str, *, prompt: str | None) -> list[str]:
        command = [self.resolve_executable(), "run", model_name]
        if prompt:
            command.append(prompt)
        return command

    def pull_model(self, *, model_name: str, registry: ModelRegistry) -> DownloadedModel:
        command = self.build_pull_command(model_name)
        start = time.monotonic()
        try:
            completed = self.runner(command, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise BackendMissingError(f"Ollama could not be started: {exc}") from exc
        if int(completed.returncode) != 0:
            message = (completed.stderr or completed.stdout or "ollama pull failed").strip()
            raise BackendMissingError(message)
        model = DownloadedModel.create_ollama(
            repo_id=f"ollama/{model_name}",
            filename=model_name,
            ollama_model=model_name,
            size_bytes=0,
            quantization="managed",
        )
        registry.add(model)
        _ = time.monotonic() - start
        return model

    def run_model(self, *, model_name: str, prompt: str | None) -> BackendResult:
        command = self.build_run_command(model_name, prompt=prompt)
        start = time.monotonic()
        try:
            completed = self.runner(command, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise BackendMissingError(f"Ollama could not be started: {exc}") from exc
        elapsed = time.monotonic() - start
        return BackendResult(
            command=command,
            returncode=int(completed.returncode),
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            elapsed_seconds=elapsed,
        )


def _find_ollama_executable() -> str | None:
    for candidate in ("ollama", "ollama.exe"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None
