from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from llmfit.backends.base import BackendMissingError, BackendResult
from llmfit.estimator.fit import LlamaCppSettings

Runner = Callable[..., subprocess.CompletedProcess[str]]


class LlamaCppBackend:
    def __init__(
        self,
        *,
        executable: str | Path | None = None,
        executable_resolver: Callable[[], str | None] | None = None,
        runner: Runner | None = None,
    ) -> None:
        self.executable = str(executable) if executable is not None else None
        self.executable_resolver = executable_resolver or _find_llama_cpp_executable
        self.runner = runner or subprocess.run

    def resolve_executable(self) -> str:
        if self.executable:
            return self.executable
        resolved = self.executable_resolver()
        if resolved:
            return resolved
        raise BackendMissingError(
            "llama.cpp executable was not found. Set LLMFIT_LLAMA_CPP or install llama-cli."
        )

    def build_command(
        self,
        *,
        model_path: Path,
        settings: LlamaCppSettings,
        prompt: str | None = None,
        n_predict: int = 128,
        interactive: bool = False,
    ) -> list[str]:
        command = [
            self.resolve_executable(),
            "-m",
            str(model_path),
            "-c",
            str(settings.context_size),
            "-t",
            str(settings.threads),
            "-b",
            str(settings.batch_size),
            "-ngl",
            str(settings.gpu_layers),
            "-n",
            str(n_predict),
        ]
        if prompt is not None:
            command.extend(["-p", prompt])
        if interactive:
            command.append("-i")
        return command

    def run_model(
        self,
        *,
        model_path: Path,
        settings: LlamaCppSettings,
        prompt: str | None,
        n_predict: int,
        interactive: bool,
    ) -> BackendResult:
        command = self.build_command(
            model_path=model_path,
            settings=settings,
            prompt=prompt,
            n_predict=n_predict,
            interactive=interactive,
        )
        start = time.monotonic()
        try:
            completed = self.runner(command, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise BackendMissingError(f"llama.cpp executable could not be started: {exc}") from exc
        elapsed = time.monotonic() - start
        return BackendResult(
            command=command,
            returncode=int(completed.returncode),
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            elapsed_seconds=elapsed,
        )


def _find_llama_cpp_executable() -> str | None:
    env_value = os.environ.get("LLMFIT_LLAMA_CPP")
    if env_value:
        return env_value
    for candidate in ("llama-cli", "llama-cli.exe"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None
