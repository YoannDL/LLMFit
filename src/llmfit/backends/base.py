from __future__ import annotations

from dataclasses import dataclass


class BackendMissingError(RuntimeError):
    """Raised when a required runtime backend executable is unavailable."""


@dataclass(frozen=True)
class BackendResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    elapsed_seconds: float

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0
