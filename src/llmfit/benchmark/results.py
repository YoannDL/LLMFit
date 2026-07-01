from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkResult:
    model: str
    backend: str
    command: list[str]
    context_size: int
    generated_tokens: int
    tokens_per_second: float | None
    succeeded: bool
    elapsed_seconds: float
    created_at: str

    @classmethod
    def create(
        cls,
        *,
        model: str,
        backend: str,
        command: list[str],
        context_size: int,
        generated_tokens: int,
        tokens_per_second: float | None,
        succeeded: bool,
        elapsed_seconds: float,
    ) -> BenchmarkResult:
        return cls(
            model=model,
            backend=backend,
            command=command,
            context_size=context_size,
            generated_tokens=generated_tokens,
            tokens_per_second=tokens_per_second,
            succeeded=succeeded,
            elapsed_seconds=elapsed_seconds,
            created_at=datetime.now(UTC).isoformat(),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "command": self.command,
            "context_size": self.context_size,
            "generated_tokens": self.generated_tokens,
            "tokens_per_second": self.tokens_per_second,
            "succeeded": self.succeeded,
            "elapsed_seconds": self.elapsed_seconds,
            "created_at": self.created_at,
        }


def append_benchmark_result(path: Path, result: BenchmarkResult) -> None:
    existing = load_benchmark_results(path)
    existing.append(result)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"results": [item.to_json() for item in existing]}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_benchmark_results(path: Path) -> list[BenchmarkResult]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    results = []
    for item in payload.get("results", []):
        try:
            results.append(
                BenchmarkResult(
                    model=str(item["model"]),
                    backend=str(item["backend"]),
                    command=[str(part) for part in item["command"]],
                    context_size=int(item["context_size"]),
                    generated_tokens=int(item["generated_tokens"]),
                    tokens_per_second=(
                        None
                        if item.get("tokens_per_second") is None
                        else float(item["tokens_per_second"])
                    ),
                    succeeded=bool(item["succeeded"]),
                    elapsed_seconds=float(item["elapsed_seconds"]),
                    created_at=str(item["created_at"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return results
