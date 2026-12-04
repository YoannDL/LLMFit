from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

QUANTIZATION_PATTERN = re.compile(
    r"(?P<quant>(?:IQ\d(?:_[A-Z0-9]+)+)|(?:Q\d(?:_[A-Z0-9]+)*))",
    flags=re.IGNORECASE,
)
PARAMETER_PATTERN = re.compile(r"(?<![\d.])(?P<count>\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")


@dataclass(frozen=True)
class GGUFFile:
    repo_id: str
    filename: str
    size_bytes: int
    quantization: str
    parameter_count_b: float | None
    family: str
    downloads: int | None = None

    @property
    def model_id(self) -> str:
        return f"{self.repo_id}:{self.filename}"

    @property
    def display_name(self) -> str:
        return f"{self.repo_id} / {self.filename}"


def parse_gguf_file(
    repo_id: str,
    filename: str,
    size_bytes: int,
    *,
    downloads: int | None = None,
) -> GGUFFile:
    stem = Path(filename).name.removesuffix(".gguf").removesuffix(".GGUF")
    return GGUFFile(
        repo_id=repo_id,
        filename=filename,
        size_bytes=size_bytes,
        quantization=_parse_quantization(stem),
        parameter_count_b=_parse_parameter_count(stem),
        family=_parse_family(stem),
        downloads=downloads,
    )


def is_gguf_filename(filename: str) -> bool:
    return filename.lower().endswith(".gguf")


def _parse_quantization(stem: str) -> str:
    match = QUANTIZATION_PATTERN.search(stem)
    if not match:
        return "unknown"
    return match.group("quant").upper()


def _parse_parameter_count(stem: str) -> float | None:
    match = PARAMETER_PATTERN.search(stem)
    if not match:
        return None
    return float(match.group("count"))


def _parse_family(stem: str) -> str:
    cleaned = stem.replace("_", "-")
    for token in cleaned.split("-"):
        token = token.strip(". ").lower()
        if token:
            return token
    return "unknown"
