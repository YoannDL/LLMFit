from __future__ import annotations

import re
from pathlib import Path

from llmfit.backends.llama_cpp import LlamaCppBackend
from llmfit.benchmark.results import BenchmarkResult
from llmfit.estimator.fit import LlamaCppSettings

TOKENS_PER_SECOND_PATTERN = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*(?:tokens per second|tok/s)",
    flags=re.IGNORECASE,
)

DEFAULT_BENCHMARK_PROMPT = (
    "Explain why local language models benefit from quantization in three concise sentences."
)


def parse_tokens_per_second(output: str) -> float | None:
    match = TOKENS_PER_SECOND_PATTERN.search(output)
    if not match:
        return None
    return float(match.group("value"))


def run_benchmark(
    *,
    model_path: Path,
    backend: LlamaCppBackend,
    settings: LlamaCppSettings,
    n_predict: int,
    prompt: str = DEFAULT_BENCHMARK_PROMPT,
) -> BenchmarkResult:
    backend_result = backend.run_model(
        model_path=model_path,
        settings=settings,
        prompt=prompt,
        n_predict=n_predict,
        interactive=False,
    )
    combined_output = "\n".join([backend_result.stdout, backend_result.stderr])
    return BenchmarkResult.create(
        model=str(model_path),
        backend="llama.cpp",
        command=backend_result.command,
        context_size=settings.context_size,
        generated_tokens=n_predict,
        tokens_per_second=parse_tokens_per_second(combined_output),
        succeeded=backend_result.succeeded,
        elapsed_seconds=backend_result.elapsed_seconds,
    )
