# Contributing To LLMFit

LLMFit is early, but the contribution shape is already clear: make local LLM setup easier, safer, and more explainable across ordinary PCs.

## Development Setup

Recommended:

```bash
python -m pip install -e ".[dev]"
```

If you use `uv`, the equivalent workflow is:

```bash
uv pip install -e ".[dev]"
```

## Verification

Run these before opening a pull request:

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

## What To Work On

Good first contribution areas:

- hardware probe fixtures for Windows, Linux, and macOS
- GGUF filename parsing edge cases
- safer fit-estimation heuristics
- clearer CLI output
- `llama.cpp` error handling
- docs and troubleshooting examples

Issue templates are available for bugs, bad model recommendations, feature ideas, and documentation improvements. Bad recommendation reports are especially useful when they include both `llmfit check` output and the exact `llmfit find` or `llmfit show` output.

For project messaging and launch work, see:

- [Project positioning](docs/project-positioning.md)
- [Launch checklist](docs/launch-checklist.md)

## Ground Rules

- Keep CLI handlers thin.
- Keep platform-specific code isolated.
- Add tests for parser, estimator, registry, and backend behavior.
- Do not download large models in automated tests.
- Do not add telemetry or benchmark upload without explicit consent design.
- Explain recommendations in user-facing output.

## Runtime Notes

`llmfit run` and `llmfit benchmark` require a `llama.cpp` executable such as `llama-cli`.

You can point LLMFit at it with:

```bash
set LLMFIT_LLAMA_CPP=C:\path\to\llama-cli.exe
```

On Linux/macOS:

```bash
export LLMFIT_LLAMA_CPP=/path/to/llama-cli
```
