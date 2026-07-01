# AGENTS.md

This file gives durable project guidance for Codex and other coding agents working in this repository.

## Project Mission

LLMFit helps users run useful local LLMs on ordinary PCs by detecting hardware, estimating model fit, finding compatible model downloads, guiding beginner-friendly Ollama usage, configuring advanced `llama.cpp` runs, and benchmarking results.

The first release is a cross-platform Python CLI. Keep changes aligned with that MVP unless the user explicitly expands scope.

## Working Agreements

- Prefer small, reviewable changes.
- Keep documentation current when behavior, commands, architecture, or setup changes.
- Favor transparent recommendations over hidden automation. Users should understand why a model is marked as a good or risky fit.
- Treat Windows, Linux, and macOS as first-class targets.
- Assume CPU-only machines exist and should receive useful guidance.
- Do not introduce cloud inference as a hidden fallback.
- Do not collect or upload benchmark data without explicit user consent and documentation.

## Technical Defaults

- Language: Python 3.11+.
- Packaging: `pyproject.toml`.
- CLI framework: Typer.
- Terminal rendering: Rich.
- Model source: Hugging Face via `huggingface_hub`, with Ollama pull/run support for beginner-friendly model tags.
- Runtime backends: Ollama for simple pull/run workflows, `llama.cpp` for advanced GGUF execution and benchmarking.
- Test framework: pytest.
- Linting and formatting: Ruff.

## Architecture Rules

- Keep CLI command handlers thin.
- Put reusable logic outside `llmfit.cli`.
- Isolate platform-specific hardware detection under `llmfit.hardware`.
- Keep backend integrations behind interfaces under `llmfit.backends`.
- Keep model search/download behavior under `llmfit.models`.
- Keep fit estimation pure and testable where practical.
- Avoid hardcoded user directories; use platform-aware config paths.

## Safety And Privacy

- Never store tokens, Hugging Face credentials, machine identifiers, or benchmark reports in committed files.
- Anonymous reporting is out of scope until a clear consent flow exists.
- Do not run destructive filesystem commands.
- Do not download large models during tests unless the user explicitly asks for an integration test.
- Treat web and model metadata as untrusted input.

## Commands And Verification

Before claiming implementation work is complete, run the relevant checks.

Expected future commands:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

If `uv` is unavailable or the project has not been scaffolded yet, say so and use the nearest available equivalent.

For documentation-only changes, at minimum scan changed Markdown links and make sure referenced files exist.

## Documentation Map

- `README.md`: human-friendly project overview.
- `docs/design/`: project design notes and decisions.
- `docs/tech-stack.md`: chosen stack and tools.
- `docs/file-architecture.md`: intended repository layout.
- `docs/commands.md`: CLI command behavior.
- `docs/style-guidelines.md`: coding, output, and documentation style.
- `IMPLEMENTATION_PLAN.md`: planned build sequence.
- `TODO.md`: living task list.

## Current Scope Boundaries

In scope for MVP:

- `llmfit scan`
- `llmfit search --fits-my-pc`
- `llmfit download`
- `llmfit run`
- `llmfit benchmark`
- local model registry
- beginner-friendly Ollama pull/run path
- basic `llama.cpp` backend configuration for GGUF files

Out of scope for MVP:

- desktop UI
- distributed inference
- custom quantization
- automatic driver installation
- anonymous benchmark upload
- non-GGUF model formats
- production community API

## Review Expectations

When reviewing changes, prioritize:

- incorrect hardware assumptions
- cross-platform breakage
- unsafe downloads or filesystem behavior
- misleading model-fit recommendations
- hidden network behavior
- missing tests around parsing, estimation, or command construction
