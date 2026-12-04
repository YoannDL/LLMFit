# Implementation Plan

This plan turns the LLMFit design into a working CLI MVP.

## Milestone 0: Repository Foundation

Goal: establish the project structure, tooling, and contributor baseline.

Tasks:

- Create `pyproject.toml`.
- Add `src/llmfit/` package skeleton.
- Add CLI entry point.
- Add pytest and ruff configuration.
- Add initial smoke test.
- Add license decision.
- Add contribution guide if needed.

Exit criteria:

- `llmfit --help` runs locally.
- `uv run pytest` runs at least one test.
- `uv run ruff check .` passes.

## Milestone 1: Hardware Scan

Goal: provide a useful cross-platform hardware profile.

Tasks:

- Define normalized hardware data models.
- Implement generic OS, CPU, and RAM detection.
- Implement Windows GPU/VRAM probe.
- Implement Linux GPU/VRAM probe.
- Implement macOS unified memory and Metal probe.
- Add graceful fallback behavior when optional tools are missing.
- Render `llmfit check` / `llmfit scan` output using Rich.

Exit criteria:

- `llmfit check` prints OS, CPU, RAM, and best-effort accelerator details.
- Tests cover parsing and fallback behavior.

## Milestone 2: GGUF Metadata And Fit Estimation

Goal: estimate whether a GGUF file is likely to run on the detected hardware.

Tasks:

- Parse GGUF-like filenames for model family, size, and quantization.
- Define fit ratings: excellent, good, possible, risky, not recommended.
- Estimate memory requirements from file size, quantization, context length, and overhead.
- Generate recommended context size and `llama.cpp` settings.
- Explain recommendation reasons in human-readable text.

Exit criteria:

- Estimator can rank sample GGUF files against fixture hardware profiles.
- Tests cover common quantizations and memory edge cases.

## Milestone 3: Hugging Face Search

Goal: find GGUF model files that fit the user's machine.

Tasks:

- Add `huggingface_hub` integration.
- Search GGUF-compatible repositories.
- List `.gguf` files for candidate repositories.
- Extract file sizes and quantization metadata.
- Rank results using the estimator.
- Show distinct model choices by default, with a follow-up file view for quantization selection.
- Render recommendation-first `llmfit find` output.

Exit criteria:

- Search returns a ranked table of candidate model choices.
- `llmfit show <choice>` returns ranked GGUF file variants for the selected model.
- Network behavior is isolated behind testable interfaces.
- Offline tests use fixtures rather than live Hugging Face calls.

## Milestone 4: Model Download And Registry

Goal: download or pull selected models and remember local metadata.

Tasks:

- Define local model directory and registry paths.
- Implement model download with progress output.
- Implement Ollama pull support for beginner-friendly model tags.
- Record repo id, filename, local path, file size, quantization, and download time.
- Record source/runtime metadata for Ollama-managed models.
- Support selecting by explicit repo/file and by recent search result number.
- Add clear handling for gated, missing, or inaccessible files.

Exit criteria:

- `llmfit get` stores a GGUF file and registry record.
- `llmfit get --source ollama` pulls an Ollama model and stores a registry record.
- Existing downloads are detected and not duplicated by default.

## Milestone 5: llama.cpp Backend

Goal: run downloaded models through Ollama or local GGUF models with generated settings.

Tasks:

- Define backend interface.
- Add Ollama executable discovery/configuration.
- Add `llama.cpp` executable path discovery/configuration.
- Run Ollama-managed registry entries through `ollama run`.
- Build command arguments from estimator recommendations.
- Support single-prompt run mode.
- Support interactive run mode if available in the selected executable.
- Capture backend failures and display actionable errors.

Exit criteria:

- `llmfit run <model>` launches Ollama for an Ollama-managed registry entry.
- `llmfit run <model>` launches `llama.cpp` for a local GGUF file.
- Backend command construction is covered by tests.

## Milestone 6: Benchmark

Goal: measure basic runtime performance.

Tasks:

- Define a fixed benchmark prompt and generation length.
- Run benchmark through the backend.
- Parse tokens/sec from backend output where available.
- Store benchmark result locally.
- Render benchmark summary.

Exit criteria:

- `llmfit bench <model>` records model, backend, settings, success/failure, and speed when available.
- Tests cover benchmark result parsing from fixture output.

## Milestone 7: MVP Polish

Goal: make the project understandable and ready for early open-source testers.

Tasks:

- Add install instructions.
- Add common troubleshooting notes.
- Add example workflows.
- Review CLI help text.
- Confirm docs match actual commands.
- Tag known limitations.

Exit criteria:

- A new contributor can clone, install, run tests, scan hardware, search, and run a local model by following the README.

## Later Work

- Anonymous benchmark reports with explicit consent.
- More runtime backends.
- Desktop app.
- Library API.
- Distributed or multi-machine experiments.
- Smarter estimator trained from community benchmark data.
