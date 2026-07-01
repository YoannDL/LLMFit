# LLMFit MVP Implementation Plan

> **For agentic workers:** Implement this plan task-by-task with test-first changes. Keep all planning and project artifacts under project-owned paths such as `docs/plans/`.

**Goal:** Build a production-ready CLI MVP that can scan hardware, search Hugging Face for GGUF models, recommend compatible files, download a selected model, run it with `llama.cpp`, and benchmark it.

**Architecture:** The CLI remains thin and delegates to reusable modules. Hardware detection, model metadata, estimation, registry, runtime backends, and benchmarks are separated so a later desktop app or library can reuse them.

**Tech Stack:** Python 3.11+, Typer, Rich, platformdirs, huggingface_hub, pytest, Ruff.

---

## Task 1: Repository Foundation

**Files:**

- Create: `pyproject.toml`
- Create: `src/llmfit/__init__.py`
- Create: `src/llmfit/__main__.py`
- Create: `src/llmfit/cli/app.py`
- Create: `tests/cli/test_app.py`

**Steps:**

- Write a failing CLI smoke test for `llmfit --help`.
- Run `uv run pytest tests/cli/test_app.py -v` and confirm the test fails because the package does not exist.
- Add package metadata, dependencies, CLI entry point, and a Typer app.
- Run the CLI smoke test and confirm it passes.
- Run `uv run ruff check .`.

## Task 2: Hardware Scan

**Files:**

- Create: `src/llmfit/hardware/models.py`
- Create: `src/llmfit/hardware/detect.py`
- Create: `src/llmfit/hardware/windows.py`
- Create: `src/llmfit/hardware/linux.py`
- Create: `src/llmfit/hardware/macos.py`
- Create: `src/llmfit/cli/commands/scan.py`
- Create: `tests/hardware/test_detect.py`
- Create: `tests/cli/test_scan.py`

**Steps:**

- Write failing tests for normalized hardware profiles, byte formatting, and CPU-only fallback.
- Add dataclasses for `HardwareProfile` and `GPUDevice`.
- Implement generic OS, CPU, core count, and RAM detection.
- Add best-effort platform GPU probes that return warnings instead of raising on missing tools.
- Add `llmfit check` / `llmfit scan` rendering through Rich.
- Run hardware and scan tests.

## Task 3: GGUF Metadata And Fit Estimation

**Files:**

- Create: `src/llmfit/models/gguf.py`
- Create: `src/llmfit/estimator/fit.py`
- Create: `tests/models/test_gguf.py`
- Create: `tests/estimator/test_fit.py`

**Steps:**

- Write failing tests for parsing common GGUF filenames and quantization names.
- Implement `GGUFFile` metadata parsing from repo id, filename, and size.
- Write failing tests for fit ratings across small, medium, risky, and oversized model files.
- Implement conservative memory estimation and recommendation explanations.
- Run model and estimator tests.

## Task 4: Config Paths And Registry

**Files:**

- Create: `src/llmfit/config/paths.py`
- Create: `src/llmfit/models/registry.py`
- Create: `tests/config/test_paths.py`
- Create: `tests/models/test_registry.py`

**Steps:**

- Write failing tests for environment-overridden data directories.
- Implement platform-aware data, model, cache, and registry paths.
- Write failing tests for storing and reading downloaded model records.
- Implement JSON registry read/write with stable model ids.
- Run config and registry tests.

## Task 5: Hugging Face Search And Download

**Files:**

- Create: `src/llmfit/models/huggingface.py`
- Create: `src/llmfit/cli/commands/search.py`
- Create: `src/llmfit/cli/commands/files.py`
- Create: `src/llmfit/cli/commands/download.py`
- Create: `tests/models/test_huggingface.py`
- Create: `tests/cli/test_search_download.py`

**Steps:**

- Write failing tests around a fake Hugging Face client and fixture file lists.
- Implement GGUF repository/file discovery without live network tests.
- Rank model choices and file variants through the estimator.
- Implement `get` / `download` through an injectable downloader and registry write.
- Add CLI output for find/show/get and their longer aliases.
- Run Hugging Face and CLI tests.

## Task 6: llama.cpp Backend

**Files:**

- Create: `src/llmfit/backends/base.py`
- Create: `src/llmfit/backends/llama_cpp.py`
- Create: `src/llmfit/cli/commands/run.py`
- Create: `tests/backends/test_llama_cpp.py`
- Create: `tests/cli/test_run.py`

**Steps:**

- Write failing tests for executable discovery, missing executable errors, and command construction.
- Implement the backend interface and `llama.cpp` adapter.
- Write failing CLI tests for local path and registry id resolution.
- Implement `llmfit run` with prompt and interactive modes.
- Run backend and run-command tests.

## Task 7: Benchmark

**Files:**

- Create: `src/llmfit/benchmark/results.py`
- Create: `src/llmfit/benchmark/runner.py`
- Create: `src/llmfit/cli/commands/benchmark.py`
- Create: `tests/benchmark/test_runner.py`
- Create: `tests/cli/test_benchmark.py`

**Steps:**

- Write failing tests for parsing tokens-per-second output from sample backend text.
- Implement benchmark result models and output parsing.
- Write failing tests for storing benchmark results locally.
- Implement `llmfit bench` / `llmfit benchmark`.
- Run benchmark tests.

## Task 8: Production Readiness Pass

**Files:**

- Modify: `README.md`
- Modify: `docs/commands.md`
- Modify: `docs/file-architecture.md`
- Modify: `TODO.md`
- Create: `LICENSE`
- Create: `CONTRIBUTING.md`

**Steps:**

- Update docs with real installation, development, and command examples.
- Choose the MIT license unless project direction changes before release.
- Mark completed MVP tasks in `TODO.md`.
- Run `uv run pytest`.
- Run `uv run ruff check .`.
- Run `uv run ruff format --check .`.
- Manually run `uv run llmfit --help` and `uv run llmfit check`.
