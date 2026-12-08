# File Architecture

This document describes the intended project layout.

## Repository Layout

```text
.
  README.md
  CHANGELOG.md
  CONTRIBUTING.md
  LICENSE
  pyproject.toml
  .github/
    workflows/
      ci.yml
  docs/
    IMPLEMENTATION_PLAN.md
    TODO.md
    commands.md
    file-architecture.md
    style-guidelines.md
    tech-stack.md
    plans/
      2026-06-30-llmfit-mvp-implementation.md
      2026-07-01-simpler-user-run-path.md
    design/
      2026-06-30-llmfit-cli-design.md
  src/
    llmfit/
      __init__.py
      cli/
        __init__.py
        app.py
        commands/
          __init__.py
          _resolve.py
          scan.py
          search.py
          files.py
          download.py
          run.py
          benchmark.py
          start.py
          status.py
      hardware/
        __init__.py
        models.py
        detect.py
        windows.py
        linux.py
        macos.py
      models/
        __init__.py
        huggingface.py
        gguf.py
        registry.py
        search_cache.py
      estimator/
        __init__.py
        fit.py
        llama_cpp.py
      backends/
        __init__.py
        base.py
        llama_cpp.py
        ollama.py
      benchmark/
        __init__.py
        runner.py
        results.py
      config/
        __init__.py
        paths.py
        settings.py
  tests/
    hardware/
    models/
    estimator/
    backends/
    cli/
    config/
    benchmark/
    backends/
```

## Design Principles

The CLI should be thin.

Command modules should parse options, call core services, and render output. They should not contain hardware probing, model ranking, or backend execution logic directly.

The core should be reusable.

Anything needed by a future desktop app or library should live outside `llmfit.cli`.

Platform-specific code should be isolated.

Windows, Linux, and macOS probes should share a common hardware profile model so the estimator does not need to know which OS produced the data.

Backends should be swappable.

Ollama is the beginner-friendly backend and `llama.cpp` is the advanced GGUF backend. Runtime execution should go through backend adapters so the CLI can later support vLLM or ExLlamaV2.

## Module Responsibilities

### `cli`

Owns the command-line interface, user prompts, terminal rendering, and exit behavior.

### `hardware`

Detects machine capabilities and returns a normalized hardware profile.

### `models`

Finds model candidates, parses GGUF file metadata, downloads or pulls models, and maintains a local registry.

### `estimator`

Converts hardware and model metadata into fit ratings and recommended runtime settings.

### `backends`

Builds and runs runtime commands. Ollama handles beginner pull/run workflows; `llama.cpp` handles local GGUF execution and benchmarking.

### `benchmark`

Runs repeatable performance tests and records benchmark results.

### `config`

Resolves local directories, settings, environment overrides, and registry paths.

## Data Files

LLMFit should store user data in platform-appropriate directories.

Expected data:

- downloaded model registry
- backend configuration
- benchmark results
- cached model-choice search results
- cached file results for numbered downloads

The location should be overrideable for testing and advanced users.
