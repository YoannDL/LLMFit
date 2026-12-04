# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-04

First tagged release.

### Added

- `llmfit check`: detect OS, CPU, RAM and GPU/VRAM on Windows, Linux and macOS.
- `llmfit find` / `show`: search Hugging Face for GGUF models and rank them against
  this machine, with chat, coding, fast and low-RAM categories.
- `llmfit get`: download through Ollama when a matching tag exists, otherwise a
  Hugging Face GGUF file; downloads are tracked in a local registry.
- `llmfit run` and `llmfit bench`: run and benchmark GGUF models with `llama.cpp`.
- `llmfit start`, `status` and `doctor`: guided first run, local state and runtime checks.
- Package import test, CLI smoke test, and a CI job that installs the built wheel in
  a clean virtual environment.
- `scripts/record_demo.py` to record the README terminal demo from a real run.

### Fixed

- The `llmfit.models` package and its tests were missing from the repository because
  an unanchored `models/` rule in `.gitignore` matched them, so fresh clones failed
  with `ModuleNotFoundError`. The rules are now anchored to the repository root.

### Changed

- Planning documents moved under `docs/`; agent-specific tooling files removed.
- CI runs with read-only permissions and only on pushes to `main` and on pull requests.

[Unreleased]: https://github.com/YoannDL/LLMFit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/YoannDL/LLMFit/releases/tag/v0.1.0
