# TODO

This is the living task list for LLMFit. Move completed work into release notes or changelog entries once those files exist.

## Now

- [x] Draft human-readable README.
- [x] Draft project design document.
- [x] Draft tech stack document.
- [x] Draft file architecture document.
- [x] Draft command behavior document.
- [x] Draft style guidelines.
- [x] Add `AGENTS.md`.
- [x] Add project `.codex/config.toml`.
- [x] Add implementation plan.
- [x] Decide license: MIT.
- [x] Decide package name for PyPI: `llmfit`.
- [x] Scaffold Python package.

## Next

- [x] Create `pyproject.toml`.
- [x] Add `src/llmfit/__init__.py`.
- [x] Add Typer CLI entry point.
- [x] Add basic `llmfit --help` test.
- [x] Add Ruff configuration.
- [x] Add pytest configuration.
- [x] Implement hardware profile data models.
- [x] Implement basic OS, CPU, and RAM detection.

## Later

- [x] Implement Windows GPU/VRAM detection.
- [x] Implement Linux GPU/VRAM detection.
- [x] Implement macOS memory/Metal detection.
- [x] Implement GGUF filename metadata parser.
- [x] Implement fit estimator.
- [x] Integrate Hugging Face GGUF search.
- [x] Split search into model choices and per-model file recommendations.
- [x] Implement model download registry.
- [x] Implement `llama.cpp` backend adapter.
- [x] Implement benchmark runner.
- [x] Add short CLI aliases for the main workflow.
- [x] Make `llmfit find` recommendation-first.
- [x] Add guided first-run and local status commands.
- [x] Add initial troubleshooting documentation.
- [x] Rewrite README for public GitHub positioning.
- [x] Add GitHub issue and pull request templates.
- [x] Add project positioning and launch checklist docs.
- [x] Add beginner-friendly Ollama pull/run path.

## MVP Hardening

- [ ] Add more platform probe fixtures from real machines.
- [ ] Add live Hugging Face integration smoke test marker.
- [ ] Add real `llama.cpp` integration test marker.
- [ ] Improve GGUF metadata extraction beyond filenames.
- [ ] Improve Ollama model matching beyond filename heuristics.

## Research Backlog

- [ ] Investigate reliable GGUF metadata extraction beyond filenames.
- [ ] Investigate automatic `llama.cpp` binary installation options.
- [ ] Investigate community benchmark schema.
- [ ] Investigate distributed inference feasibility.
- [ ] Investigate disk/RAM/VRAM offload strategies for very large models.
