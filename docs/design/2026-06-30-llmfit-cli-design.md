# LLMFit CLI Design

Date: 2026-06-30

## Summary

LLMFit will start as a cross-platform Python CLI that helps users find, download, configure, run, and benchmark local LLMs on ordinary PCs.

The MVP uses Hugging Face for model discovery and advanced GGUF downloads, Ollama for beginner-friendly pull/run workflows, and `llama.cpp` for advanced GGUF execution and benchmarking.

## Goals

- Make local LLM setup easier for users with limited or uncertain hardware.
- Recommend model files that are likely to fit before the user downloads them.
- Use Ollama as the easiest path when a matching beginner-friendly tag is available.
- Generate practical runtime settings for advanced `llama.cpp` runs.
- Provide clear benchmark output that users and contributors can compare.
- Keep the core architecture extensible for later desktop, library, backend, and research work.

## Non-Goals For MVP

- Distributed inference across multiple machines.
- Custom quantization.
- Desktop UI.
- Public benchmark upload service.
- Non-GGUF model formats.
- First-class support for vLLM or ExLlamaV2.
- Fully automatic installation of all GPU driver/runtime dependencies.

## Target Users

- Developers and hobbyists who want to run local LLMs but are unsure which model fits their machine.
- Open-source contributors who want to improve hardware detection, model recommendations, and runtime adapters.
- Users with consumer PCs, laptops, or workstations running Windows, Linux, or macOS.

## Core User Flow

```bash
llmfit check
llmfit find
llmfit get <choice>
llmfit run <model>
llmfit status
```

Advanced users can inspect and download exact GGUF files:

```bash
llmfit show <choice>
llmfit get <choice> --source hf
llmfit run <model> --backend llama.cpp
llmfit bench <model>
```

Longer command aliases remain available for users who prefer explicit names: `scan`, `search`, `files`, `download`, and `benchmark`.

The first experience should answer four questions:

1. What hardware do I have?
2. What can I probably run?
3. What is the easiest way to download and run it?
4. Which advanced GGUF file should I choose if I want manual control?

## Architecture

```text
llmfit/
  cli/
  hardware/
  models/
  estimator/
  backends/
  benchmark/
  config/
```

### CLI Layer

The CLI owns command parsing, terminal output, prompts, and exit codes.

It should be thin. Most logic should live in core modules so a later desktop app or library API can reuse it.

Recommended tools:

- `typer` for commands
- `rich` for tables, progress bars, and readable output

### Hardware Layer

The hardware layer detects system resources through platform-specific probes.

Initial data model:

- operating system
- CPU name and core count
- total system RAM
- detected GPU devices
- estimated VRAM per GPU where available
- accelerator type, such as CUDA, ROCm, Metal, or CPU-only

Platform strategies:

- Windows: Python standard library, WMI or PowerShell fallback, `nvidia-smi` when present
- Linux: `/proc`, `lspci`, `free`, `nvidia-smi`, ROCm tools when present
- macOS: `system_profiler`, unified memory, Metal availability

Hardware detection should degrade gracefully. Missing GPU details should produce warnings, not crashes.

### Model Source Layer

The model layer searches Hugging Face for GGUF-compatible repositories and files.

Initial responsibilities:

- search repositories with GGUF files
- list `.gguf` files for candidate models
- extract useful metadata from file names and sizes
- identify quantization names such as `Q4_K_M`, `Q5_K_M`, and `Q8_0`
- download selected files through `huggingface_hub`
- map common model families to Ollama tags when possible
- store downloaded or pulled model metadata in the local registry

The MVP should prefer transparent output over hidden ranking. Users should see why a model is recommended or rejected.

### Estimator Layer

The estimator predicts whether a model file is likely to run.

Inputs:

- hardware profile
- model file size
- quantization name
- selected context length
- intended backend
- requested CPU/GPU split if provided

Outputs:

- fit rating: excellent, good, possible, risky, not recommended
- estimated memory requirement
- recommended context length
- recommended `llama.cpp` settings
- explanation text

The first estimator can be conservative and heuristic-based. It should be easy to improve as real benchmark data arrives.

### Backend Layer

The backend layer abstracts runtime execution.

MVP backends:

- Ollama
- `llama.cpp`

Responsibilities:

- locate Ollama and run `ollama pull` / `ollama run`
- locate or configure the `llama.cpp` executable
- build command arguments from estimator settings
- launch interactive or single-prompt inference
- capture exit codes, stderr, and basic runtime output
- expose clear errors when the runtime is missing or misconfigured

The backend interface should allow future adapters for vLLM, ExLlamaV2, or other engines.

### Benchmark Layer

The benchmark layer runs repeatable tests.

Initial benchmark:

- fixed prompt
- fixed generation length
- captured tokens per second where available
- runtime command and settings used
- success or failure status

Benchmark results should be stored locally first. Anonymous community reporting can be designed later.

### Config Layer

LLMFit should use a managed local data directory for:

- downloaded model registry
- benchmark results
- user settings
- backend executable paths
- cached search results

The directory must be platform-appropriate and overrideable through an environment variable.

## Error Handling

Errors should be actionable.

Examples:

- If no GPU is found, explain that CPU mode is still possible but slower.
- If Ollama is missing, explain where to install it or how to use the advanced Hugging Face path.
- If `llama.cpp` is missing, explain how to install or configure it.
- If a model is too large, recommend smaller quantizations or smaller model families.
- If Hugging Face access fails, distinguish network errors, gated models, authentication problems, and missing files.

## Testing Strategy

Initial tests should focus on pure logic:

- hardware profile parsing from fixture command outputs
- model file metadata parsing
- fit estimation rules
- backend command construction
- config path resolution

Integration tests can be added for:

- Hugging Face search behind optional network markers
- real `llama.cpp` execution on contributor machines
- real Ollama pull/run checks behind optional local markers
- benchmark parsing against captured sample output

## Open Questions

- Project license: MIT or Apache-2.0.
- Exact package name on PyPI.
- Whether the CLI should offer guided interactive prompts in MVP or remain flag-driven.
- How much automatic Ollama or `llama.cpp` installation should be attempted in the first release.

## MVP Acceptance Criteria

- `llmfit check` prints a useful cross-platform hardware profile.
- `llmfit find` lists GGUF model choices ranked by fit.
- `llmfit show <choice>` lists GGUF file variants for a selected model.
- `llmfit get <choice>` pulls an Ollama model when possible or downloads a selected GGUF file.
- `llmfit run <model>` launches the selected model through Ollama or `llama.cpp`.
- `llmfit bench <model>` records basic speed and configuration data.
- The project has clear documentation for contributors.
