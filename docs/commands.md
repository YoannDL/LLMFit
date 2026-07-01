# CLI Commands

This document describes the intended command surface for the MVP.

## Preferred Workflow

The shortest path for most users is:

```bash
llmfit check
llmfit find
llmfit get 1
llmfit run 1
llmfit status
llmfit doctor
```

When Ollama is installed and LLMFit recognizes a matching Ollama tag, `llmfit get 1` uses Ollama by default. Users who want exact GGUF file control can use:

```bash
llmfit show 1
llmfit get 1 --source hf
llmfit run 1 --backend llama.cpp
llmfit bench 1
```

Longer aliases remain available for compatibility:

- `scan` for `check`
- `search` for `find`
- `files` for `show`
- `download` for `get`
- `benchmark` for `bench`

## `llmfit start`

Runs the guided first-run journey.

Example:

```bash
llmfit start
```

Expected output:

- step-by-step orientation
- PC-aware model recommendations
- next commands for `get`, `run`, and advanced `show`

This command is intentionally non-interactive in the MVP so it works predictably in every terminal.

## `llmfit check`

Scans the current machine and prints a hardware profile.

Example:

```bash
llmfit check
```

Expected output:

- operating system
- CPU name and core count
- total RAM
- detected GPU devices
- estimated VRAM where available
- accelerator hints such as CUDA, ROCm, Metal, or CPU-only

The command should not fail just because GPU details are unavailable. `llmfit scan` is the longer alias.

## `llmfit find`

Recommends GGUF model choices for the current PC.

Example:

```bash
llmfit find
```

Useful options:

```bash
llmfit find
llmfit find qwen
llmfit find qwen --max-results 20
llmfit find qwen --context 4096
llmfit find qwen --variants
llmfit find qwen --no-fits-my-pc
llmfit find --use chat
llmfit find --use coding
llmfit find --use fast
llmfit find --use low-ram
llmfit find --all
```

Expected output:

- short PC summary
- model shortlist
- friendly fit label
- model display name
- approximate size and quality label
- concise reason
- next commands for `llmfit get` and `llmfit show`

LLMFit asks Hugging Face for repositories sorted by downloads. By default, it filters out embedding-only models, rerankers, `mmproj`, and auxiliary GGUF files so `llmfit find` behaves like a recommendation command rather than a raw search. `--all` keeps less curated results.

Use `--variants` to show every GGUF file returned for the inspected repositories. Variant search results are concrete files and can be passed directly to `llmfit get <number>`.

`llmfit search` remains available for flag-driven use, including `llmfit search --query qwen --fits-my-pc`.

## `llmfit show`

Shows the GGUF files for one model choice.

Examples:

```bash
llmfit show 1
llmfit show unsloth/Qwen3.5-4B-GGUF
llmfit show 1 --no-fits-my-pc
```

Expected output:

- recommended download summary
- model repository
- GGUF file name
- file size
- detected quantization
- Hugging Face download count when available
- fit rating and explanation when `--fits-my-pc` is enabled
- next commands for `llmfit get`, `llmfit run`, and `llmfit bench`

By default, `llmfit show` ranks files for the current PC. This is the recommended path after `llmfit find`: choose a model first, then choose the most suitable quantization/file for that model. `llmfit files` is the longer alias.

## `llmfit get`

Downloads or pulls a selected model into the local LLMFit registry.

Examples:

```bash
llmfit get <result-number>
llmfit get llama3.2:3b --source ollama
llmfit get <file-result-number> --source hf
llmfit get <repo-id> --file <filename.gguf>
llmfit get <repo-id>:<filename.gguf>
```

Source options:

- `--source auto`: default. Use Ollama when it is installed and a matching beginner-friendly tag is known; otherwise use Hugging Face.
- `--source ollama`: run `ollama pull <model>`.
- `--source hf`: download the selected GGUF file from Hugging Face.

Expected behavior:

- prefer the beginner-friendly Ollama path when available
- support progress output
- record model metadata in the local registry
- warn for gated or inaccessible models

Numbered downloads come from the latest `llmfit find`, `llmfit show`, or `llmfit find --variants` result. `llmfit download` is the longer alias.

## `llmfit run`

Runs a downloaded model through the matching runtime.

Examples:

```bash
llmfit run 1
llmfit run llama3.2:3b --backend ollama
llmfit run <model-id>
llmfit run ./models/example.gguf
llmfit run <model-id> --prompt "Explain quantization simply."
llmfit run ./models/example.gguf --llama-cpp-path /path/to/llama-cli
```

Expected behavior:

- find the registry entry or model path
- accept recent downloaded model numbers such as `1`
- run Ollama-managed models through `ollama run`
- generate recommended `llama.cpp` settings for GGUF models
- launch the backend
- show the command or a summarized version for transparency
- report clear errors if Ollama or `llama.cpp` is missing

Environment:

```bash
LLMFIT_LLAMA_CPP=/path/to/llama-cli
```

## `llmfit bench`

Runs a repeatable benchmark for a model.

Example:

```bash
llmfit bench 1
llmfit bench <model-id>
llmfit bench ./models/example.gguf --n-predict 128
```

Expected output:

- model
- backend
- context size
- generated tokens
- tokens per second where available
- settings used
- success or failure status
- local benchmark record in the LLMFit data directory

Benchmarking currently requires a GGUF model and `llama.cpp`. Ollama-managed models can still be run with `llmfit run`, but LLMFit does not benchmark them yet. `llmfit benchmark` is the longer alias.

## `llmfit status`

Shows the local dashboard.

Example:

```bash
llmfit status
```

Expected output:

- hardware summary
- runtime readiness for Ollama and `llama.cpp`
- downloaded model count
- recent downloaded models
- latest benchmark speed when available
- next commands for running or benchmarking the latest model when supported

## `llmfit doctor`

Checks whether the local setup is ready to run LLMFit.

Example:

```bash
llmfit doctor
```

Expected output:

- Python version and executable
- detected RAM and accelerator summary
- LLMFit data and model directories
- Hugging Face reachability for model search and downloads
- Ollama availability
- `llama.cpp` availability
- next command for the guided flow

`doctor` is safe to run repeatedly. It does not download models, install runtimes, upload benchmark data, or use cloud inference.

## Later Commands

Potential future commands:

```bash
llmfit models
llmfit config
llmfit backend
llmfit report
```

These are not required for the first implementation unless they become necessary during development.
