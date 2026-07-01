# Tech Stack and Tools

## Language

LLMFit starts with Python.

Reasons:

- fast MVP development
- strong CLI ecosystem
- easy subprocess and system probing
- good Hugging Face integration
- approachable for open-source contributors

Rust may be introduced later for packaging, lower-level runtime work, or a long-lived desktop backend.

## Runtime Target

Supported platforms from the start:

- Windows
- Linux
- macOS

The MVP should work in CPU-only mode and improve recommendations when GPU information is available.

## Python Tooling

Recommended baseline:

- Python 3.11+
- `uv` for local development and dependency management
- `pyproject.toml` for package metadata
- `typer` for CLI commands
- `rich` for terminal formatting
- `pydantic` or dataclasses for structured internal models
- `platformdirs` for cross-platform config/cache paths
- `huggingface_hub` for model search and downloads
- `pytest` for tests
- `ruff` for linting and formatting

## Runtime Backends

The beginner-friendly default backend is Ollama when it is installed and a matching model tag is known.

The advanced backend is `llama.cpp` for exact GGUF file and quantization control.

The CLI should call locally available runtime executables rather than vendoring runtime binaries in the first implementation.

Ollama support should include:

- executable detection
- `ollama pull <model>`
- `ollama run <model>`
- clear install guidance when missing

`llama.cpp` support should include:

- model path
- prompt or interactive mode
- context size
- GPU layer offload where supported
- batch size where useful
- threads where useful

## Model Source

The first model source remains Hugging Face for recommendation discovery and GGUF downloads.

Ollama is also supported as a beginner-friendly pull/run path for known model families.

The tool should inspect model repository files and prefer explicit `.gguf` downloads over broad repository cloning.

## Optional External Tools

LLMFit may call these tools when available:

- `nvidia-smi` for NVIDIA GPU and VRAM details
- ROCm tools for AMD GPU details
- `system_profiler` on macOS
- Linux system commands such as `lspci`
- PowerShell/WMI on Windows

Missing optional tools should reduce confidence, not break the command.

## Future Technology Options

Potential later additions:

- Rust CLI wrapper or backend service
- desktop UI using Tauri or Electron
- vLLM backend
- ExLlamaV2 backend
- community benchmark API
- distributed inference experiments
