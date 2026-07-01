# Style Guidelines

## Product Principles

LLMFit should be honest, practical, and explainable.

The tool should not promise that oversized models will run well. It should help users understand trade-offs and choose the best realistic option.

## CLI Output

Prefer clear tables, short explanations, and actionable warnings.

Good output should answer:

- what was detected
- what is recommended
- why it is recommended
- what the user can do next

Avoid noisy logs by default. Detailed diagnostic output should be behind a verbose flag.

## Error Messages

Error messages should include:

- what failed
- the likely reason
- the next step

Example:

```text
llama.cpp executable was not found.
Set it with `llmfit config set llama_cpp.path <path>` or install llama.cpp and try again.
```

## Python Code Style

Use:

- type hints for public functions and data models
- small modules with focused responsibilities
- dataclasses or Pydantic models for structured data
- pure functions where practical, especially in estimators
- dependency injection for subprocess runners in tests

Avoid:

- large command functions that mix parsing, business logic, and rendering
- hidden network calls inside estimators
- platform-specific branches spread through unrelated modules
- hardcoded user directories

## Testing Style

Prefer fast tests for core logic.

Use fixtures for:

- hardware command outputs
- Hugging Face file listings
- `llama.cpp` benchmark output
- config directory paths

Network and real-runtime tests should be optional and clearly marked.

## Documentation Style

Docs should be written for contributors and curious users.

Use plain language first, technical details second.

When a limitation exists, name it directly and explain the planned path forward.

## Compatibility Style

Cross-platform behavior matters from the beginning.

Code should avoid assuming:

- POSIX paths
- Linux-only commands
- NVIDIA-only GPUs
- GPU availability
- a specific shell

When full detection is impossible, return partial data with confidence notes instead of failing.
