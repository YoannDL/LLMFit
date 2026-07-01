# Project Positioning

This document keeps the public story for LLMFit consistent across the README, GitHub description, package metadata, launch posts, and future website copy.

## Name

Primary name: `LLMFit`

Why it works:

- Short and readable.
- Explains the core job: finding the model that fits your machine.
- Works as a CLI command: `llmfit`.
- Leaves room for future desktop and dashboard experiences.

Avoid changing the name unless there is a clear packaging, trademark, or community reason. Renaming later is expensive because it affects the PyPI name, command name, docs, screenshots, links, and search history.

## One-Line Description

Find the best local GGUF LLM your PC can actually run.

## Short Description

LLMFit scans your PC, recommends local models that should fit, uses Ollama for the easiest pull/run path when possible, and keeps Hugging Face GGUF + `llama.cpp` available for advanced control.

## Audience

- People trying local AI for the first time.
- Developers with ordinary laptops or desktops.
- CPU-only users who need honest guidance.
- Local AI users tired of guessing which model or GGUF file to download.
- Contributors who can improve hardware detection, model filtering, and fit estimation.

## Core Promise

LLMFit should answer three questions quickly:

1. What can this PC run?
2. Which model file should I download?
3. What command do I run next?

## Differentiators

- Recommendation-first instead of search-result-first.
- PC-aware ranking, not only model popularity.
- Human-readable reasons for each recommendation.
- Ollama as the beginner path, Hugging Face GGUF + `llama.cpp` as the advanced path.
- GGUF file selection after the model choice, not before.
- Local-only by default: no hidden cloud fallback and no telemetry.

## GitHub About Text

Find the best local GGUF LLM your PC can actually run.

## Suggested GitHub Topics

```text
llm local-llm gguf llama-cpp huggingface model-recommendation ai-tools cli python
```

## Launch Principles

- Lead with the problem: people waste time downloading model files that do not run well.
- Show the CLI journey in the first screen: `llmfit start`, `find`, `show`, `get`, `run`, `bench`.
- Include real terminal output, not abstract claims.
- Make contribution paths obvious, especially recommendation-quality reports.
- Keep claims honest while the estimator is heuristic-based.
