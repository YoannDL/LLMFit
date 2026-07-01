# Simpler User Run Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make LLMFit easier for users to install, diagnose, and run by adding runtime checks, clearer guidance, and bootstrap scripts.

**Architecture:** Add a thin `doctor` CLI command that composes existing hardware, path, and backend detection. Keep runtime setup text in a small reusable CLI helper so `run`, `bench`, and `doctor` stay consistent. Update public docs and local bootstrap scripts without adding hidden downloads or cloud fallback.

**Tech Stack:** Python 3.11+, Typer, Rich, pytest, Ruff, PowerShell, POSIX shell.

---

### Task 1: Doctor Command

**Files:**
- Create: `src/llmfit/cli/commands/doctor.py`
- Modify: `src/llmfit/cli/app.py`
- Test: `tests/cli/test_doctor.py`

- [ ] **Step 1: Write failing tests**

```python
def test_doctor_reports_python_paths_and_runtime_status(monkeypatch, tmp_path) -> None:
    ...

def test_help_shows_core_commands() -> None:
    ...
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m pytest tests/cli/test_doctor.py tests/cli/test_app.py -q`

- [ ] **Step 3: Implement minimal command**

Add `doctor_command()` with hardware summary, app paths, runtime status, and next command guidance. Register it as `llmfit doctor`.

- [ ] **Step 4: Run targeted tests**

Run: `python -m pytest tests/cli/test_doctor.py tests/cli/test_app.py -q`

### Task 2: Runtime Guidance

**Files:**
- Create: `src/llmfit/cli/runtime_guidance.py`
- Modify: `src/llmfit/cli/commands/run.py`
- Modify: `src/llmfit/cli/commands/benchmark.py`
- Test: `tests/cli/test_run.py`
- Test: `tests/cli/test_benchmark.py`

- [ ] **Step 1: Write failing tests**

```python
def test_run_command_shows_runtime_setup_guidance_when_llama_cpp_is_missing(...) -> None:
    ...

def test_benchmark_command_shows_runtime_setup_guidance_when_llama_cpp_is_missing(...) -> None:
    ...
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m pytest tests/cli/test_run.py tests/cli/test_benchmark.py -q`

- [ ] **Step 3: Implement reusable guidance helper**

Add functions that print the Ollama-first easy path and the advanced `LLMFIT_LLAMA_CPP` path.

- [ ] **Step 4: Run targeted tests**

Run: `python -m pytest tests/cli/test_run.py tests/cli/test_benchmark.py -q`

### Task 3: Docs and Bootstrap Scripts

**Files:**
- Modify: `README.md`
- Modify: `docs/commands.md`
- Add: `scripts/dev.ps1`
- Add: `scripts/dev.sh`
- Test: documentation link/path scan

- [ ] **Step 1: Update install and runtime docs**

Promote `pipx install llmfit`, `llmfit doctor`, `llmfit start`, and OS-specific Ollama installation snippets.

- [ ] **Step 2: Add contributor bootstrap scripts**

Add scripts that install the local package in editable dev mode and print the next command.

- [ ] **Step 3: Verify referenced files exist**

Run a Markdown path scan and confirm `scripts/dev.ps1`, `scripts/dev.sh`, and linked docs exist.

### Task 4: Full Verification

**Files:**
- All changed files.

- [ ] **Step 1: Run project checks**

Run:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

- [ ] **Step 2: Fix failures and rerun**

Repeat the failing command after each fix.
