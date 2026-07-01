from __future__ import annotations

import platform
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen

from rich.console import Console

from llmfit.backends.base import BackendMissingError
from llmfit.backends.llama_cpp import LlamaCppBackend
from llmfit.backends.ollama import OllamaBackend
from llmfit.config.paths import get_app_paths
from llmfit.hardware.detect import detect_hardware
from llmfit.hardware.models import format_bytes


def doctor_command() -> None:
    paths = get_app_paths()
    paths.ensure_directories()
    hardware = detect_hardware()
    huggingface_ok, huggingface_message = check_huggingface_access()

    console = Console(width=160)
    console.print("[bold]LLMFit Doctor[/bold]")
    console.print(f"Python: {platform.python_version()} ({sys.executable})")
    console.print(f"Hardware: {format_bytes(hardware.total_ram_bytes)} RAM, {hardware.accelerator}")
    console.print(f"Data directory: {paths.data_dir}")
    console.print(f"Models directory: {paths.models_dir}")
    console.print(f"Hugging Face: {huggingface_message}")
    console.print(f"Ollama: {_ollama_status()}")
    console.print(f"llama.cpp: {_llama_cpp_status()}")
    if not huggingface_ok:
        console.print("[yellow]Model search and downloads need Hugging Face access.[/yellow]")
    console.print()
    console.print("[bold]Next:[/bold]")
    console.print("  llmfit start    scan this PC and recommend models")


def check_huggingface_access(timeout: int = 5) -> tuple[bool, str]:
    request = Request("https://huggingface.co", method="HEAD")
    try:
        with urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
    except URLError as exc:
        reason = getattr(exc, "reason", exc)
        return False, f"not reachable ({reason})"
    except OSError as exc:
        return False, f"not reachable ({exc})"
    if status >= 400:
        return False, f"not reachable (HTTP {status})"
    return True, "reachable"


def _ollama_status() -> str:
    backend = OllamaBackend()
    if not backend.is_available():
        return "not found"
    return f"ready ({backend.resolve_executable()})"


def _llama_cpp_status() -> str:
    try:
        executable = LlamaCppBackend().resolve_executable()
    except (BackendMissingError, RuntimeError):
        return "not found"
    return f"ready ({executable})"
