from __future__ import annotations

from rich.console import Console


def print_runtime_setup_guidance(console: Console) -> None:
    console.print()
    console.print("[bold]Runtime setup[/bold]")
    console.print("Easiest option:")
    console.print("  Install Ollama: https://ollama.com/download")
    console.print("  Then run: llmfit get 1")
    console.print("Advanced option:")
    console.print("  Install llama.cpp and set LLMFIT_LLAMA_CPP to your llama-cli path.")
