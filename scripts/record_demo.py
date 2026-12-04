"""Record a real LLMFit run and render it to docs/demo.svg.

Runs each command below on this machine (``llmfit find`` needs network access
to Hugging Face), captures its coloured terminal output, and renders it with
Rich's SVG export. Nothing is edited by hand, so re-running this script on
another PC produces that PC's real results.

    python scripts/record_demo.py
"""

from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.text import Text

COMMANDS = ["llmfit check", "llmfit find"]
WIDTH = 104
OUTPUT = Path(__file__).resolve().parent.parent / "docs" / "demo.svg"


def run(command: str) -> str:
    env = {**os.environ, "FORCE_COLOR": "1", "COLUMNS": str(WIDTH), "PYTHONIOENCODING": "utf-8"}
    args = [sys.executable, "-m", "llmfit", *shlex.split(command)[1:]]
    result = subprocess.run(
        args, capture_output=True, text=True, encoding="utf-8", env=env, check=True
    )
    return result.stdout + result.stderr


def main() -> None:
    console = Console(
        file=io.StringIO(), record=True, width=WIDTH, force_terminal=True, color_system="truecolor"
    )
    for command in COMMANDS:
        console.print(Text("$ ", style="bold green") + Text(command, style="bold"))
        console.print(Text.from_ansi(run(command).rstrip()))
        console.print()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    console.save_svg(str(OUTPUT), title="llmfit")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
