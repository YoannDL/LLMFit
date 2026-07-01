from __future__ import annotations

from typing import Annotated

import typer
from rich.console import Console

from llmfit.cli.commands.search import _default_query_for_use_case, _run_search


def start_command(
    use_case: Annotated[
        str,
        typer.Option("--use", help="Recommendation category: chat, coding, fast, or low-ram."),
    ] = "chat",
    max_results: Annotated[int, typer.Option("--max-results", min=1, max=20)] = 5,
    context: Annotated[int, typer.Option("--context", min=512)] = 4096,
) -> None:
    console = Console(width=160)
    console.print("[bold]Step 1[/bold] Check this PC and choose a recommendation target")
    console.print(f"Use: {use_case}")
    console.print()
    console.print("[bold]Step 2[/bold] Recommend models that should run locally")
    _run_search(
        query=_default_query_for_use_case(use_case),
        fits_my_pc=True,
        max_results=max_results,
        context=context,
        variants=False,
        recommendation_mode=True,
        use_case=use_case,
        include_all=False,
    )
