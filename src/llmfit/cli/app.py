from typing import Annotated

import typer

from llmfit import __version__
from llmfit.cli.commands.benchmark import benchmark_command
from llmfit.cli.commands.doctor import doctor_command
from llmfit.cli.commands.download import download_command
from llmfit.cli.commands.files import files_command
from llmfit.cli.commands.run import run_command
from llmfit.cli.commands.scan import scan_command
from llmfit.cli.commands.search import find_command, search_command
from llmfit.cli.commands.start import start_command
from llmfit.cli.commands.status import status_command

app = typer.Typer(
    name="llmfit",
    help="Find, download, run, and benchmark local GGUF LLMs on ordinary PCs.",
    no_args_is_help=True,
)


def version_callback(value: bool) -> None:
    if value:
        typer.echo(f"llmfit {__version__}")
        raise typer.Exit


@app.callback()
def root(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the installed LLMFit version.",
            callback=version_callback,
        ),
    ] = False,
) -> None:
    """LLMFit command-line interface."""


app.command(name="check")(scan_command)
app.command(name="find")(find_command)
app.command(name="show")(files_command)
app.command(name="get")(download_command)
app.command(name="run")(run_command)
app.command(name="bench")(benchmark_command)
app.command(name="start")(start_command)
app.command(name="status")(status_command)
app.command(name="doctor")(doctor_command)
app.command(name="scan", hidden=True)(scan_command)
app.command(name="search", hidden=True)(search_command)
app.command(name="files", hidden=True)(files_command)
app.command(name="download", hidden=True)(download_command)
app.command(name="benchmark", hidden=True)(benchmark_command)


def main() -> None:
    app()
