from typer.testing import CliRunner

from llmfit.cli.app import app


def test_help_shows_core_commands() -> None:
    runner = CliRunner()

    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "check" in result.stdout
    assert "find" in result.stdout
    assert "show" in result.stdout
    assert "get" in result.stdout
    assert "run" in result.stdout
    assert "bench" in result.stdout
    assert "start" in result.stdout
    assert "status" in result.stdout
    assert "doctor" in result.stdout
    assert "search" not in result.stdout
    assert "files" not in result.stdout
