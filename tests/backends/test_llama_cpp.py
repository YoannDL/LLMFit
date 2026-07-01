from pathlib import Path

import pytest

from llmfit.backends.base import BackendMissingError
from llmfit.backends.llama_cpp import LlamaCppBackend, _find_llama_cpp_executable
from llmfit.estimator.fit import LlamaCppSettings


def test_build_command_includes_prompt_and_recommended_settings() -> None:
    backend = LlamaCppBackend(executable=Path("llama-cli"))
    settings = LlamaCppSettings(context_size=4096, threads=8, batch_size=512, gpu_layers=20)

    command = backend.build_command(
        model_path=Path("model.gguf"),
        settings=settings,
        prompt="Hello",
        n_predict=64,
    )

    assert command == [
        "llama-cli",
        "-m",
        "model.gguf",
        "-c",
        "4096",
        "-t",
        "8",
        "-b",
        "512",
        "-ngl",
        "20",
        "-n",
        "64",
        "-p",
        "Hello",
    ]


def test_missing_executable_raises_actionable_error() -> None:
    backend = LlamaCppBackend(executable=None, executable_resolver=lambda: None)

    with pytest.raises(BackendMissingError, match="llama.cpp executable was not found"):
        backend.resolve_executable()


def test_executable_discovery_ignores_generic_main_binaries(monkeypatch) -> None:
    monkeypatch.delenv("LLMFIT_LLAMA_CPP", raising=False)

    def fake_which(candidate: str) -> str | None:
        if candidate in {"main", "main.exe"}:
            return f"C:/unrelated/{candidate}"
        return None

    monkeypatch.setattr("llmfit.backends.llama_cpp.shutil.which", fake_which)

    assert _find_llama_cpp_executable() is None


def test_backend_wraps_startup_os_errors() -> None:
    def bad_runner(*args, **kwargs):
        raise OSError("not a valid executable")

    backend = LlamaCppBackend(executable="llama-cli", runner=bad_runner)
    settings = LlamaCppSettings(context_size=4096, threads=8, batch_size=512, gpu_layers=0)

    with pytest.raises(BackendMissingError, match="could not be started"):
        backend.run_model(
            model_path=Path("model.gguf"),
            settings=settings,
            prompt="Hello",
            n_predict=1,
            interactive=False,
        )
