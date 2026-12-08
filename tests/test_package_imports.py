"""Import every module in the package so a missing or untracked module fails fast."""

import importlib
import pkgutil

import pytest

import llmfit

MODULES = sorted(
    name for _, name, _ in pkgutil.walk_packages(llmfit.__path__, prefix=f"{llmfit.__name__}.")
)


def test_package_has_expected_subpackages() -> None:
    for name in ("backends", "benchmark", "cli", "config", "estimator", "hardware", "models"):
        assert f"llmfit.{name}" in MODULES


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name: str) -> None:
    importlib.import_module(module_name)
