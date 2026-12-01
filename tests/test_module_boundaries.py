"""The package root owns the public API and leaves engine imports to callers."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import speechflow

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src/speechflow"


@pytest.mark.req("SP-SF-093")
def test_public_api_is_available_without_a_public_implementation_package() -> None:
    """Consumers obtain every exported name from the root; the former implementation package is absent."""
    for name in speechflow.__all__:
        assert getattr(speechflow, name) is not None, name
    with pytest.raises(ModuleNotFoundError) as caught:
        importlib.import_module(f"{speechflow.__name__}.core")
    assert caught.value.name == f"{speechflow.__name__}.core"


@pytest.mark.req("SP-SF-093")
def test_implementation_modules_and_packages_have_private_names() -> None:
    """Only the package root exposes a public module name; implementation modules and packages are private."""
    public_modules = [
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in SOURCE_ROOT.rglob("*")
        if (path.suffix == ".py" or (path / "__init__.py").is_file()) and not path.stem.startswith("_")
    ]
    assert public_modules == []


@pytest.mark.req("SP-SF-094")
def test_unknown_attributes_fail_without_engine_lookup() -> None:
    """Unknown package attributes raise AttributeError without an engine registry or attribute import hook."""
    attribute = "unknown_module"
    with pytest.raises(AttributeError):
        getattr(speechflow, attribute)
    assert "__getattr__" not in vars(speechflow)
    assert "_MODULE_DISTRIBUTIONS" not in vars(speechflow)


@pytest.mark.req("SP-SF-094")
def test_package_source_does_not_import_dynamic_import_utilities() -> None:
    """The core does not load engine modules through dynamic import utilities."""
    imports = []
    for path in SOURCE_ROOT.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name.split(".")[0] == "importlib" for name in names):
                imports.append((path.relative_to(SOURCE_ROOT).as_posix(), node.lineno))
    assert imports == []
