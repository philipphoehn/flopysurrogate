"""Doctest collection for the FloPySurrogate source tree.

Modules are discovered dynamically from ``src/`` so that a new docstring
example is picked up automatically. A hardcoded module list silently skips
everything it does not name, which is how broken examples used to hide.
"""

from __future__ import annotations

import doctest
import importlib
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
PKG = SRC / "flopy_surrogate"


def _doctest_modules() -> list[str]:
    """Return every module under ``src/`` that contains doctest examples."""
    names: list[str] = []
    for path in sorted(PKG.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        if ">>>" not in path.read_text(encoding="utf-8"):
            continue
        rel = path.relative_to(SRC).with_suffix("")
        name = str(rel).replace("/", ".")
        if name.endswith(".__init__"):
            name = name[: -len(".__init__")] or "flopy_surrogate"
        names.append(name)
    return names


MODULES = _doctest_modules()


def test_doctest_modules_discovered() -> None:
    """Discovery must find examples; an empty list means the check is dead."""
    assert MODULES, f"no doctest examples found under {PKG}"


@pytest.mark.parametrize("mod_name", MODULES)
def test_module_doctests_pass(mod_name: str) -> None:
    """Every doctest example in the source tree must pass."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    module = importlib.import_module(mod_name)
    results = doctest.testmod(module, verbose=False)
    assert results.failed == 0, f"{results.failed} doctest failure(s) in {mod_name}"
