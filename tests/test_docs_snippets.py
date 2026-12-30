"""Documentation drift checks for fenced Python snippets in ``docs/``.

The tutorials are hand-written, so the fastest way for them to rot is a
constructor keyword that no longer exists. This module parses every
``python`` fence in the published docs and verifies, without executing the
snippets:

* the code is syntactically valid,
* every ``from flopy_surrogate... import name`` target really exists,
* every keyword argument passed to a known FloPySurrogate callable is a real
  parameter of its signature.

Only callables whose ``__module__`` starts with ``flopy_surrogate`` are
checked, and signatures that accept ``**kwargs`` are skipped, so third-party
and intentionally extensible calls are never flagged.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
DOCS_DIR = REPO_ROOT / "docs"

FENCE_RE = re.compile(r"```(?:python|py)\n(.*?)```", re.DOTALL)

# Modules that define or re-export the public surface used in the docs.
DOC_MODULES = [
    "flopy_surrogate",
    "flopy_surrogate.core.ensemble",
    "flopy_surrogate.core.select",
    "flopy_surrogate.core.timeseries",
    "flopy_surrogate.models.registry",
    "flopy_surrogate.models.base",
    "flopy_surrogate.env.flopy_env",
    "flopy_surrogate.env.mf6_env",
    "flopy_surrogate.utils",
    "flopy_surrogate.cli",
]


def _ensure_src_on_path() -> None:
    """Make ``src/`` importable when the package is not installed."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


@pytest.fixture(scope="module")
def doc_fences() -> list[tuple[Path, str]]:
    """Return ``(path, code)`` for every Python fence in the docs tree."""
    _ensure_src_on_path()
    fences: list[tuple[Path, str]] = []
    for path in sorted(DOCS_DIR.rglob("*.md")):
        for code in FENCE_RE.findall(path.read_text(encoding="utf-8")):
            fences.append((path, code))
    return fences


@pytest.fixture(scope="module")
def known_symbols() -> dict[str, object]:
    """Return FloPySurrogate callables reachable through the documented modules."""
    _ensure_src_on_path()
    known: dict[str, object] = {}
    for mod_name in DOC_MODULES:
        module = importlib.import_module(mod_name)
        for name, obj in vars(module).items():
            if name.startswith("_"):
                continue
            if not (inspect.isclass(obj) or inspect.isfunction(obj)):
                continue
            if getattr(obj, "__module__", "").startswith("flopy_surrogate"):
                known.setdefault(name, obj)
    return known


def test_docs_directory_exists() -> None:
    """The published documentation tree must be present."""
    assert DOCS_DIR.is_dir(), f"documentation directory missing: {DOCS_DIR}"


def test_docs_contain_snippets(doc_fences: list[tuple[Path, str]]) -> None:
    """Guard against a silently disabled check (docs moved or fences renamed)."""
    assert doc_fences, f"no python snippets found under {DOCS_DIR}"


def test_docs_python_fences_parse(doc_fences: list[tuple[Path, str]]) -> None:
    """Every Python fence must be syntactically valid Python."""
    broken = []
    for path, code in doc_fences:
        try:
            ast.parse(code)
        except SyntaxError as exc:
            broken.append(f"{path.name}: {exc.msg}")
    assert not broken, "unparseable documentation snippet(s): " + "; ".join(broken)


def test_docs_imports_exist(doc_fences: list[tuple[Path, str]]) -> None:
    """``from flopy_surrogate... import X`` must resolve for every real module."""
    missing = []
    for path, code in doc_fences:
        for node in ast.walk(ast.parse(code)):
            if not isinstance(node, ast.ImportFrom):
                continue
            if not node.module or not node.module.startswith("flopy_surrogate"):
                continue
            module = importlib.import_module(node.module)
            for alias in node.names:
                if not hasattr(module, alias.name):
                    missing.append(f"{path.name}: {node.module}.{alias.name}")
    assert not missing, "documentation imports a missing symbol: " + "; ".join(missing)


def test_docs_keyword_arguments_are_real(
    doc_fences: list[tuple[Path, str]],
    known_symbols: dict[str, object],
) -> None:
    """Snippet keyword arguments must match the real signatures."""
    unknown = []
    for path, code in doc_fences:
        for node in ast.walk(ast.parse(code)):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            target = known_symbols.get(node.func.id)
            if target is None:
                continue
            try:
                signature = inspect.signature(target)
            except (TypeError, ValueError):
                continue
            parameters = signature.parameters
            var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in parameters.values()
            )
            if var_kw:
                continue
            for keyword in node.keywords:
                if keyword.arg is not None and keyword.arg not in parameters:
                    unknown.append(
                        f"{path.name}: {node.func.id}({keyword.arg}=...) "
                        f"not in {signature}"
                    )
    assert not unknown, (
        "documentation uses unknown keyword arguments: " + "; ".join(unknown)
    )
