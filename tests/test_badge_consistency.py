"""Consistency guards for repository badges and project links.

Three defect classes from this repository's history are guarded here so they
cannot be reintroduced instance by instance:

1. **Hardcoded metric badges.** ``tests-<N> passed`` and ``coverage-<N>%``
   badges were hand-typed strings. CI uploads coverage only as a GitHub
   Actions artifact, so no service could ever update them and they drifted
   repeatedly (152 -> 392 -> 1127 for the same metric).
2. **Malformed static badge URLs.** The shields.io static format is exactly
   ``label-message-color`` - three segments, with a literal ``-`` escaped as
   ``--``. ``badge/pypi-flopy_surrogate-0.3.0-blue.svg`` has four segments;
   shields answers it with HTTP 200 whose visible text is ``404 badge not
   found``, which is why the typo survived unnoticed.
3. **Dead project links.** ``pyproject.toml`` declared a Read the Docs project
   that has never been created, so every reader got a 404.

The rules are structural, so a newly added badge cannot reintroduce any of them.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

SCAN_SUFFIXES = {".md", ".ipynb"}
SKIP_DIRS = {
    ".a0proj",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "site",
    "venv",
}

STATIC_BADGE_RE = re.compile(r"img\.shields\.io/badge/([^)\s\"']+)")
CI_WORKFLOW_RE = re.compile(r"actions/workflows/ci\.yml")

# Labels whose badge reports a measured metric rather than a static fact.
METRIC_LABELS = frozenset(
    {
        "codecov",
        "coverage",
        "test",
        "test status",
        "tests",
        "tests status",
    }
)

# Links that no publishing service in this repository backs.
UNPUBLISHED_LINKS = ("codecov.io/gh/", "flopy-surrogate.readthedocs.io")


def _scan_files() -> list[Path]:
    """Return every markdown file and notebook in the repository tree."""
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        if SKIP_DIRS & set(path.parts):
            continue
        if any(part.endswith(".egg-info") for part in path.parts):
            continue
        files.append(path)
    return files


def _segments(badge_name: str) -> list[str]:
    """Split a static badge name into its three shields.io segments.

    A literal ``-`` inside a segment is escaped by shields.io as ``--``, so it
    is substituted with a placeholder before splitting; otherwise a valid badge
    such as ``license-GPL--3.0--or--later-blue`` would be miscounted.
    """
    name = badge_name[:-4] if badge_name.endswith(".svg") else badge_name
    return name.replace("--", "\x00").split("-")


@pytest.fixture(scope="module")
def static_badges() -> list[tuple[Path, str]]:
    """Return ``(path, badge_name)`` for every static shields.io badge."""
    found: list[tuple[Path, str]] = []
    for path in _scan_files():
        for match in STATIC_BADGE_RE.finditer(path.read_text(errors="ignore")):
            found.append((path, match.group(1)))
    return found


def test_scan_covers_the_repository(static_badges: list[tuple[Path, str]]) -> None:
    """Fail if the guards could pass by scanning nothing."""
    files = _scan_files()
    assert len(files) >= 20, f"only {len(files)} markdown/notebook files scanned"
    with_badges = {path for path, _ in static_badges}
    assert len(with_badges) >= 2, "expected badges in both README.md and a notebook"


def test_static_badge_urls_have_three_segments(
    static_badges: list[tuple[Path, str]],
) -> None:
    """Every static badge must be exactly ``label-message-color``.

    Extra segments do not produce an HTTP error: shields.io renders the literal
    text ``404 badge not found``, which is how the PyPI badge typo survived.
    """
    bad = [
        f"{path.relative_to(REPO_ROOT)}: {name} ({len(_segments(name))} segments)"
        for path, name in static_badges
        if len(_segments(name)) != 3
    ]
    assert not bad, "malformed static badge URL(s) render '404 badge not found': " + "; ".join(bad)


def test_no_hardcoded_metric_badges(static_badges: list[tuple[Path, str]]) -> None:
    """Measured counts belong to CI, never to a hand-typed badge string.

    Nothing in this repository publishes coverage or test counts to a badge
    service, so such a badge can only ever hold a stale number.
    """
    bad = []
    for path, name in static_badges:
        segments = _segments(name)
        if len(segments) != 3:
            continue
        label = unquote(segments[0]).strip().lower()
        message = unquote(segments[1])
        if label in METRIC_LABELS and any(char.isdigit() for char in message):
            bad.append(f"{path.relative_to(REPO_ROOT)}: {label} '{message}'")
    assert not bad, (
        "hardcoded metric badges go stale; link the CI badge instead: " + "; ".join(bad)
    )


def test_no_unpublished_service_links() -> None:
    """Reject links to services this repository does not publish to."""
    files = _scan_files()
    targets: list[tuple[Path, str]] = [(p, p.read_text(errors="ignore")) for p in files]
    targets.append((REPO_ROOT / "pyproject.toml", (REPO_ROOT / "pyproject.toml").read_text()))
    bad = [
        f"{path.relative_to(REPO_ROOT)}: {needle}"
        for path, text in targets
        for needle in UNPUBLISHED_LINKS
        if needle in text
    ]
    msg = "link(s) with no publishing service behind them 404 for readers"
    assert not bad, msg + ": " + "; ".join(bad)


def test_readme_links_live_ci_badge() -> None:
    """The live badge that replaced the hardcoded counts must not vanish."""
    readme = (REPO_ROOT / "README.md").read_text()
    assert CI_WORKFLOW_RE.search(readme), "README.md lost the live CI badge"
