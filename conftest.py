"""Root pytest configuration.

Ensures the test suite always imports the package from the working tree
(``src/``) instead of a previously installed distribution, so that tests
actually exercise the code under development.

Also defines pytest markers for optional external dependencies (MODFLOW
binaries) so that integration tests can be cleanly skipped when the binary
is not available.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# ---------------------------------------------------------------------------
# pytest markers (registered to avoid PytestUnknownMarkWarning)
# ---------------------------------------------------------------------------

def pytest_configure(config: "object") -> None:
    """Register project-specific markers."""
    config.addinivalue_line(
        "markers",
        "requires_mf2005: skip if the MODFLOW 2005 (mf2005) binary is not available",
    )
    config.addinivalue_line(
        "markers",
        "requires_mf6: skip if the MODFLOW 6 (mf6) binary is not available",
    )
    config.addinivalue_line(
        "markers",
        "requires_gpu: skip if CUDA is not available",
    )


# ---------------------------------------------------------------------------
# skip fixtures / helpers
# ---------------------------------------------------------------------------

import pytest  # noqa: E402


@pytest.fixture(autouse=False)
def skip_no_mf2005():
    """Skip test if ``mf2005`` executable is not on PATH."""
    if shutil.which("mf2005") is None:
        pytest.skip("mf2005 binary not found on PATH")


@pytest.fixture(autouse=False)
def skip_no_mf6():
    """Skip test if ``mf6`` executable is not on PATH."""
    if shutil.which("mf6") is None:
        pytest.skip("mf6 binary not found on PATH")


@pytest.fixture(autouse=False)
def skip_no_gpu():
    """Skip test if CUDA is not available."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
