"""Root pytest configuration.

Ensures the test suite always imports the package from the working tree
(``src/``) instead of a previously installed distribution, so that tests
actually exercise the code under development.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
