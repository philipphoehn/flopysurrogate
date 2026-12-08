"""Entry point for ``python -m flopy_surrogate``."""

from __future__ import annotations

import sys

from flopy_surrogate.cli import main

if __name__ == "__main__":
    sys.exit(main())
