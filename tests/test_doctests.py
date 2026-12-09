"""Doctest collection for public API modules."""
from __future__ import annotations

import doctest
import importlib


def test_doctests_pass() -> None:
    """Run doctests on all public API modules and assert zero failures."""
    modules = [
        "flopy_surrogate.models.mlp",
        "flopy_surrogate.models.fno",
        "flopy_surrogate.core.select",
        "flopy_surrogate.core.surrogate",
        "flopy_surrogate.core.adaptive_rebase",
    ]
    total_failed = 0
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        results = doctest.testmod(mod, verbose=False)
        if results.failed:
            total_failed += results.failed
    assert total_failed == 0, f"{total_failed} doctest assertion(s) failed"
