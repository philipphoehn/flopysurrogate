"""Architecture registry for named surrogate models."""

from __future__ import annotations

from collections.abc import Callable

_ARCH_REGISTRY: dict[str, type] = {}


def register_arch(name: str) -> Callable[[type], type]:
    """Register a surrogate architecture by name.

    Raises
    ------
    ValueError
        If *name* is already registered.
    """
    if name in _ARCH_REGISTRY:
        raise ValueError(f"Architecture '{name}' is already registered.")

    def decorator(cls: type) -> type:
        _ARCH_REGISTRY[name] = cls
        return cls

    return decorator


def get_arch(name: str) -> type:
    """Look up a registered architecture by name."""
    if name not in _ARCH_REGISTRY:
        available = ", ".join(sorted(_ARCH_REGISTRY))
        raise KeyError(
            f"Unknown architecture '{name}'. Available: {available}"
        )
    return _ARCH_REGISTRY[name]


def list_archs() -> list[str]:
    """Return sorted list of all registered architecture names."""
    return sorted(_ARCH_REGISTRY)


# ------------------------------------------------------------------ #
# register all built-in architectures
# ------------------------------------------------------------------ #
from flopy_surrogate.models.fno import FNOHeadPredictor  # noqa: E402
from flopy_surrogate.models.fno3d import FNO3DHeadPredictor  # noqa: E402
from flopy_surrogate.models.lstm import LSTMSurrogate  # noqa: E402
from flopy_surrogate.models.mlp import MLPHeadPredictor  # noqa: E402
from flopy_surrogate.models.spatial import (  # noqa: E402
    CNNHeadPredictor,
    ResidualMLP,
    UNetHeadPredictor,
)

register_arch("mlp")(MLPHeadPredictor)
register_arch("residual_mlp")(ResidualMLP)
register_arch("cnn")(CNNHeadPredictor)
register_arch("unet")(UNetHeadPredictor)
register_arch("fno")(FNOHeadPredictor)
register_arch("fno3d")(FNO3DHeadPredictor)
register_arch("lstm")(LSTMSurrogate)
