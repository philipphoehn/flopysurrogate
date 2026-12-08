from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.fno import FNOHeadPredictor, SpectralConv2d
from flopy_surrogate.models.fno3d import FNO3DHeadPredictor, SpectralConv3d
from flopy_surrogate.models.lstm import LSTMSurrogate
from flopy_surrogate.models.mlp import MLPHeadPredictor
from flopy_surrogate.models.registry import get_arch, list_archs, register_arch
from flopy_surrogate.models.spatial import (
    CNNHeadPredictor,
    ResidualMLP,
    UNetHeadPredictor,
)

__all__ = [
    "BaseSurrogateModel",
    "MLPHeadPredictor",
    "ResidualMLP",
    "CNNHeadPredictor",
    "UNetHeadPredictor",
    "FNOHeadPredictor",
    "SpectralConv2d",
    "FNO3DHeadPredictor",
    "SpectralConv3d",
    "LSTMSurrogate",
    "get_arch",
    "list_archs",
    "register_arch",
]
