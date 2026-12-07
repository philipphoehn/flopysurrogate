from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.mlp import MLPHeadPredictor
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
]
