"""
FloPySurrogate
==============

Surrogate simulators for MODFLOW-based groundwater models.

Core concept: train a fast neural-network surrogate to predict head-field
evolution over *N* time steps, then **rebase** against the real MODFLOW
solution to limit error accumulation.  The user defines the surrogate
architecture, the rebase interval, and the data pipeline – all in a few
lines.

Quick start
-----------
>>> from flopy_surrogate import SurrogateSimulator, MLPHeadPredictor
>>> sim = SurrogateSimulator(
...     model=MLPHeadPredictor(in_dim=5, out_dim=100*100),
...     rebase_every=10,
... )
>>> sim.train(X_train, Y_train, epochs=50)
>>> heads = sim.run(X_init, total_steps=200)
"""

from flopy_surrogate.core.adaptive_rebase import AdaptiveRebaseSimulator
from flopy_surrogate.core.dataset import SurrogateDataset
from flopy_surrogate.core.ensemble import EnsembleSurrogate
from flopy_surrogate.core.select import select_surrogate
from flopy_surrogate.core.surrogate import SurrogateSimulator
from flopy_surrogate.core.timeseries import TimeSeriesDataset, TimeSeriesSimulator
from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.fno import FNOHeadPredictor, SpectralConv2d
from flopy_surrogate.models.fno3d import FNO3DHeadPredictor, SpectralConv3d
from flopy_surrogate.models.lstm import LSTMSurrogate
from flopy_surrogate.models.mlp import MLPHeadPredictor
from flopy_surrogate.models.spatial import (
    CNNHeadPredictor,
    ResidualMLP,
    UNetHeadPredictor,
)

__version__ = "0.4.1"
__all__ = [
    "EnsembleSurrogate",
    "AdaptiveRebaseSimulator",
    "SurrogateSimulator",
    "SurrogateDataset",
    "select_surrogate",
    "MLPHeadPredictor",
    "BaseSurrogateModel",
    "ResidualMLP",
    "CNNHeadPredictor",
    "UNetHeadPredictor",
    "FNOHeadPredictor",
    "SpectralConv2d",
    "FNO3DHeadPredictor",
    "SpectralConv3d",
    "LSTMSurrogate",
    "TimeSeriesDataset",
    "TimeSeriesSimulator",
]
