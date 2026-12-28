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
The surrogate maps a state vector to the next state vector, so ``in_dim`` and
``out_dim`` describe the same grid (here ``100 = 10 x 10``).  ``env`` is
optional: without it the rollout is purely surrogate-driven, and with it every
``rebase_every``-th step is corrected against the real MODFLOW model.

>>> import numpy as np
>>> from flopy_surrogate import SurrogateSimulator, MLPHeadPredictor
>>> sim = SurrogateSimulator(
...     model=MLPHeadPredictor(in_dim=100, out_dim=100, hidden_dims=(32,)),
...     rebase_every=10,
... )
>>> X = np.random.rand(16, 100).astype("float32")
>>> Y = np.random.rand(16, 100).astype("float32")
>>> history = sim.train(X, Y, epochs=1, batch_size=8)
>>> "train_loss" in history
True
>>> heads = sim.run(X[0], total_steps=2)
>>> len(heads)
3
"""

from flopy_surrogate.core.adaptive_rebase import AdaptiveRebaseSimulator
from flopy_surrogate.core.consistency import (
    CHECK_FAILED,
    CHECK_PASSED,
    CHECK_UNASSESSED,
    VERDICTS,
    AccuracyReport,
    BudgetReport,
    ConsistencyReport,
    SpreadConsistency,
    check_accuracy,
    check_budget_closure,
    check_error_vs_spread,
)
from flopy_surrogate.core.dataset import SurrogateDataset
from flopy_surrogate.core.ensemble import EnsembleSurrogate
from flopy_surrogate.core.inverse import (
    CalibrationResult,
    CalibrationSpace,
    Calibrator,
    FreeParameter,
    Observation,
    ObservationSet,
    PredictionUncertainty,
    calibrate,
)
from flopy_surrogate.core.multiobjective import (
    CoupledUncertainty,
    MultiObjectiveCalibrator,
    MultiObjectiveProblem,
    MultiObjectiveSweep,
    Objective,
    ParetoPoint,
    non_dominated,
    predict_per_variable,
    propagate_coupled,
    scan_pareto,
)
from flopy_surrogate.core.multivariate import (
    MultiVariableDataset,
    MultiVariablePredictor,
    head_state_space,
    per_variable_metrics,
)
from flopy_surrogate.core.scenario import (
    REGIME_EXTRAPOLATION,
    REGIME_INTERPOLATION,
    REGIME_MIXED,
    REGIMES,
    ForcingSchedule,
    ScenarioResult,
    TrainingEnvelope,
    classify_regime,
    rollout,
)
from flopy_surrogate.core.scenario_fit import (
    ScenarioCalibrationResult,
    ScenarioCalibrator,
    calibrate_scenario,
)
from flopy_surrogate.core.select import select_surrogate
from flopy_surrogate.core.sensitivity import (
    GlobalSensitivityAnalyzer,
    GlobalSensitivityResult,
    sensitivity_morris,
)
from flopy_surrogate.core.state import (
    MultiVariableState,
    StateSpace,
    VariableSpec,
)
from flopy_surrogate.core.surrogate import SurrogateSimulator
from flopy_surrogate.core.timeseries import TimeSeriesDataset, TimeSeriesSimulator
from flopy_surrogate.core.transfer import (
    grid_capability,
    predict_on_grid,
    resample_state,
)
from flopy_surrogate.core.transient import TransientObservationSet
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

__version__ = "0.5.1"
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
    # roadmap R8.1 -- generalised multi-variable state
    "StateSpace",
    "VariableSpec",
    "MultiVariableState",
    "MultiVariableDataset",
    "MultiVariablePredictor",
    "head_state_space",
    "per_variable_metrics",
    # roadmap R8.2 -- cross-discretisation transfer
    "resample_state",
    "grid_capability",
    "predict_on_grid",
    # roadmap R8.3 -- scenario-based transient simulation
    "ForcingSchedule",
    "TrainingEnvelope",
    "ScenarioResult",
    "classify_regime",
    "rollout",
    "REGIMES",
    "REGIME_INTERPOLATION",
    "REGIME_EXTRAPOLATION",
    "REGIME_MIXED",
    # roadmap R8.4 -- inverse modelling, optimisation and uncertainty quantification
    "Observation",
    "ObservationSet",
    "TransientObservationSet",
    "FreeParameter",
    "CalibrationSpace",
    "CalibrationResult",
    "Calibrator",
    "PredictionUncertainty",
    "calibrate",
    # roadmap R8.4 (scenario tier) -- calibrate forcing through a rollout
    "ScenarioCalibrator",
    "ScenarioCalibrationResult",
    "calibrate_scenario",
    # roadmap R8.4 -- multi-objective optimisation and coupled uncertainty
    "Objective",
    "MultiObjectiveProblem",
    "MultiObjectiveSweep",
    "MultiObjectiveCalibrator",
    "ParetoPoint",
    "CoupledUncertainty",
    "non_dominated",
    "predict_per_variable",
    "propagate_coupled",
    "scan_pareto",
    # roadmap R8.4 (long-term tier) -- global sensitivity screening
    "GlobalSensitivityAnalyzer",
    "GlobalSensitivityResult",
    "sensitivity_morris",
    # roadmap R8.5 -- physical consistency and scientific validation
    "CHECK_PASSED",
    "CHECK_FAILED",
    "CHECK_UNASSESSED",
    "VERDICTS",
    "AccuracyReport",
    "BudgetReport",
    "ConsistencyReport",
    "SpreadConsistency",
    "check_accuracy",
    "check_budget_closure",
    "check_error_vs_spread",
]
