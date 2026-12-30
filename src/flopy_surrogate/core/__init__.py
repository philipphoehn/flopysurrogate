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
    MAX_SCAN_POINTS,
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

__all__ = [
    "EnsembleSurrogate",
    "AdaptiveRebaseSimulator",
    "SurrogateSimulator",
    "SurrogateDataset",
    "select_surrogate",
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
    # roadmap R8.4 (long-term tier) -- multi-objective optimisation and
    # coupled-variable uncertainty propagation
    "Objective",
    "MultiObjectiveProblem",
    "ParetoPoint",
    "MultiObjectiveCalibrator",
    "MultiObjectiveSweep",
    "CoupledUncertainty",
    "MAX_SCAN_POINTS",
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
