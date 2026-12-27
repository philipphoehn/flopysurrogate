# API Reference

Complete reference for all public modules in `flopy_surrogate`.

## Top-level exports

::: flopy_surrogate
    options:
      members:
        - SurrogateSimulator
        - AdaptiveRebaseSimulator
        - EnsembleSurrogate
        - select_surrogate
        - SurrogateDataset
        - TimeSeriesDataset
        - TimeSeriesSimulator
        - StateSpace
        - VariableSpec
        - MultiVariableState
        - MultiVariableDataset
        - MultiVariablePredictor
        - head_state_space
        - per_variable_metrics
        - resample_state
        - grid_capability
        - predict_on_grid
        - ForcingSchedule
        - ScenarioResult
        - TrainingEnvelope
        - classify_regime
        - rollout
        - REGIMES
        - REGIME_INTERPOLATION
        - REGIME_EXTRAPOLATION
        - REGIME_MIXED
        - Observation
        - ObservationSet
        - FreeParameter
        - CalibrationSpace
        - CalibrationResult
        - Calibrator
        - PredictionUncertainty
        - calibrate
        - Objective
        - MultiObjectiveProblem
        - MultiObjectiveSweep
        - MultiObjectiveCalibrator
        - ParetoPoint
        - CoupledUncertainty
        - non_dominated
        - scan_pareto
        - propagate_coupled
        - CHECK_PASSED
        - CHECK_FAILED
        - CHECK_UNASSESSED
        - VERDICTS
        - AccuracyReport
        - BudgetReport
        - ConsistencyReport
        - SpreadConsistency
        - check_accuracy
        - check_budget_closure
        - check_error_vs_spread
        - MLPHeadPredictor
        - ResidualMLP
        - CNNHeadPredictor
        - UNetHeadPredictor
        - FNOHeadPredictor
        - SpectralConv2d
        - FNO3DHeadPredictor
        - SpectralConv3d
        - LSTMSurrogate
        - BaseSurrogateModel

## Core

::: flopy_surrogate.core
    options:
      members:
        - SurrogateSimulator
        - AdaptiveRebaseSimulator
        - EnsembleSurrogate
        - select_surrogate
        - SurrogateDataset
        - TimeSeriesDataset
        - TimeSeriesSimulator
        - StateSpace
        - VariableSpec
        - MultiVariableState
        - MultiVariableDataset
        - MultiVariablePredictor
        - head_state_space
        - per_variable_metrics
        - resample_state
        - grid_capability
        - predict_on_grid

### SurrogateSimulator

::: flopy_surrogate.core.surrogate.SurrogateSimulator
    options:
      members:
        - train
        - predict
        - run
        - save
        - load

### AdaptiveRebaseSimulator

::: flopy_surrogate.core.adaptive_rebase.AdaptiveRebaseSimulator
    options:
      members:
        - run
        - total_rebases

### EnsembleSurrogate

::: flopy_surrogate.core.ensemble.EnsembleSurrogate

### select_surrogate

::: flopy_surrogate.core.select.select_surrogate

## Models

::: flopy_surrogate.models
    options:
      members:
        - BaseSurrogateModel
        - MLPHeadPredictor
        - ResidualMLP
        - CNNHeadPredictor
        - UNetHeadPredictor
        - FNOHeadPredictor
        - SpectralConv2d
        - FNO3DHeadPredictor
        - SpectralConv3d
        - LSTMSurrogate

### BaseSurrogateModel

::: flopy_surrogate.models.base.BaseSurrogateModel
    options:
      members:
        - forward
        - state_size
        - architecture_config

### MLPHeadPredictor

::: flopy_surrogate.models.mlp.MLPHeadPredictor

### ResidualMLP

::: flopy_surrogate.models.spatial.ResidualMLP

### CNNHeadPredictor

::: flopy_surrogate.models.spatial.CNNHeadPredictor

### UNetHeadPredictor

::: flopy_surrogate.models.spatial.UNetHeadPredictor

### FNOHeadPredictor

::: flopy_surrogate.models.fno.FNOHeadPredictor

### FNO3DHeadPredictor

::: flopy_surrogate.models.fno3d.FNO3DHeadPredictor

### LSTMSurrogate

::: flopy_surrogate.models.lstm.LSTMSurrogate

## Environment

::: flopy_surrogate.env
    options:
      members:
        - FloPyGroundwaterEnv
        - MF6FileEnv

### FloPyGroundwaterEnv

::: flopy_surrogate.env.flopy_env.FloPyGroundwaterEnv

### MF6FileEnv

::: flopy_surrogate.env.mf6_env.MF6FileEnv

## Multi-variable state (roadmap R8.1)

### StateSpace

::: flopy_surrogate.core.state.StateSpace

### VariableSpec

::: flopy_surrogate.core.state.VariableSpec

### MultiVariableState

::: flopy_surrogate.core.state.MultiVariableState

### MultiVariableDataset

::: flopy_surrogate.core.multivariate.MultiVariableDataset

### MultiVariablePredictor

::: flopy_surrogate.core.multivariate.MultiVariablePredictor

### head_state_space

::: flopy_surrogate.core.multivariate.head_state_space

### per_variable_metrics

::: flopy_surrogate.core.multivariate.per_variable_metrics

## Cross-grid transfer (roadmap R8.2)

### resample_state

::: flopy_surrogate.core.transfer.resample_state

### grid_capability

::: flopy_surrogate.core.transfer.grid_capability

### predict_on_grid

::: flopy_surrogate.core.transfer.predict_on_grid

## Scenario rollouts (roadmap R8.3)

### ForcingSchedule

::: flopy_surrogate.core.scenario.ForcingSchedule

### TrainingEnvelope

::: flopy_surrogate.core.scenario.TrainingEnvelope

### ScenarioResult

::: flopy_surrogate.core.scenario.ScenarioResult

### classify_regime

::: flopy_surrogate.core.scenario.classify_regime

### rollout

::: flopy_surrogate.core.scenario.rollout

## Inverse modelling and uncertainty (roadmap R8.4)

### Observation

::: flopy_surrogate.core.inverse.Observation

### ObservationSet

::: flopy_surrogate.core.inverse.ObservationSet

### FreeParameter

::: flopy_surrogate.core.inverse.FreeParameter

### CalibrationSpace

::: flopy_surrogate.core.inverse.CalibrationSpace

### CalibrationResult

::: flopy_surrogate.core.inverse.CalibrationResult

### Calibrator

::: flopy_surrogate.core.inverse.Calibrator

### PredictionUncertainty

::: flopy_surrogate.core.inverse.PredictionUncertainty

### calibrate

::: flopy_surrogate.core.inverse.calibrate

## Multi-objective optimisation (roadmap R8.4)

Several named objectives share one state space. Scalarisation picks the
compromise; the sweep and the front report what the choice cost, and
`propagate_coupled` keeps the **off-diagonal** parameter covariance instead of
treating correlated unknowns as independent.

### Objective

::: flopy_surrogate.core.multiobjective.Objective

### MultiObjectiveProblem

::: flopy_surrogate.core.multiobjective.MultiObjectiveProblem

### ParetoPoint

::: flopy_surrogate.core.multiobjective.ParetoPoint

### MultiObjectiveSweep

::: flopy_surrogate.core.multiobjective.MultiObjectiveSweep

### MultiObjectiveCalibrator

::: flopy_surrogate.core.multiobjective.MultiObjectiveCalibrator

### CoupledUncertainty

::: flopy_surrogate.core.multiobjective.CoupledUncertainty

### non_dominated

::: flopy_surrogate.core.multiobjective.non_dominated

### scan_pareto

::: flopy_surrogate.core.multiobjective.scan_pareto

### propagate_coupled

::: flopy_surrogate.core.multiobjective.propagate_coupled

## Physical consistency and validation (roadmap R8.5)

The checks below measure a declared physical property and report what they
measured. They never invent a threshold: a tolerance is always supplied by the
caller, and without one the result is `unassessed` rather than a silent pass.

### Verdict vocabulary

Three values describe every result in this module, and they are the whole
reporting contract.

#### CHECK_PASSED

::: flopy_surrogate.core.consistency.CHECK_PASSED

#### CHECK_FAILED

::: flopy_surrogate.core.consistency.CHECK_FAILED

#### CHECK_UNASSESSED

::: flopy_surrogate.core.consistency.CHECK_UNASSESSED

#### VERDICTS

::: flopy_surrogate.core.consistency.VERDICTS

### check_budget_closure

::: flopy_surrogate.core.consistency.check_budget_closure

### BudgetReport

::: flopy_surrogate.core.consistency.BudgetReport

### check_accuracy

::: flopy_surrogate.core.consistency.check_accuracy

### AccuracyReport

::: flopy_surrogate.core.consistency.AccuracyReport

### check_error_vs_spread

::: flopy_surrogate.core.consistency.check_error_vs_spread

### SpreadConsistency

::: flopy_surrogate.core.consistency.SpreadConsistency

### ConsistencyReport

::: flopy_surrogate.core.consistency.ConsistencyReport
