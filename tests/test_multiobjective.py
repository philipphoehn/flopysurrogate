"""Regression tests for roadmap R8.4's long-term tier.

Covers multi-objective scalarisation on top of the shared
:class:`~flopy_surrogate.core.inverse.ObservationSet`, weighted-sum trade-offs,
Pareto dominance, weight scans, and the coupled-variable uncertainty
propagation that reuses the single-objective
:class:`~flopy_surrogate.core.inverse.Calibrator` rather than reimplementing it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from flopy_surrogate.core.inverse import (
    CalibrationResult,
    CalibrationSpace,
    Calibrator,
    FreeParameter,
    Observation,
    ObservationSet,
    PredictionUncertainty,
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
from flopy_surrogate.core.state import StateSpace, VariableSpec


# --------------------------------------------------------------------------- #
# doubles and builders
# --------------------------------------------------------------------------- #
class HeadModel(torch.nn.Module):
    """Head cell 0 mirrors unknown ``k[0]``; everything else passes through.

    The coupling matters: an identity model leaves the observation Jacobian
    zero for a parameter domain, so every posterior spread would come from the
    ridge floor instead of from the data.
    """

    def forward(self, x):
        out = x.clone()
        out[:, 0] = x[:, 2]
        return out


class Identity(torch.nn.Module):
    """Pass-through model with no parameter sensitivity."""

    def forward(self, x):
        return x


class NotTensor(torch.nn.Module):
    """Model that violates the forward contract."""

    def forward(self, x):
        return 42


def make_space():
    """Two-variable state: a state head field and a parameter field."""
    return StateSpace(
        [
            VariableSpec("head", 2, shape=(2,)),
            VariableSpec("k", 2, shape=(2,), domain="parameter"),
        ]
    )


def make_observation_set(index=0, value=1.0, weight=1.0, space=None):
    """Single-observation set; *space* may be shared between objectives."""
    return ObservationSet(
        space if space is not None else make_space(),
        [Observation("head", [index], [value], weight=weight)],
    )


def make_problem(*, steps_weights=None):
    """Two-objective problem: one observation on each head cell."""
    space = make_space()
    heads = ObservationSet(space, [Observation("head", [0], [1.0])])
    flows = ObservationSet(space, [Observation("head", [1], [2.0])])
    return MultiObjectiveProblem(
        [Objective("heads", heads), Objective("flows", flows)],
        weights=steps_weights,
    )


def make_calibration(space=None):
    return CalibrationSpace(
        space if space is not None else make_space(),
        [FreeParameter("k", -1.0, 1.0)],
    )


def make_runner(model=None, **kwargs):
    """Runner over a two-objective problem and two unknowns."""
    options = {"max_iter": 60}
    options.update(kwargs)
    return MultiObjectiveCalibrator(
        model if model is not None else HeadModel(),
        make_problem(),
        make_calibration(),
        np.zeros(4, dtype="float32"),
        **options,
    )


def make_result(misfits, vector=None, converged=True):
    """Minimal calibration result carrying the given measured misfits."""
    space = make_calibration()
    size = space.size
    return CalibrationResult(
        space=space,
        vector=np.zeros(size) if vector is None else np.asarray(vector),
        misfit=0.0,
        per_variable={},
        iterations=1,
        converged=converged,
        message="test",
    )


def make_point(misfits, weights=None, vector=None, converged=True):
    """Pareto point with explicit measured misfits and a dummy result."""
    names = tuple(misfits)
    resolved = dict(weights) if weights is not None else {n: 1.0 for n in names}
    return ParetoPoint(
        weights=resolved,
        vector=np.zeros(2) if vector is None else np.asarray(vector),
        misfits=misfits,
        scalarised_misfit=float(sum(misfits.values())),
        result=make_result(misfits, vector, converged),
    )
def make_problem_and_space():
    """Two-objective problem together with a calibration space over it."""
    problem = make_problem()
    return problem, make_calibration(problem.space)


def make_head():
    """Coupled model: head cell 0 mirrors unknown k[0]."""
    return HeadModel()


def make_base():
    """Float32 base packed state matching make_space()."""
    return np.zeros(4, dtype="float32")




# --------------------------------------------------------------------------- #
# Objective
# --------------------------------------------------------------------------- #
def test_objective_requires_non_empty_name():
    with pytest.raises(TypeError, match="Objective.name must be a non-empty string"):
        Objective("   ", make_observation_set())


def test_objective_name_is_stripped():
    objective = Objective("  heads  ", make_observation_set())
    assert objective.name == "heads"


def test_objective_rejects_non_observation_set():
    with pytest.raises(TypeError, match="must be an ObservationSet"):
        Objective("heads", ["not", "an", "observation", "set"])


def test_objective_rejects_non_positive_weight():
    with pytest.raises(ValueError, match="must be a positive finite number"):
        Objective("heads", make_observation_set(), weight=0.0)


def test_objective_rejects_non_finite_weight():
    with pytest.raises(ValueError, match="must be a positive finite number"):
        Objective("heads", make_observation_set(), weight=float("nan"))


def test_objective_measurements_alias_observations():
    observations = ObservationSet(
        make_space(),
        [Observation("head", [0], [1.0]), Observation("head", [1], [2.0])],
    )
    objective = Objective("heads", observations)
    assert objective.measurements == observations.observations
    assert objective.n_observations == 2


def test_objective_variables_and_space():
    observations = ObservationSet(
        make_space(),
        [Observation("head", [0], [1.0]), Observation("head", [1], [2.0])],
    )
    objective = Objective("heads", observations)
    assert objective.variables == ("head",)
    assert objective.space.to_dict() == make_space().to_dict()


def test_objective_misfit_is_its_observations_misfit():
    observations = ObservationSet(
        make_space(),
        [Observation("head", [0], [1.0])],
    )
    objective = Objective("heads", observations)
    predicted = {"head": np.array([1.0, 7.0])}
    assert objective.misfit(predicted) == pytest.approx(observations.misfit(predicted))


# --------------------------------------------------------------------------- #
# MultiObjectiveProblem construction
# --------------------------------------------------------------------------- #
def test_problem_requires_at_least_one_objective():
    with pytest.raises(ValueError, match="at least one objective is required"):
        MultiObjectiveProblem([])


def test_problem_rejects_non_objective_entry():
    with pytest.raises(TypeError, match="must contain Objective instances"):
        MultiObjectiveProblem(["heads"])


def test_problem_rejects_duplicate_names():
    first = Objective("heads", make_observation_set(0))
    second = Objective("heads", make_observation_set(1))
    with pytest.raises(ValueError, match="duplicate objective name"):
        MultiObjectiveProblem([first, second])


def test_problem_requires_one_shared_state_space():
    other = StateSpace(
        [
            VariableSpec("head", 3, shape=(3,)),
            VariableSpec("k", 3, shape=(3,), domain="parameter"),
        ]
    )
    alien = Objective(
        "flows",
        ObservationSet(other, [Observation("head", [0], [1.0])]),
    )
    with pytest.raises(ValueError, match="must share one state"):
        MultiObjectiveProblem(
            [Objective("heads", make_observation_set(0)), alien]
        )


def test_problem_objective_lookup_by_name():
    problem = make_problem()
    assert isinstance(problem.objective("heads"), Objective)
    with pytest.raises(KeyError, match="no objective named"):
        problem.objective("missing")


def test_problem_exposes_names_and_space():
    problem = make_problem()
    assert problem.n_objectives == 2
    assert set(problem.names) == {"heads", "flows"}
    assert problem.space.to_dict() == make_space().to_dict()


# --------------------------------------------------------------------------- #
# weight resolution
# --------------------------------------------------------------------------- #
def test_weights_for_none_uses_objective_defaults():
    problem = make_problem()
    assert problem.weights_for(None) == {"heads": 1.0, "flows": 1.0}


def test_weights_for_overrides_merge_over_defaults():
    space = make_space()
    problem = MultiObjectiveProblem(
        [
            Objective("heads", make_observation_set(0, space=space), weight=2.0),
            Objective("flows", make_observation_set(1, space=space), weight=3.0),
        ]
    )
    assert problem.weights_for({"heads": 0.5}) == {"heads": 0.5, "flows": 3.0}


def test_weights_for_rejects_non_mapping():
    problem = make_problem()
    with pytest.raises(TypeError, match="weights must be a mapping"):
        problem.weights_for(["heads"])


def test_weights_for_rejects_unknown_objective():
    problem = make_problem()
    with pytest.raises(KeyError, match="unknown objective name"):
        problem.weights_for({"nope": 1.0})


def test_weights_for_rejects_negative_weight():
    problem = make_problem()
    with pytest.raises(ValueError, match="must be non-negative finite"):
        problem.weights_for({"heads": -1.0})


def test_weights_for_rejects_non_finite_weight():
    problem = make_problem()
    with pytest.raises(ValueError, match="must be non-negative finite"):
        problem.weights_for({"heads": float("inf")})


def test_weights_for_rejects_all_zero():
    problem = make_problem()
    with pytest.raises(ValueError, match="at least one objective weight must be positive"):
        problem.weights_for({"heads": 0.0, "flows": 0.0})


# --------------------------------------------------------------------------- #
# scalarisation
# --------------------------------------------------------------------------- #
def test_scalarised_returns_observation_set():
    problem = make_problem()
    combined = problem.scalarised()
    assert isinstance(combined, ObservationSet)
    assert combined.n_observations == 2


def test_scalarised_concatenates_every_objective():
    problem = make_problem()
    combined = problem.scalarised({"heads": 1.0, "flows": 1.0})
    assert list(combined.offsets) == [0, 1]
    assert list(combined.targets) == [1.0, 2.0]


def test_scalarised_applies_the_trade_off_weight_as_sqrt_rescaling():
    """misfit squares residuals, so each weight is scaled by sqrt(lambda)."""
    problem = make_problem()
    combined = problem.scalarised({"heads": 3.0, "flows": 1.0})
    assert list(combined.weights) == pytest.approx([3.0 ** 0.5, 1.0])


def test_scalarised_misfit_is_the_lambda_weighted_sum():
    """The reduction gives exactly sum_k lambda_k * misfit_k."""
    space = make_space()
    heads = ObservationSet(space, [Observation("head", [0], [1.0])])
    flows = ObservationSet(space, [Observation("head", [1], [2.0])])
    problem = MultiObjectiveProblem([Objective("heads", heads),
                                     Objective("flows", flows)])
    lam = {"heads": 4.0, "flows": 9.0}
    predicted = {"head": np.array([0.3, 1.7])}
    expected = (lam["heads"] * heads.misfit(predicted)
                + lam["flows"] * flows.misfit(predicted))
    assert problem.scalarised(lam).misfit(predicted) == pytest.approx(expected)


def test_scalarised_rejects_all_zero_weights():
    """The shared weight resolver rejects an all-zero vector first."""
    problem = make_problem()
    with pytest.raises(ValueError, match="at least one objective weight"):
        problem.scalarised({"heads": 0.0, "flows": 0.0})


def test_problem_enforces_state_space_by_identity():
    """Equal-but-distinct state spaces are rejected: identity, not equality."""
    assert make_space().to_dict() == make_space().to_dict()
    with pytest.raises(ValueError, match="must share one state"):
        MultiObjectiveProblem(
            [Objective("heads", make_observation_set(0)),
             Objective("flows", make_observation_set(1))]
        )


def test_scalarised_matches_manual_concatenation():
    """The scalarised set is exactly what one shared ObservationSet would give."""
    space = make_space()
    combined = [
        Observation("head", [0], [1.0], weight=2.0),
        Observation("head", [1], [2.0], weight=1.0),
    ]
    problem = MultiObjectiveProblem(
        [
            Objective("heads", ObservationSet(space, [combined[0]]), weight=2.0),
            Objective("flows", ObservationSet(space, [combined[1]]), weight=1.0),
        ]
    )
    scalarised = problem.scalarised({"heads": 1.0, "flows": 1.0})
    manual = ObservationSet(space, combined)
    predicted = {"head": np.array([0.5, 1.5])}
    assert scalarised.misfit(predicted) == pytest.approx(manual.misfit(predicted))


# --------------------------------------------------------------------------- #
# ParetoPoint
# --------------------------------------------------------------------------- #
def test_point_names_are_sorted():
    point = make_point({"flows": 1.0, "heads": 2.0})
    assert point.names == ("flows", "heads")


def test_point_misfit_lookup():
    point = make_point({"heads": 1.5, "flows": 2.5})
    assert point.misfit("heads") == 1.5
    with pytest.raises(KeyError, match="no objective named"):
        point.misfit("nope")


def test_point_requires_weights_mapping():
    with pytest.raises(TypeError, match="ParetoPoint.weights must be a mapping"):
        ParetoPoint(weights=["heads"], vector=np.zeros(2),
                    misfits={"heads": 1.0}, scalarised_misfit=1.0,
                    result=make_result({"heads": 1.0}))


def test_point_requires_misfits_mapping():
    with pytest.raises(TypeError, match="ParetoPoint.misfits must be a mapping"):
        ParetoPoint(weights={"heads": 1.0}, vector=np.zeros(2),
                    misfits=[1.0], scalarised_misfit=1.0,
                    result=make_result({"heads": 1.0}))


def test_point_requires_a_measured_misfit_per_weight():
    """Every weighted objective must report a measured misfit."""
    with pytest.raises(KeyError, match="no measured misfit for"):
        ParetoPoint(weights={"heads": 1.0, "flows": 1.0}, vector=np.zeros(2),
                    misfits={"heads": 1.0}, scalarised_misfit=1.0,
                    result=make_result({"heads": 1.0}))


def test_point_vector_is_float64():
    point = make_point({"heads": 1.0}, vector=np.array([1, 2], dtype="int32"))
    assert point.vector.dtype == np.float64
    assert list(point.vector) == [1.0, 2.0]


def test_point_to_dict_is_json_safe():
    """Every value is coerced to a plain type, so strict json accepts it."""
    point = make_point({"heads": 1.0, "flows": 2.0}, vector=np.array([0.25, 0.5]))
    payload = point.to_dict()
    assert isinstance(payload, dict)
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload


# --------------------------------------------------------------------------- #
# dominance
# --------------------------------------------------------------------------- #
def test_a_point_does_not_dominate_itself():
    """A tie is not dominance: dominance needs strict improvement somewhere."""
    point = make_point({"heads": 1.0, "flows": 1.0})
    assert point.dominates(point) is False


def test_strict_improvement_on_one_objective_dominates():
    better = make_point({"heads": 1.0, "flows": 1.0})
    worse = make_point({"heads": 2.0, "flows": 1.0})
    assert better.dominates(worse) is True
    assert worse.dominates(better) is False


def test_dominates_is_never_symmetric():
    first = make_point({"heads": 1.0, "flows": 2.0})
    second = make_point({"heads": 0.5, "flows": 3.0})
    assert first.dominates(second) is False
    assert second.dominates(first) is False


def test_dominates_rejects_a_foreign_object():
    point = make_point({"heads": 1.0})
    with pytest.raises(TypeError, match=r"dominates\(\): expected a ParetoPoint"):
        point.dominates("not a point")


def test_dominates_rejects_mismatched_objectives():
    point = make_point({"heads": 1.0, "flows": 1.0})
    other = make_point({"heads": 1.0, "concentration": 1.0})
    with pytest.raises(TypeError, match="measure different objectives"):
        point.dominates(other)


# --------------------------------------------------------------------------- #
# non_dominated front
# --------------------------------------------------------------------------- #
def test_non_dominated_of_nothing_is_nothing():
    assert non_dominated([]) == []


def test_non_dominated_keeps_a_single_point():
    point = make_point({"heads": 1.0, "flows": 1.0})
    assert non_dominated([point]) == [point]


def test_non_dominated_drops_the_dominated_point():
    best = make_point({"heads": 1.0, "flows": 1.0})
    mid = make_point({"heads": 2.0, "flows": 2.0})
    worst = make_point({"heads": 3.0, "flows": 3.0})
    front = non_dominated([worst, mid, best])
    assert front == [best]


def test_non_dominated_keeps_a_trade_off_pair():
    head_first = make_point({"heads": 1.0, "flows": 4.0})
    flow_first = make_point({"heads": 4.0, "flows": 1.0})
    front = non_dominated([head_first, flow_first])
    assert set(id(p) for p in front) == {id(head_first), id(flow_first)}


def test_non_dominated_keeps_both_of_two_equal_points():
    """Neither dominates the other, so both survive -- ties are not filtered."""
    first = make_point({"heads": 1.0, "flows": 2.0})
    second = make_point({"heads": 1.0, "flows": 2.0})
    assert len(non_dominated([first, second])) == 2


def test_non_dominated_preserves_production_order():
    """Survivors keep production order, not misfit order."""
    alpha = make_point({"heads": 3.0, "flows": 3.0})
    beta = make_point({"heads": 1.0, "flows": 2.0})
    gamma = make_point({"heads": 2.0, "flows": 1.0})
    assert beta.dominates(alpha) is True
    assert beta.dominates(gamma) is False
    assert gamma.dominates(beta) is False
    front = non_dominated([alpha, beta, gamma])
    assert len(front) == 2
    assert front[0] is beta
    assert front[1] is gamma


def test_non_dominated_rejects_a_foreign_entry():
    point = make_point({"heads": 1.0})
    with pytest.raises(TypeError, match="expected ParetoPoint instances"):
        non_dominated([point, "junk"])


def test_non_dominated_rejects_mismatched_objectives():
    first = make_point({"heads": 1.0, "flows": 1.0})
    second = make_point({"heads": 1.0, "concentration": 1.0})
    with pytest.raises(TypeError, match="points measure different objectives"):
        non_dominated([first, second])


# --------------------------------------------------------------------------- #
# MultiObjectiveCalibrator
# --------------------------------------------------------------------------- #
def test_runner_exposes_its_parts_without_copying():
    """Properties hand back the caller's own objects, not copies."""
    problem, calibration = make_problem_and_space()
    base = make_base()
    runner = MultiObjectiveCalibrator(make_head(), problem, calibration, base)
    assert runner.problem is problem
    assert runner.calibration is calibration
    assert runner.size == 2
    assert runner.problem.names == ("heads", "flows")
    assert np.asarray(runner.base_state).dtype == np.float32


def test_runner_rejects_a_foreign_problem():
    problem, calibration = make_problem_and_space()
    with pytest.raises(TypeError, match="problem must be a MultiObjectiveProblem"):
        MultiObjectiveCalibrator(make_head(), "not a problem", calibration, make_base())


def test_runner_rejects_a_foreign_calibration_space():
    problem, _ = make_problem_and_space()
    with pytest.raises(TypeError, match="calibration must be a CalibrationSpace"):
        MultiObjectiveCalibrator(make_head(), problem, "not a space", make_base())


def test_runner_rejects_a_structurally_different_state_space():
    """The guard compares structure, so a differently shaped space is refused."""
    problem, _ = make_problem_and_space()
    other = StateSpace(
        [
            VariableSpec("head", 3, shape=(3,)),
            VariableSpec("k", 3, shape=(3,), domain="parameter"),
        ]
    )
    alien = CalibrationSpace(other, [FreeParameter("k", -1.0, 1.0)])
    with pytest.raises(ValueError, match="different state space"):
        MultiObjectiveCalibrator(make_head(), problem, alien, make_base())


def test_runner_accepts_a_distinct_but_identical_state_space():
    """The guard is structural, not identity, so an equal copy is accepted."""
    problem, _ = make_problem_and_space()
    twin = CalibrationSpace(make_space(), [FreeParameter("k", -1.0, 1.0)])
    runner = MultiObjectiveCalibrator(make_head(), problem, twin, make_base())
    assert runner.calibration is twin
    assert runner.calibration.space is not problem.space
    assert runner.calibration.space.to_dict() == problem.space.to_dict()


def test_solver_is_fresh_for_every_call():
    """A caller's calibrator is never mutated, so two fits cannot interfere."""
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(make_head(), problem, calibration, make_base())
    first = runner.solver()
    second = runner.solver()
    assert isinstance(first, Calibrator)
    assert first is not second


def test_runner_does_not_validate_hyperparameters_at_construction():
    """Construction accepts anything; the solver build rejects it."""
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), learning_rate=-1.0
    )
    with pytest.raises(ValueError, match="learning_rate must be a positive finite"):
        runner.solver()


def test_run_reports_every_objective_as_unweighted():
    """Reported misfits are unweighted, so points stay comparable."""
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    point = runner.run()
    assert isinstance(point, ParetoPoint)
    assert sorted(point.misfits) == ["flows", "heads"]
    assert point.weights == {"heads": 1.0, "flows": 1.0}
    assert np.asarray(point.vector).shape == (2,)


def test_run_scalarised_is_the_weighted_sum_of_reported_misfits():
    """scalarised_misfit is lambda dot unweighted misfit, whatever lambda is."""
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    point = runner.run({"heads": 0.25, "flows": 3.0})
    expected = sum(point.weights[n] * point.misfits[n] for n in point.weights)
    assert point.scalarised_misfit == pytest.approx(expected)


def test_run_measures_an_objective_weighted_to_zero():
    """A dropped objective could not be ranked by dominance, so it is measured."""
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    point = runner.run({"heads": 0.0, "flows": 1.0})
    assert point.weights["heads"] == 0.0
    assert point.misfits["heads"] >= 0.0
    assert np.isfinite(point.misfits["heads"])
    assert point.scalarised_misfit == pytest.approx(point.misfits["flows"])


def test_run_rejects_all_zero_weights():
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(make_head(), problem, calibration, make_base())
    with pytest.raises(ValueError, match="at least one objective weight"):
        runner.run({"heads": 0.0, "flows": 0.0})


# --------------------------------------------------------------------------- #
# predict_per_variable
# --------------------------------------------------------------------------- #
def test_predict_per_variable_covers_every_space_variable():
    problem, calibration = make_problem_and_space()
    out = predict_per_variable(make_head(), calibration, make_base(), np.zeros(2))
    assert sorted(out) == ["head", "k"]
    assert out["head"].shape == (2,)
    assert out["k"].shape == (2,)


def test_predict_per_variable_rejects_a_non_tensor_model():
    _, calibration = make_problem_and_space()
    with pytest.raises(TypeError, match="forward must return a tensor"):
        predict_per_variable(NotTensor(), calibration, make_base(), np.zeros(2))


def test_predict_per_variable_rejects_a_wrong_sized_vector():
    _, calibration = make_problem_and_space()
    with pytest.raises(ValueError, match="expected 2 unknown values"):
        predict_per_variable(make_head(), calibration, make_base(), np.zeros(9))


# --------------------------------------------------------------------------- #
# MultiObjectiveSweep and scan_pareto
# --------------------------------------------------------------------------- #
def test_empty_sweep_is_empty():
    sweep = MultiObjectiveSweep(None, [])
    assert len(sweep) == 0
    assert sweep.problem is None
    assert sweep.points == ()
    assert sweep.front == ()
    assert sweep.converged == ()
    assert list(sweep) == []


def test_scan_covers_the_integer_simplex():
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    sweep = scan_pareto(runner, steps=2)
    assert len(sweep) == 3
    assert sweep.problem is problem
    assert [p.weights["heads"] for p in sweep] == [0.0, 0.5, 1.0]
    assert [p.weights["flows"] for p in sweep] == [1.0, 0.5, 0.0]
    assert all(isinstance(p, ParetoPoint) for p in sweep)


def test_scan_converged_is_aligned_with_points():
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    sweep = scan_pareto(runner, steps=2)
    assert len(sweep.converged) == len(sweep)
    assert all(flag is False or flag is True or flag is None for flag in sweep.converged)


def test_scan_front_is_a_subset_of_the_points():
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    sweep = scan_pareto(runner, steps=2)
    assert len(sweep.front) >= 1
    assert {id(p) for p in sweep.front} <= {id(p) for p in sweep.points}
    assert len(sweep.front) <= len(sweep)


def test_scan_measures_a_weight_zero_objective():
    """Weight zero means not minimised, not unreported."""
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    head_only = next(p for p in scan_pareto(runner, steps=2) if p.weights["heads"] == 0.0)
    assert "heads" in head_only.misfits
    assert np.isfinite(head_only.misfits["heads"])


def test_scan_rejects_a_non_positive_step_budget():
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(make_head(), problem, calibration, make_base())
    for bad in (0, -1):
        with pytest.raises(ValueError, match="steps must be >= 1"):
            scan_pareto(runner, steps=bad)


def test_scan_grid_size_matches_the_combinatorial_formula():
    """comb(steps + n - 1, n - 1) points for n objectives and a given budget."""
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=5
    )
    assert len(scan_pareto(runner, steps=1)) == 2
    assert len(scan_pareto(runner, steps=2)) == 3
    assert MAX_SCAN_POINTS == 512


# --------------------------------------------------------------------------- #
# CoupledUncertainty and propagate_coupled
# --------------------------------------------------------------------------- #
def test_coupled_from_a_real_single_objective_propagation():
    """from_uncertainty consumes the R8.4 PredictionUncertainty directly."""
    _, calibration = make_problem_and_space()
    observations = ObservationSet(calibration.space, [Observation("head", [0], [1.0])])
    solver = Calibrator(make_head(), observations, calibration, make_base(), max_iter=10)
    uncertainty = solver.propagate(ridge=1e-6)
    assert isinstance(uncertainty, PredictionUncertainty)
    derived = CoupledUncertainty.from_uncertainty({"heads": 1.0}, uncertainty)
    assert isinstance(derived, CoupledUncertainty)
    assert derived.weights == {"heads": 1.0}
    assert derived.std.shape == uncertainty.std.shape
    assert derived.covariance.shape == uncertainty.covariance.shape


def test_coupled_per_variable_shape_differs_from_prediction_uncertainty():
    """CoupledUncertainty maps a variable to a flat array, not a mean/std dict."""
    _, calibration = make_problem_and_space()
    observations = ObservationSet(calibration.space, [Observation("head", [0], [1.0])])
    solver = Calibrator(make_head(), observations, calibration, make_base(), max_iter=10)
    uncertainty = solver.propagate(ridge=1e-6)
    derived = CoupledUncertainty.from_uncertainty({"heads": 1.0}, uncertainty)
    assert isinstance(uncertainty.per_variable["head"], dict)
    assert set(uncertainty.per_variable["head"]) == {"mean", "std"}
    assert isinstance(derived.per_variable["head"], np.ndarray)


def test_coupled_spread_splits_the_flat_std():
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    point = runner.run()
    coupled = propagate_coupled(runner, point)
    assert isinstance(coupled, CoupledUncertainty)
    assert coupled.names == ("head", "k")
    assert coupled.std.shape == (4,)
    assert coupled.covariance.shape == (2, 2)
    assert coupled.spread("head").shape == (2,)
    assert np.all(coupled.std >= 0.0)
    assert bool(np.all(np.isfinite(coupled.std)))


def test_coupled_spread_rejects_an_unknown_variable():
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    coupled = propagate_coupled(runner, runner.run())
    with pytest.raises(KeyError, match="no variable named"):
        coupled.spread("nope")


def test_coupled_to_dict_is_json_safe_and_omits_per_variable():
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base(), max_iter=12
    )
    coupled = propagate_coupled(runner, runner.run())
    payload = coupled.to_dict()
    assert sorted(payload) == ["covariance", "mean", "std", "vector", "weights"]
    assert "per_variable" not in payload
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload


# --------------------------------------------------------------------------- #
# validation paths
# --------------------------------------------------------------------------- #
class WithParameter(torch.nn.Module):
    """Model owning a real parameter, so a device can be read off it."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x


def test_runner_exposes_the_model_it_was_given():
    problem, calibration = make_problem_and_space()
    model = make_head()
    runner = MultiObjectiveCalibrator(model, problem, calibration, make_base())
    assert runner.model is model


def test_predict_per_variable_reads_a_device_from_the_model():
    """A parameterised model reports its own device rather than the CPU default."""
    _, calibration = make_problem_and_space()
    predicted = predict_per_variable(
        WithParameter(), calibration, make_base(), np.zeros(2)
    )
    assert sorted(predicted) == ["head", "k"]


def test_scalarised_matches_observations_to_their_own_variable():
    """One objective may observe several variables; each is matched by name."""
    space = make_space()
    both = ObservationSet(
        space,
        [Observation("head", [0], [1.0]), Observation("k", [0], [0.5])],
    )
    assert Objective("heads", both).variables == ("head", "k")
    problem = MultiObjectiveProblem(
        [
            Objective("heads", both),
            Objective("flows", make_observation_set(space=space)),
        ]
    )
    runner = MultiObjectiveCalibrator(
        make_head(), problem, make_calibration(space), make_base(), max_iter=8
    )
    point = runner.run()
    assert sorted(point.misfits) == ["flows", "heads"]
    assert all(np.isfinite(value) for value in point.misfits.values())


def test_sweep_rejects_a_non_point_entry():
    problem, _ = make_problem_and_space()
    with pytest.raises(TypeError, match="points must contain ParetoPoint"):
        MultiObjectiveSweep(problem, [None])


def test_sweep_reports_none_when_a_point_carries_no_result():
    """Convergence is unknowable without a result, so it is None, not False."""
    problem, _ = make_problem_and_space()
    point = ParetoPoint(
        weights={"heads": 1.0, "flows": 1.0},
        vector=np.zeros(2),
        misfits={"heads": 1.0, "flows": 2.0},
        scalarised_misfit=3.0,
        result=None,
    )
    assert MultiObjectiveSweep(problem, [point]).converged == (None,)


def test_coupled_rejects_a_non_array_field():
    with pytest.raises(TypeError, match="must be an ndarray"):
        CoupledUncertainty(
            {"heads": 1.0}, [0.0], np.zeros(2), np.ones(2),
            {"head": np.zeros(2)}, np.eye(2),
        )


def test_coupled_rejects_a_non_mapping_per_variable():
    with pytest.raises(TypeError, match="per_variable must be a mapping"):
        CoupledUncertainty(
            {"heads": 1.0}, np.zeros(2), np.zeros(2), np.ones(2),
            ["head"], np.eye(2),
        )


def test_coupled_rejects_per_variable_coverage_that_disagrees():
    """A spread that does not tile the flat spread cannot be reported per variable."""
    with pytest.raises(ValueError, match="per-variable spreads cover"):
        CoupledUncertainty(
            {"heads": 1.0}, np.zeros(2), np.zeros(4), np.ones(4),
            {"head": np.zeros(2), "k": np.zeros(1)}, np.eye(2),
        )


def test_from_uncertainty_rejects_a_foreign_payload():
    with pytest.raises(TypeError, match="expected a PredictionUncertainty"):
        CoupledUncertainty.from_uncertainty({"heads": 1.0}, "not an uncertainty")


def test_propagate_coupled_rejects_a_foreign_runner():
    with pytest.raises(TypeError, match="runner must be a MultiObjectiveCalibrator"):
        propagate_coupled(
            "not a runner", make_point({"heads": 1.0, "flows": 2.0})
        )


def test_propagate_coupled_rejects_a_foreign_point():
    with pytest.raises(TypeError, match="expected a ParetoPoint"):
        propagate_coupled(make_runner(), "not a point")


# --------------------------------------------------------------------------- #
# helper guards
# --------------------------------------------------------------------------- #
def test_scan_pareto_rejects_a_grid_larger_than_the_ceiling():
    """The scan ceiling is reachable through the public API, so it is tested."""
    problem, calibration = make_problem_and_space()
    runner = MultiObjectiveCalibrator(
        make_head(), problem, calibration, make_base()
    )
    with pytest.raises(ValueError, match="exceeds MAX_SCAN_POINTS"):
        scan_pareto(runner, steps=MAX_SCAN_POINTS + 1)


def test_weight_helper_defaults_every_name_to_one():
    """Direct helper call: the public caller resolves ``None`` before this."""
    import flopy_surrogate.core.multiobjective as mo

    resolved = mo._resolve_weights(None, ("heads", "flows"), "Test")
    assert resolved == {"heads": 1.0, "flows": 1.0}


def test_weight_helper_rejects_a_non_mapping():
    """Direct helper call: ``weights_for`` raises its own mapping error first."""
    import flopy_surrogate.core.multiobjective as mo

    with pytest.raises(TypeError, match="weights must be a mapping"):
        mo._resolve_weights([1.0, 2.0], ("heads",), "Test")


def test_weight_helper_rejects_a_missing_objective():
    """Direct helper call: the public caller always passes a complete mapping."""
    import flopy_surrogate.core.multiobjective as mo

    with pytest.raises(KeyError, match="missing weight for objective"):
        mo._resolve_weights({"heads": 1.0}, ("heads", "flows"), "Test")


def test_grid_helper_rejects_zero_objectives():
    """Direct helper call: a problem always declares at least one objective."""
    import flopy_surrogate.core.multiobjective as mo

    with pytest.raises(ValueError, match="objectives must be >= 1"):
        mo._simplex_grid(0, 2)


def test_grid_helper_rejects_zero_steps():
    """Direct helper call: ``scan_pareto`` validates the step budget itself."""
    import flopy_surrogate.core.multiobjective as mo

    with pytest.raises(ValueError, match="steps must be >= 1"):
        mo._simplex_grid(2, 0)
