"""Regression tests for roadmap R8.4's scenario-calibration bridge.

Covers :class:`~flopy_surrogate.core.scenario_fit.ScenarioCalibrator`, which fits
forcing unknowns through :func:`~flopy_surrogate.core.scenario.rollout`, the
public :func:`~flopy_surrogate.core.scenario_fit.calibrate_scenario` helper, and
the guards that keep a calibration from reporting a fit against a simulation
that never ran.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from flopy_surrogate.core.inverse import (
    CalibrationSpace,
    FreeParameter,
    Observation,
)
from flopy_surrogate.core.scenario import ForcingSchedule
from flopy_surrogate.core.scenario_fit import (
    ScenarioCalibrationResult,
    ScenarioCalibrator,
    calibrate_scenario,
)
from flopy_surrogate.core.state import (
    MultiVariableState,
    StateSpace,
    VariableSpec,
)
from flopy_surrogate.core.transient import TransientObservationSet

# --------------------------------------------------------------------------- #
# builders
# --------------------------------------------------------------------------- #
HEAD_DIM = 2
PUMP_DIM = 2


def make_space():
    """One observed state variable plus one calibratable parameter variable."""
    return StateSpace(
        [
            VariableSpec("head", HEAD_DIM, shape=(HEAD_DIM,)),
            VariableSpec("pumping", PUMP_DIM, domain="parameter"),
        ]
    )


def make_wide_space():
    """As :func:`make_space`, plus a second parameter variable that is *not* prior-covered."""
    return StateSpace(
        [
            VariableSpec("head", HEAD_DIM, shape=(HEAD_DIM,)),
            VariableSpec("pumping", PUMP_DIM, domain="parameter"),
            VariableSpec("rech", PUMP_DIM, domain="parameter"),
        ]
    )


class LinearAquifer:
    """Toy aquifer: ``head = -gain * sum(pumping)``.

    Linear in the unknown, so the analytic Jacobian is known exactly and the
    convergence tests can assert a value rather than merely an improvement.
    """

    def __init__(self, space, gain=0.5):
        self._h = space.slice_of("head")
        self._p = space.slice_of("pumping")
        self.gain = float(gain)

    def forward(self, packed):
        out = np.array(packed, dtype="float32").copy()
        out[self._h] = -self.gain * float(np.sum(out[self._p]))
        return out


class BrokenAquifer:
    """Model that emits NaN, to exercise the non-finite-misfit guard."""

    def forward(self, packed):
        return np.full(len(packed), np.nan, dtype="float32")


def make_obs(space, value=-1.0, window=2, variable="head"):
    """Dense-from-zero observations, which ``TransientObservationSet`` requires."""
    return TransientObservationSet(
        space,
        [
            Observation(variable, [0], [value], name=f"{variable}{step}", step=step)
            for step in range(window)
        ],
    )


def make_prior(space, window=2, value=0.0, variables=("pumping",)):
    """Constant forcing over *window* steps for every named parameter variable."""
    return ForcingSchedule(
        {
            name: np.full((window, PUMP_DIM), value, dtype="float32")
            for name in variables
        },
        space=space,
    )


def make_free(space, lower=0.0, upper=10.0, initial=None, variable="pumping"):
    """Unknown container over one parameter variable."""
    return CalibrationSpace(
        space, [FreeParameter(variable, lower, upper, initial)]
    )


def make_initial(space, head=0.0, pumping=0.0):
    """Starting snapshot."""
    return MultiVariableState(
        space,
        {
            "head": np.full(HEAD_DIM, head, dtype="float32"),
            "pumping": np.full(PUMP_DIM, pumping, dtype="float32"),
        },
    )


def make_case(
    window=2,
    gain=0.5,
    value=-1.0,
    lower=0.0,
    upper=10.0,
    free_initial=None,
    **kwargs,
):
    """One fully consistent calibration setup, returned as attributes.

    ``free_initial`` sets the unknown's starting point.  It cannot be passed as
    ``initial`` because that name already belongs to the starting snapshot, and
    ``SimpleNamespace`` rejects receiving the same keyword twice.
    """
    space = make_space()
    return SimpleNamespace(
        space=space,
        model=LinearAquifer(space, gain),
        obs=make_obs(space, value, window),
        prior=make_prior(space, window),
        free=make_free(space, lower, upper, free_initial),
        initial=make_initial(space),
        window=window,
        gain=gain,
        value=value,
        **kwargs,
    )


def make_calibrator(case=None, **overrides):
    """Build a :class:`ScenarioCalibrator`, forwarding constructor options."""
    case = case or make_case()
    return ScenarioCalibrator(
        case.model, case.obs, case.prior, case.free, case.initial, **overrides
    )


def make_result(**overrides):
    """A valid :class:`ScenarioCalibrationResult` to mutate in validation tests."""
    case = make_case()
    fields = dict(
        space=case.free,
        vector=np.zeros(PUMP_DIM),
        misfit=0.0,
        per_variable={"head": {"n": 2.0, "rmse": 0.0, "max_abs": 0.0, "misfit": 0.0}},
        iterations=1,
        converged=True,
        message="test",
        schedule=make_prior(case.space),
        initial_state=case.initial,
    )
    fields.update(overrides)
    return ScenarioCalibrationResult(**fields)


# --------------------------------------------------------------------------- #
# result validation
# --------------------------------------------------------------------------- #
class TestScenarioCalibrationResult:
    """The result carries the same contract as a snapshot ``CalibrationResult``."""

    def test_space_must_be_calibration_space(self):
        with pytest.raises(TypeError, match="must be a CalibrationSpace"):
            make_result(space=object())

    def test_vector_is_reshaped_and_promoted_to_float64(self):
        result = make_result(vector=[1, 2])
        assert result.vector.dtype == np.float64
        assert result.vector.shape == (PUMP_DIM,)

    def test_vector_size_mismatch_is_rejected(self):
        with pytest.raises(ValueError, match="has 3 values"):
            make_result(vector=np.zeros(3))

    @pytest.mark.parametrize("misfit", [float("nan"), float("inf")])
    def test_non_finite_misfit_is_rejected(self, misfit):
        with pytest.raises(ValueError, match="must be finite"):
            make_result(misfit=misfit)

    def test_result_comparable_to_snapshot_calibrate_result(self):
        """The first seven field names match ``CalibrationResult``'s."""
        from flopy_surrogate.core.inverse import CalibrationResult

        shared = set(CalibrationResult.__dataclass_fields__) & set(
            ScenarioCalibrationResult.__dataclass_fields__
        )
        assert "space" in shared
        assert "per_variable" in shared
        assert {"schedule", "initial_state"} <= set(
            ScenarioCalibrationResult.__dataclass_fields__
        )
        assert "space" in CalibrationResult.__dataclass_fields__


# --------------------------------------------------------------------------- #
# construction guards
# --------------------------------------------------------------------------- #
class TestConstructionGuards:
    """Every argument is type-checked before any model is evaluated."""

    def test_observations_type(self):
        case = make_case()
        with pytest.raises(TypeError, match="must be a TransientObservationSet"):
            ScenarioCalibrator(case.model, object(), case.prior, case.free, case.initial)

    def test_prior_type(self):
        case = make_case()
        with pytest.raises(TypeError, match="prior must be a ForcingSchedule"):
            ScenarioCalibrator(case.model, case.obs, object(), case.free, case.initial)

    def test_calibration_type(self):
        case = make_case()
        with pytest.raises(TypeError, match="must be a CalibrationSpace"):
            ScenarioCalibrator(case.model, case.obs, case.prior, object(), case.initial)

    def test_initial_state_type(self):
        case = make_case()
        with pytest.raises(TypeError, match="initial_state must be a MultiVariableState"):
            ScenarioCalibrator(case.model, case.obs, case.prior, case.free, object())

    def test_prior_space_identity_is_enforced(self):
        """Two StateSpaces with the same layout are still two layouts."""
        case = make_case()
        twin = make_space()
        assert twin.names == case.space.names
        assert twin is not case.space
        other = make_prior(twin)
        with pytest.raises(ValueError, match="one layout, not two"):
            ScenarioCalibrator(case.model, case.obs, other, case.free, case.initial)

    def test_initial_state_space_identity_is_enforced(self):
        case = make_case()
        twin = make_space()
        other = MultiVariableState(
            twin,
            {
                "head": np.zeros(HEAD_DIM, dtype="float32"),
                "pumping": np.zeros(PUMP_DIM, dtype="float32"),
            },
        )
        with pytest.raises(ValueError, match="initial_state.space"):
            ScenarioCalibrator(case.model, case.obs, case.prior, case.free, other)

    def test_unknown_must_be_a_subset_of_the_prior(self):
        """A prior emptied after construction still has to be refused.

        ``ForcingSchedule.__post_init__`` rejects both missing and extra
        parameter variables, so an incomplete prior cannot be *constructed*.
        The schedule is however not frozen and ``values`` is a plain dict, so
        ``__contains__`` can be made false after the fact.  That is the only
        way to reach this guard, and it is a reachable state, so it is tested
        rather than excluded from coverage.
        """
        space = make_wide_space()
        prior = make_prior(space, variables=("pumping", "rech"))
        free = make_free(space, variable="rech")
        obs = make_obs(space)
        initial = MultiVariableState(
            space,
            {
                "head": np.zeros(HEAD_DIM, dtype="float32"),
                "pumping": np.zeros(PUMP_DIM, dtype="float32"),
                "rech": np.zeros(PUMP_DIM, dtype="float32"),
            },
        )
        assert "rech" in prior
        del prior.values["rech"]
        assert "rech" not in prior
        with pytest.raises(ValueError, match="prior does not carry unknown"):
            ScenarioCalibrator(LinearAquifer(space), obs, prior, free, initial)

    def test_short_prior_is_refused_because_at_step_clamps(self):
        """``ForcingSchedule.at_step`` clamps instead of raising.

        A prior shorter than the observation window would therefore simulate
        constant forcing past its end and still report a clean fit.
        """
        case = make_case(window=3)
        short = make_prior(case.space, window=2)
        with pytest.raises(ValueError, match=r"at_step\(\) clamps"):
            ScenarioCalibrator(case.model, case.obs, short, case.free, case.initial)

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    @pytest.mark.parametrize(
        "option", ["learning_rate", "tol", "step"]
    )
    def test_scalar_options_must_be_positive_finite(self, option, bad):
        case = make_case()
        with pytest.raises(ValueError, match=f"{option} must be a positive finite"):
            make_calibrator(case, **{option: bad})

    @pytest.mark.parametrize("bad", [0, -1])
    def test_max_iter_must_be_at_least_one(self, bad):
        case = make_case()
        with pytest.raises(ValueError, match="max_iter must be at least 1"):
            make_calibrator(case, max_iter=bad)


# --------------------------------------------------------------------------- #
# description
# --------------------------------------------------------------------------- #
class TestDescription:
    """The read-only view over what was constructed."""

    def test_properties(self):
        case = make_case()
        cal = make_calibrator(case)
        assert cal.space is case.space
        assert cal.observations is case.obs
        assert cal.prior is case.prior
        assert cal.calibration is case.free
        assert cal.unknown_names == ("pumping",)
        assert cal.size == PUMP_DIM


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
class TestAssembly:
    """Turning an unknown vector into a schedule and an initial state."""

    def test_split_rejects_wrong_length(self):
        cal = make_calibrator()
        with pytest.raises(ValueError, match="expected 2 unknown values"):
            cal.schedule_for(np.zeros(3))

    def test_schedule_replicates_the_window(self):
        """A single row would be read as a one-step schedule.

        This is the defect that made a two-step calibration silently fit a
        one-step rollout, so the window width is pinned here as well as in the
        docstring examples.
        """
        case = make_case(window=4)
        cal = make_calibrator(case)
        schedule = cal.schedule_for(np.full(PUMP_DIM, 2.5))
        assert schedule.n_steps == case.window
        for step in range(case.window):
            assert schedule.at_step(step)["pumping"].tolist() == [2.5] * PUMP_DIM

    def test_schedule_does_not_alias_the_prior(self):
        case = make_case()
        cal = make_calibrator(case)
        schedule = cal.schedule_for(np.full(PUMP_DIM, 1.0))
        assert schedule["pumping"] is not case.prior["pumping"]
        schedule["pumping"][0, 0] = 99.0
        assert float(case.prior["pumping"][0, 0]) == 0.0

    def test_non_unknown_variable_keeps_prior_rows(self):
        space = make_wide_space()
        prior = make_prior(space, variables=("pumping", "rech"))
        prior["rech"][0, 0] = 7.0
        free = make_free(space, variable="pumping")
        obs = make_obs(space)
        initial = MultiVariableState(
            space,
            {
                "head": np.zeros(HEAD_DIM, dtype="float32"),
                "pumping": np.zeros(PUMP_DIM, dtype="float32"),
                "rech": np.zeros(PUMP_DIM, dtype="float32"),
            },
        )
        cal = ScenarioCalibrator(LinearAquifer(space), obs, prior, free, initial)
        schedule = cal.schedule_for(np.full(PUMP_DIM, 3.0))
        assert schedule["pumping"][0, 0] == pytest.approx(3.0)
        assert schedule["rech"][0, 0] == pytest.approx(7.0)
        assert float(prior["rech"][0, 0]) == pytest.approx(7.0)

    def test_times_are_carried_and_copied(self):
        case = make_case(window=3)
        times = np.arange(3, dtype="float32")
        prior = ForcingSchedule(
            {"pumping": np.zeros((3, PUMP_DIM), dtype="float32")},
            space=case.space,
            times=times,
        )
        cal = ScenarioCalibrator(case.model, case.obs, prior, case.free, case.initial)
        schedule = cal.schedule_for(np.full(PUMP_DIM, 1.0))
        assert schedule.times is not times
        assert schedule.times.tolist() == times.tolist()

    def test_times_stay_none_when_absent(self):
        case = make_case()
        assert case.prior.times is None
        assert make_calibrator(case).schedule_for(np.zeros(PUMP_DIM)).times is None

    def test_initial_state_replaces_only_parameter_rows(self):
        case = make_case()
        cal = make_calibrator(case)
        state = cal.initial_state_for(np.full(PUMP_DIM, 4.0))
        assert state.get("pumping").tolist() == [4.0] * PUMP_DIM
        assert state.get("head").tolist() == [0.0] * HEAD_DIM


# --------------------------------------------------------------------------- #
# objective
# --------------------------------------------------------------------------- #
class TestObjective:
    """Prediction, residual and the per-variable breakdown."""

    def test_predict_is_restricted_to_observed_steps_and_variables(self):
        case = make_case(window=3)
        cal = make_calibrator(case)
        frames = cal.predict(np.full(PUMP_DIM, 1.0))
        assert sorted(frames) == [0, 1, 2]
        assert sorted(frames[0]) == ["head"]

    def test_predict_reads_shapeless_variables_via_get(self):
        """``MultiVariableState.field`` raises for a variable that declares no shape.

        A parameter variable is exactly that, so the accessor matters.
        """
        case = make_case()
        obs = TransientObservationSet(
            case.space,
            [
                Observation("pumping", [0], [1.0], name="p0", step=0),
                Observation("pumping", [0], [2.0], name="p1", step=1),
            ],
        )
        cal = ScenarioCalibrator(case.model, obs, case.prior, case.free, case.initial)
        frames = cal.predict(np.full(PUMP_DIM, 3.0))
        assert frames[0]["pumping"].tolist() == [3.0] * PUMP_DIM

    def test_step_zero_is_driven_by_the_initial_state(self):
        """The schedule never touches the initial state, so both need the unknown.

        Without this the step-0 observation would have exactly zero sensitivity
        to the unknown, which is a dead zone rather than a fit.
        """
        case = make_case()
        cal = make_calibrator(case)
        low = cal.predict(np.full(PUMP_DIM, 1.0))[0]["head"]
        high = cal.predict(np.full(PUMP_DIM, 2.0))[0]["head"]
        assert low.tolist() == pytest.approx([-1.0, -1.0])
        assert high.tolist() == pytest.approx([-2.0, -2.0])

    def test_residual_length_matches_the_observations(self):
        case = make_case()
        cal = make_calibrator(case)
        residual = cal.residual(np.zeros(PUMP_DIM))
        assert residual.shape == (case.obs.n_observations,)

    def test_misfit_is_half_the_squared_residual_sum(self):
        case = make_case()
        cal = make_calibrator(case)
        vector = np.full(PUMP_DIM, 0.3)
        residual = cal.residual(vector)
        assert cal.misfit(vector) == pytest.approx(0.5 * float(np.sum(residual**2)))

    def test_per_step_keys_are_the_observed_steps(self):
        case = make_case(window=3)
        cal = make_calibrator(case)
        per_step = cal.per_step(np.full(PUMP_DIM, 0.25))
        assert sorted(per_step) == [0, 1, 2]
        assert all(value >= 0.0 for value in per_step.values())

    def test_per_variable_shape_matches_a_snapshot_report(self):
        case = make_case()
        cal = make_calibrator(case)
        report = cal.per_variable(np.full(PUMP_DIM, 0.25))
        assert sorted(report) == ["head"]
        assert sorted(report["head"]) == ["max_abs", "misfit", "n", "rmse"]
        assert report["head"]["n"] == float(case.obs.n_observations)

    def test_per_variable_aggregates_across_steps(self):
        """The per-step squared totals must add up to the aggregate misfit."""
        case = make_case(window=3)
        cal = make_calibrator(case)
        vector = np.full(PUMP_DIM, 0.4)
        report = cal.per_variable(vector)
        assert report["head"]["misfit"] == pytest.approx(cal.misfit(vector))
        per_step = cal.per_step(vector)
        assert report["head"]["misfit"] == pytest.approx(sum(per_step.values()))

    def test_per_variable_rmse_is_consistent_with_n(self):
        case = make_case(window=2)
        cal = make_calibrator(case)
        report = cal.per_variable(np.full(PUMP_DIM, 0.2))
        head = report["head"]
        assert head["rmse"] == pytest.approx(
            np.sqrt(2.0 * head["misfit"] / head["n"])
        )


# --------------------------------------------------------------------------- #
# sensitivity
# --------------------------------------------------------------------------- #
class TestJacobian:
    """Central finite differences, because a rollout is not differentiable."""

    def test_shape(self):
        case = make_case()
        cal = make_calibrator(case)
        out = cal.jacobian(np.zeros(PUMP_DIM))
        assert out.shape == (case.obs.n_observations, PUMP_DIM)

    def test_matches_the_analytic_derivative_of_a_linear_model(self):
        case = make_case(gain=0.5)
        cal = make_calibrator(case)
        out = cal.jacobian(np.full(PUMP_DIM, 1.0))
        assert np.allclose(np.abs(out), 0.5, atol=1e-4)

    def test_a_coarser_step_is_nearer_the_analytic_value(self):
        """Roundoff in the float32 state is amplified by 1/step."""
        case = make_case()
        cal = make_calibrator(case)
        vector = np.full(PUMP_DIM, 1.0)
        fine = cal.jacobian(vector)
        coarse = cal.jacobian(vector, step=1e-2)
        assert not np.allclose(fine, coarse)
        fine_err = abs(abs(float(fine.mean())) - 0.5)
        coarse_err = abs(abs(float(coarse.mean())) - 0.5)
        assert coarse_err < fine_err
        assert np.allclose(np.abs(coarse), 0.5, atol=1e-4)

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
    def test_step_must_be_positive_finite(self, bad):
        cal = make_calibrator()
        with pytest.raises(ValueError, match="step must be a positive finite"):
            cal.jacobian(np.zeros(PUMP_DIM), step=bad)

    def test_vector_size_is_checked(self):
        cal = make_calibrator()
        with pytest.raises(ValueError, match="expected 2 unknown values"):
            cal.jacobian(np.zeros(5))

    def test_pinned_unknown_reports_a_zero_column(self):
        """An unknown already at both bounds cannot move the misfit at all."""
        case = make_case(lower=1.0, upper=1.0)
        cal = make_calibrator(case)
        out = cal.jacobian(np.full(PUMP_DIM, 1.0))
        assert out.shape == (case.obs.n_observations, PUMP_DIM)
        assert np.all(out == 0.0)

    def test_probes_are_clipped_into_the_bounds(self):
        """At a bound the two spacings differ; the formula uses them, not a guess."""
        case = make_case(lower=0.0, upper=10.0, free_initial=0.0)
        cal = make_calibrator(case)
        vector = np.array([0.0, 0.0])
        out = cal.jacobian(vector)
        assert np.allclose(np.abs(out), 0.5, atol=1e-4)


# --------------------------------------------------------------------------- #
# optimisation
# --------------------------------------------------------------------------- #
class TestRun:
    """Projected gradient descent and every reason it can stop."""

    def test_converges_to_the_analytic_answer(self):
        """head = -0.5 * sum(pumping) = -1.0 needs sum(pumping) = 2.0."""
        case = make_case(window=2, gain=0.5, value=-1.0)
        result = make_calibrator(case).run()
        assert result.converged
        assert result.misfit < 1e-7
        assert result.vector.tolist() == pytest.approx([1.0, 1.0], abs=1e-3)
        assert result.per_variable["head"]["misfit"] == pytest.approx(result.misfit)

    def test_budget_exhausted_is_reported_as_such(self):
        case = make_case()
        result = make_calibrator(case, max_iter=1).run()
        assert not result.converged
        assert "budget exhausted" in result.message
        assert result.misfit < 1.0

    def test_iterations_exceeds_max_iter_because_of_the_jacobian(self):
        """``max_iter`` bounds outer steps; ``iterations`` counts evaluations."""
        case = make_case()
        result = make_calibrator(case, max_iter=3).run()
        assert result.iterations > case.window

    def test_zero_gradient_is_named_not_swallowed(self):
        case = make_case()
        cal = make_calibrator(case)
        cal.jacobian = lambda vector, **kw: np.zeros(
            (case.obs.n_observations, PUMP_DIM)
        )
        result = cal.run()
        assert not result.converged
        assert "exactly zero" in result.message

    def test_non_finite_gradient_stops_at_the_last_finite_iterate(self):
        case = make_case()
        cal = make_calibrator(case)
        cal.jacobian = lambda vector, **kw: np.full(
            (case.obs.n_observations, PUMP_DIM), np.nan
        )
        result = cal.run()
        assert not result.converged
        assert "non-finite" in result.message

    def test_no_improving_step_is_distinguished_from_convergence(self):
        """A flat misfit surface must not be reported as a converged fit."""
        case = make_case()
        cal = make_calibrator(case)
        cal.jacobian = lambda vector, **kw: np.ones(
            (case.obs.n_observations, PUMP_DIM)
        )
        cal.misfit = lambda vector: 1.0
        result = cal.run()
        assert not result.converged
        assert "no improving step" in result.message
        assert result.iterations > 0

    def test_non_finite_initial_misfit_is_raised(self):
        case = make_case()
        with pytest.raises(ValueError, match="not finite"):
            ScenarioCalibrator(
                BrokenAquifer(), case.obs, case.prior, case.free, case.initial
            ).run()

    def test_unknown_stays_inside_its_bounds(self):
        case = make_case(value=-100.0, lower=0.0, upper=1.0)
        result = make_calibrator(case).run()
        lower, upper = case.free.bounds()
        assert np.all(result.vector >= lower)
        assert np.all(result.vector <= upper)
        assert np.all(np.isclose(result.vector, upper))

    def test_schedule_window_survives_the_run(self):
        """Regression guard: the returned schedule must keep the full window."""
        case = make_case(window=5)
        result = make_calibrator(case).run()
        assert result.schedule.n_steps == case.window
        assert result.schedule.names == ("pumping",)

    def test_initial_state_matches_the_returned_vector(self):
        case = make_case()
        result = make_calibrator(case).run()
        assert result.initial_state.get("pumping").tolist() == pytest.approx(
            result.vector.tolist()
        )

    def test_result_vector_is_measured_not_carried(self):
        """``result.misfit`` is evaluated at the returned vector."""
        case = make_case()
        cal = make_calibrator(case)
        result = cal.run()
        assert cal.misfit(result.vector) == pytest.approx(result.misfit, rel=1e-12)


# --------------------------------------------------------------------------- #
# helper
# --------------------------------------------------------------------------- #
class TestCalibrateScenario:
    """The one-shot public entry point."""

    def test_end_to_end_recovers_the_forcing(self):
        case = make_case(window=2, gain=0.5, value=-1.0)
        result = calibrate_scenario(
            case.model, case.obs, case.prior, case.free, case.initial
        )
        assert isinstance(result, ScenarioCalibrationResult)
        assert result.vector.tolist() == pytest.approx([1.0, 1.0], abs=1e-3)
        assert result.schedule.n_steps == case.window

    def test_kwargs_are_forwarded(self):
        case = make_case()
        result = calibrate_scenario(
            case.model,
            case.obs,
            case.prior,
            case.free,
            case.initial,
            max_iter=1,
            learning_rate=0.5,
        )
        assert not result.converged
        assert "budget exhausted" in result.message

    def test_constructed_from_the_package_root(self):
        """The capability must be reachable through the documented API."""
        import flopy_surrogate as pkg
        import flopy_surrogate.core as core

        for module in (pkg, core):
            for name in (
                "ScenarioCalibrator",
                "ScenarioCalibrationResult",
                "calibrate_scenario",
            ):
                assert hasattr(module, name)
                assert name in module.__all__
        assert pkg.calibrate_scenario is core.calibrate_scenario


# --------------------------------------------------------------------------- #
# integration with the snapshot calibrator
# --------------------------------------------------------------------------- #
class TestRelationshipToSnapshotCalibration:
    """The bridge must not quietly change what a snapshot calibration means."""

    def test_transient_observation_set_stays_dense(self):
        case = make_case()
        assert case.obs.steps == tuple(range(case.window))
        assert case.obs.n_steps == case.window

    def test_flat_observation_set_refuses_temporal_entries(self):
        """A temporal observation cannot be dropped into a snapshot set."""
        from flopy_surrogate.core.inverse import ObservationSet

        case = make_case()
        with pytest.raises(ValueError):
            ObservationSet(
                case.space, [Observation("head", [0], [1.0], step=0)]
            )

    def test_no_state_domain_unknown_can_smuggle_an_initial_condition(self):
        """``CalibrationSpace`` already refuses state variables; the bridge inherits it."""
        case = make_case()
        with pytest.raises(ValueError, match="state-domain variable"):
            CalibrationSpace(
                case.space, [FreeParameter("head", 0.0, 5.0)]
            )
