"""Tests for inverse modelling, optimisation and uncertainty quantification.

Covers roadmap R8.4: observation sets, calibration spaces, the projected
gradient calibrator, its Jacobian and the linearised uncertainty propagation.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
import torch

from flopy_surrogate import (
    CalibrationResult,
    CalibrationSpace,
    Calibrator,
    FreeParameter,
    MultiVariableState,
    Observation,
    ObservationSet,
    PredictionUncertainty,
    calibrate,
)
from flopy_surrogate.core.inverse import _broadcast, _full_values
from flopy_surrogate.core.state import StateSpace, VariableSpec


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _space() -> StateSpace:
    """A two-variable space: a head state and a conductivity parameter."""
    return StateSpace(
        [
            VariableSpec("head", 6, shape=(2, 3)),
            VariableSpec("conductivity", 6, shape=(2, 3), domain="parameter"),
        ]
    )


def _observations(space: StateSpace | None = None) -> ObservationSet:
    space = space or _space()
    return ObservationSet(
        space,
        [
            Observation("head", [0, 3], [1.0, 2.0]),
            Observation("head", [5], [0.5], weight=2.0, name="well"),
        ],
    )


def _calibration(space: StateSpace | None = None) -> CalibrationSpace:
    return CalibrationSpace(space or _space(), [FreeParameter("conductivity", -2.0, 2.0)])


def _base(size: int = 12) -> np.ndarray:
    return np.zeros(size, dtype="float32")


class Linear(torch.nn.Module):
    """Fixed-seed linear surrogate: derivative is unambiguous."""

    def __init__(self, in_dim: int = 12, out_dim: int = 12) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class Dead(torch.nn.Module):
    """Zero weights: constant output, so the gradient is exactly zero."""

    def __init__(self, in_dim: int = 12, out_dim: int = 12) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(in_dim, out_dim)
        with torch.no_grad():
            self.lin.weight.zero_()
            self.lin.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class Explode(torch.autograd.Function):
    """Finite forward value, infinite input gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad * float("inf")


class Exploding(torch.nn.Module):
    """Loss stays finite while the input gradient becomes non-finite."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(12, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return Explode.apply(self.lin(x))


class NonTensor(torch.nn.Module):
    """``forward`` returns the wrong type."""

    def forward(self, x: torch.Tensor) -> str:  # noqa: D102
        return "nope"


class NoGrad(torch.nn.Module):
    """Forward is not differentiable with respect to its input."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(12, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.lin(x.detach())


# --------------------------------------------------------------------------- #
# Observation
# --------------------------------------------------------------------------- #
class TestObservation:
    def test_stores_fields(self):
        obs = Observation("head", [0, 2], [1.0, 2.0], weight=3.0)
        assert obs.variable == "head"
        assert obs.indices == (0, 2)
        assert obs.values.tolist() == [1.0, 2.0]
        assert obs.weight == 3.0
        assert obs.size == 2

    def test_variable_is_stripped(self):
        assert Observation("  head  ", [0], [1.0]).variable == "head"

    def test_indices_become_tuple(self):
        obs = Observation("head", np.array([0, 2], dtype=np.int64), [1.0, 2.0])
        assert isinstance(obs.indices, tuple)
        assert obs.indices == (0, 2)

    def test_values_are_float64(self):
        obs = Observation("head", [0, 2], [1.0, 2.0])
        assert obs.values.dtype == np.float64

    @pytest.mark.parametrize("variable", ["", "   ", None])
    def test_empty_variable_rejected(self, variable):
        with pytest.raises(ValueError, match="must be a non-empty string"):
            Observation(variable, [0], [1.0])

    def test_blank_name_rejected(self):
        with pytest.raises(ValueError, match="name must be a non-empty string"):
            Observation("head", [0], [1.0], name="  ")

    def test_empty_indices_rejected(self):
        with pytest.raises(ValueError, match="at least one index is required"):
            Observation("head", [], [])

    def test_negative_index_rejected(self):
        with pytest.raises(ValueError, match="indices must be non-negative"):
            Observation("head", [-1], [1.0])

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError, match="1 values for 2 indices"):
            Observation("head", [0, 1], [1.0])

    @pytest.mark.parametrize("weight", [0.0, -1.0, float("nan"), float("inf")])
    def test_bad_weight_rejected(self, weight):
        with pytest.raises(ValueError, match="weight must be a positive finite number"):
            Observation("head", [0], [1.0], weight=weight)

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_non_finite_value_rejected(self, value):
        with pytest.raises(ValueError, match="values must be finite"):
            Observation("head", [0], [value])

    def test_non_numeric_values_rejected(self):
        with pytest.raises(ValueError, match="values are not numeric"):
            Observation("head", [0], ["abc"])

    def test_empty_values_rejected(self):
        with pytest.raises(ValueError, match="expected at least one value"):
            Observation("head", [0], np.array([]))

    def test_caller_values_buffer_not_aliased(self):
        values = np.array([1.0, 2.0], dtype=np.float64)
        obs = Observation("head", [0, 2], values)
        values[0] = 999.0
        assert obs.values.tolist() == [1.0, 2.0]

    def test_caller_float32_buffer_not_aliased(self):
        values = np.array([1.0, 2.0], dtype=np.float32)
        obs = Observation("head", [0, 2], values)
        values[0] = 999.0
        assert obs.values.tolist() == [1.0, 2.0]

    def test_label_uses_name(self):
        assert Observation("head", [0], [1.0], name="well").label() == "well"

    def test_label_falls_back_to_variable_index(self):
        assert Observation("head", [0, 3], [1.0, 2.0]).label() == "head[0]"

    def test_is_frozen(self):
        obs = Observation("head", [0], [1.0])
        with pytest.raises(Exception):
            obs.variable = "other"  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# ObservationSet
# --------------------------------------------------------------------------- #
class TestObservationSet:
    def test_aggregates_observations(self):
        oset = _observations()
        assert oset.n_observations == 3
        assert oset.variables == ("head",)
        assert oset.observations[0].label() == "head[0]"

    def test_offsets_and_targets(self):
        oset = ObservationSet(_space(), [Observation("head", [0, 2], [1.0, 2.0])])
        assert oset.offsets.tolist() == [0, 2]
        assert oset.targets.tolist() == [1.0, 2.0]
        assert oset.weights.tolist() == [1.0, 1.0]

    def test_offsets_are_contiguous_across_observations(self):
        oset = _observations()
        assert oset.offsets.tolist() == [0, 3, 5]

    def test_offsets_dtype(self):
        assert _observations().offsets.dtype == np.int64

    def test_empty_set_rejected(self):
        with pytest.raises(ValueError, match="at least one observation is required"):
            ObservationSet(_space(), [])

    def test_unknown_variable_rejected(self):
        with pytest.raises(KeyError, match="unknown variable"):
            ObservationSet(_space(), [Observation("nope", [0], [1.0])])

    def test_index_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="lie outside a field of size 6"):
            ObservationSet(_space(), [Observation("head", [99], [1.0])])

    def test_non_space_rejected(self):
        with pytest.raises(TypeError, match="space must be a StateSpace"):
            ObservationSet("not a space", [Observation("head", [0], [1.0])])

    def test_residual_is_weighted_difference(self):
        oset = ObservationSet(_space(), [Observation("head", [0], [1.0], weight=2.0)])
        predicted = {"head": np.zeros(6)}
        assert oset.residual(predicted).tolist() == [-2.0]

    def test_misfit_is_half_sum_of_squares(self):
        oset = ObservationSet(_space(), [Observation("head", [0, 2], [1.0, 2.0])])
        predicted = {"head": np.zeros(6)}
        assert oset.misfit(predicted) == pytest.approx(0.5 * (1.0 + 4.0))

    def test_misfit_doubles_with_weight(self):
        zero = {"head": np.zeros(6)}
        light = ObservationSet(_space(), [Observation("head", [0, 2], [1.0, 2.0])])
        heavy = ObservationSet(
            _space(), [Observation("head", [0, 2], [1.0, 2.0], weight=2.0)]
        )
        assert heavy.misfit(zero) == pytest.approx(4.0 * light.misfit(zero))

    def test_residual_missing_variable_rejected(self):
        with pytest.raises(KeyError, match="predicted values missing for variable"):
            _observations().residual({"conductivity": np.zeros(6)})

    def test_residual_wrong_length_rejected(self):
        with pytest.raises(ValueError, match="prediction has 3 values, expected 6"):
            _observations().residual({"head": np.zeros(3)})

    def test_per_variable_keys(self):
        report = _observations().per_variable({"head": np.zeros(6)})
        assert list(report) == ["head"]
        assert sorted(report["head"]) == ["max_abs", "misfit", "n", "rmse"]

    def test_per_variable_values(self):
        oset = ObservationSet(_space(), [Observation("head", [0, 2], [1.0, 2.0])])
        report = oset.per_variable({"head": np.zeros(6)})["head"]
        assert report["n"] == 2.0
        assert report["max_abs"] == pytest.approx(2.0)
        assert report["misfit"] == pytest.approx(2.5)
        # ``rmse`` is the root *mean* square of the weighted residual, not the
        # misfit divided by n: sqrt(mean([1.0, 4.0])) == sqrt(2.5).
        assert report["rmse"] == pytest.approx(np.sqrt(2.5))

    def test_per_variable_groups_by_variable(self):
        oset = ObservationSet(
            _space(),
            [
                Observation("head", [0], [1.0]),
                Observation("conductivity", [0], [3.0], weight=1.0),
            ],
        )
        report = oset.per_variable(
            {"head": np.zeros(6), "conductivity": np.zeros(6)}
        )
        assert sorted(report) == ["conductivity", "head"]

    def test_to_dict_is_json_friendly(self):
        payload = _observations().to_dict()
        assert sorted(payload) == ["observations", "space"]
        assert json.loads(json.dumps(payload)) == payload
        assert payload["observations"][0]["indices"] == [0, 3]

    def test_caller_targets_and_weights_not_aliased(self):
        oset = _observations()
        targets, weights = oset.targets, oset.weights
        targets[0] = -1.0
        weights[0] = -1.0
        assert oset.targets[0] != -1.0
        assert oset.weights[0] != -1.0


# --------------------------------------------------------------------------- #
# FreeParameter
# --------------------------------------------------------------------------- #
class TestFreeParameter:
    def test_stores_fields(self):
        fp = FreeParameter("conductivity", 1e-6, 1e-2, initial=1e-4)
        assert fp.name == "conductivity"
        assert fp.lower.tolist() == [1e-06]
        assert fp.upper.tolist() == [0.01]
        assert fp.initial.tolist() == [0.0001]

    def test_initial_defaults_to_none(self):
        assert FreeParameter("recharge", 0.0, 1.0).initial is None

    def test_bounds_broadcast_across_field(self):
        fp = FreeParameter("k", 0.0, 1.0)
        assert fp.lower.tolist() == [0.0]

    @pytest.mark.parametrize("name", ["", "  ", None])
    def test_empty_name_rejected(self, name):
        with pytest.raises(ValueError, match="name must be a non-empty string"):
            FreeParameter(name, 0.0, 1.0)

    def test_name_is_stripped(self):
        assert FreeParameter("  k  ", 0.0, 1.0).name == "k"

    def test_lower_exceeding_upper_rejected(self):
        with pytest.raises(ValueError, match="lower bound exceeds upper bound"):
            FreeParameter("k", 1.0, 0.0)

    def test_mismatched_bound_sizes_rejected(self):
        with pytest.raises(ValueError, match="bounds have incompatible sizes"):
            FreeParameter("k", [0.0, 1.0], [2.0])

    def test_non_finite_bound_rejected(self):
        with pytest.raises(ValueError, match="must be finite"):
            FreeParameter("k", float("nan"), 1.0)

    def test_initial_outside_bounds_rejected(self):
        with pytest.raises(ValueError, match="initial value lies outside the bounds"):
            FreeParameter("k", 0.0, 1.0, initial=5.0)

    def test_initial_size_mismatch_rejected(self):
        with pytest.raises(ValueError, match="initial has 2 values, expected 1"):
            FreeParameter("k", 0.0, 1.0, initial=[0.1, 0.2])

    def test_bounds_at_the_edge_are_allowed(self):
        assert FreeParameter("k", 0.0, 1.0, initial=0.0).initial.tolist() == [0.0]
        assert FreeParameter("k", 0.0, 1.0, initial=1.0).initial.tolist() == [1.0]

    def test_is_frozen(self):
        fp = FreeParameter("k", 0.0, 1.0)
        with pytest.raises(Exception):
            fp.name = "other"  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# CalibrationSpace
# --------------------------------------------------------------------------- #
class TestCalibrationSpace:
    def test_names_and_size(self):
        cal = _calibration()
        assert cal.names == ("conductivity",)
        assert cal.size == 6
        assert cal.space is not None

    def test_free_parameters_preserved(self):
        cal = _calibration()
        assert len(cal.free) == 1
        assert cal.free[0].name == "conductivity"

    def test_multiple_unknowns_concatenate(self):
        space = StateSpace(
            [
                VariableSpec("head", 4, shape=(2, 2)),
                VariableSpec("k", 4, shape=(2, 2), domain="parameter"),
                VariableSpec("r", 2, shape=(2,), domain="parameter"),
            ]
        )
        cal = CalibrationSpace(
            space,
            [FreeParameter("k", 0.0, 1.0), FreeParameter("r", 0.0, 1.0)],
        )
        assert cal.names == ("k", "r")
        assert cal.size == 6

    def test_empty_free_set_rejected(self):
        with pytest.raises(ValueError, match="at least one free parameter"):
            CalibrationSpace(_space(), [])

    def test_non_space_rejected(self):
        with pytest.raises(TypeError, match="space must be a StateSpace"):
            CalibrationSpace("nope", [FreeParameter("conductivity", 0.0, 1.0)])

    def test_wrong_type_rejected(self):
        with pytest.raises(TypeError, match="expected FreeParameter"):
            CalibrationSpace(_space(), ["conductivity"])

    def test_duplicate_names_rejected(self):
        with pytest.raises(ValueError, match="duplicate free parameter"):
            CalibrationSpace(
                _space(),
                [FreeParameter("conductivity", 0.0, 1.0), FreeParameter("conductivity", 0.0, 1.0)],
            )

    def test_unknown_variable_rejected(self):
        with pytest.raises(KeyError, match="unknown variable 'nope'"):
            CalibrationSpace(_space(), [FreeParameter("nope", 0.0, 1.0)])

    def test_state_domain_variable_rejected(self):
        with pytest.raises(ValueError, match="is a state-domain variable"):
            CalibrationSpace(_space(), [FreeParameter("head", 0.0, 1.0)])

    def test_bounds_are_copies(self):
        cal = _calibration()
        lower, upper = cal.bounds()
        lower[0] = -99.0
        assert cal.bounds()[0][0] != -99.0

    def test_initial_vector_is_a_copy(self):
        cal = _calibration()
        initial = cal.initial_vector()
        initial[0] = 99.0
        assert cal.initial_vector()[0] != 99.0

    def test_zero_containing_box_keeps_zero_default(self):
        for lower, upper in ((-2.0, 2.0), (0.0, 10.0)):
            cal = CalibrationSpace(
                _space(), [FreeParameter("conductivity", lower, upper)]
            )
            assert cal.initial_vector().tolist() == [0.0] * 6

    @pytest.mark.parametrize("lower,upper", [(2.0, 3.0), (0.5, 0.5), (1.0, 3.0)])
    def test_default_start_is_clipped_into_a_zero_free_box(self, lower, upper):
        cal = CalibrationSpace(_space(), [FreeParameter("conductivity", lower, upper)])
        initial = cal.initial_vector()
        low, high = cal.bounds()
        assert np.all(initial >= low)
        assert np.all(initial <= high)
        assert initial[0] == pytest.approx(lower)

    def test_explicit_initial_is_never_clipped(self):
        cal = CalibrationSpace(
            _space(), [FreeParameter("conductivity", 2.0, 3.0, initial=2.5)]
        )
        assert cal.initial_vector().tolist() == [2.5] * 6

    def test_apply_places_values_at_the_parameter_span(self):
        cal = _calibration()
        packed = cal.apply(_base(), np.full(6, 0.75))
        assert packed[6:12].tolist() == [0.75] * 6
        assert packed[:6].tolist() == [0.0] * 6

    def test_apply_wrong_length_rejected(self):
        with pytest.raises(ValueError, match="expected 6 unknown values, got 5"):
            _calibration().apply(_base(), np.zeros(5))

    def test_split_returns_unknowns(self):
        cal = _calibration()
        packed = _base(12).astype(np.float64)
        packed[6:12] = np.arange(6)
        assert cal.split(packed)["conductivity"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]

    def test_split_wrong_length_rejected(self):
        """``split`` delegates its length check to :meth:`StateSpace.unpack`."""
        with pytest.raises(ValueError, match=r"unpack\(\): vector has 5 elements"):
            _calibration().split(np.zeros(5))

    def test_spans_describe_the_layout(self):
        """``spans()`` yields ``(name, free_slice, state_slice)`` triples."""
        spans = _calibration().spans()
        assert isinstance(spans, tuple)
        assert len(spans) == 1
        name, free, state = spans[0]
        assert name == "conductivity"
        assert free == slice(0, 6)
        assert state == slice(6, 12)

    def test_to_dict_is_json_friendly(self):
        payload = _calibration().to_dict()
        assert json.loads(json.dumps(payload)) == payload

    def test_apply_does_not_alias_caller_vector(self):
        cal = _calibration()
        values = np.zeros(6)
        first = cal.apply(_base(), values)
        values[0] = 9.0
        assert not np.shares_memory(first, values)
        assert first[6] == 0.0  # the returned array kept the caller's earlier value
        assert cal.apply(_base(), values)[6] == 9.0


# --------------------------------------------------------------------------- #
# Calibrator construction and misfit
# --------------------------------------------------------------------------- #
class TestCalibratorConstruction:
    def test_properties(self):
        cal = _calibration()
        solver = Calibrator(Linear(), _observations(), cal, _base())
        assert solver.calibration is cal
        assert solver.observations.n_observations == 3
        assert solver.size == 6
        assert solver.model is not None

    @pytest.mark.parametrize("learning_rate", [0.0, -1.0, float("nan"), float("inf")])
    def test_bad_learning_rate_rejected(self, learning_rate):
        with pytest.raises(
            ValueError, match="learning_rate must be a positive finite number"
        ):
            Calibrator(
                Linear(), _observations(), _calibration(), _base(), learning_rate=learning_rate
            )

    @pytest.mark.parametrize("max_iter", [0, -1])
    def test_bad_max_iter_rejected(self, max_iter):
        with pytest.raises(ValueError, match="max_iter must be >= 1"):
            Calibrator(Linear(), _observations(), _calibration(), _base(), max_iter=max_iter)

    def test_base_state_length_validated(self):
        with pytest.raises(ValueError, match="expected 12"):
            Calibrator(Linear(), _observations(), _calibration(), np.zeros(5, dtype="float32"))

    def test_misfit_wrong_length_rejected(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        with pytest.raises(ValueError, match="expected 6 unknown values, got 4"):
            solver.misfit(np.zeros(4))

    def test_misfit_is_non_negative(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        assert solver.misfit(np.zeros(6)) >= 0.0

    def test_misfit_is_reproducible(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        assert solver.misfit(np.zeros(6)) == solver.misfit(np.zeros(6))

    def test_misfit_does_not_update_parameters(self):
        model = Linear()
        before = model.lin.weight.detach().clone()
        Calibrator(model, _observations(), _calibration(), _base()).run()
        assert torch.equal(model.lin.weight.detach(), before)

    def test_keyword_only_options(self):
        with pytest.raises(TypeError):
            Calibrator(Linear(), _observations(), _calibration(), _base(), 0.1, 5)


# --------------------------------------------------------------------------- #
# Calibrator.run
# --------------------------------------------------------------------------- #
class TestCalibratorRun:
    def test_returns_calibration_result(self):
        result = Calibrator(
            Linear(), _observations(), _calibration(), _base(), max_iter=5
        ).run()
        assert isinstance(result, CalibrationResult)
        assert result.vector.shape == (6,)

    def test_misfit_is_measured_at_the_returned_vector(self):
        solver = Calibrator(
            Linear(), _observations(), _calibration(), _base(), max_iter=5
        )
        result = solver.run()
        assert result.misfit == pytest.approx(solver.misfit(result.vector), rel=1e-9)

    def test_result_never_worse_than_the_start(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        start = solver.misfit(solver.calibration.initial_vector())
        assert solver.run().misfit <= start + 1e-12

    def test_vector_stays_inside_bounds(self):
        cal = CalibrationSpace(_space(), [FreeParameter("conductivity", 0.5, 0.75)])
        result = Calibrator(Linear(), _observations(), cal, _base(), max_iter=10).run()
        lower, upper = cal.bounds()
        assert np.all(result.vector >= lower - 1e-12)
        assert np.all(result.vector <= upper + 1e-12)

    def test_out_of_box_box_starts_inside_its_bounds(self):
        cal = CalibrationSpace(_space(), [FreeParameter("conductivity", 2.0, 3.0)])
        result = Calibrator(Dead(), _observations(), cal, _base(), max_iter=3).run()
        lower, upper = cal.bounds()
        assert np.all(result.vector >= lower - 1e-12)
        assert np.all(result.vector <= upper + 1e-12)

    def test_zero_gradient_stops_at_the_best_iterate(self):
        cal = CalibrationSpace(_space(), [FreeParameter("conductivity", 2.0, 3.0)])
        result = Calibrator(Dead(), _observations(), cal, _base(), max_iter=3).run()
        assert result.message.startswith("no improving step found")
        assert result.converged is False

    def test_budget_exhausted_message(self):
        result = Calibrator(
            Linear(), _observations(), _calibration(), _base(), learning_rate=0.05, max_iter=4
        ).run()
        assert result.message == "iteration budget exhausted after 4 steps"
        assert result.converged is False

    def test_tiny_learning_rate_finds_no_improving_step(self):
        result = Calibrator(
            Linear(), _observations(), _calibration(), _base(), learning_rate=1e-12, max_iter=3
        ).run()
        assert result.message.startswith("no improving step found")

    def test_converged_message(self):
        result = Calibrator(
            Linear(), _observations(), _calibration(), _base(), max_iter=50, tol=5.0
        ).run()
        assert result.converged is True
        assert "converged after" in result.message
        assert "tol 5" in result.message

    def test_non_finite_gradient_stops_with_a_reason(self):
        result = Calibrator(
            Exploding(), _observations(), _calibration(), _base(), max_iter=3
        ).run()
        assert result.message == (
            "gradient became non-finite; stopped at the last finite iterate"
        )
        assert result.converged is False
        assert np.isfinite(result.misfit)

    def test_backtracking_counts_evaluations_not_steps(self):
        """A large step is halved, so one step can cost several evaluations."""
        result = Calibrator(
            Linear(), _observations(), _calibration(), _base(), learning_rate=50.0, max_iter=4
        ).run()
        assert result.iterations > 4

    def test_iterations_is_positive(self):
        result = Calibrator(
            Linear(), _observations(), _calibration(), _base(), max_iter=2
        ).run()
        assert result.iterations >= 1

    def test_per_variable_report_describes_the_result(self):
        result = Calibrator(
            Linear(), _observations(), _calibration(), _base(), max_iter=4
        ).run()
        assert sorted(result.per_variable) == ["head"]
        assert sorted(result.per_variable["head"]) == ["max_abs", "misfit", "n", "rmse"]

    def test_names_comes_from_the_calibration(self):
        result = Calibrator(
            Linear(), _observations(), _calibration(), _base(), max_iter=2
        ).run()
        assert result.names == ("conductivity",)

    def test_non_differentiable_forward_rejected(self):
        with pytest.raises(RuntimeError):
            Calibrator(
                NoGrad(), _observations(), _calibration(), _base(), max_iter=2
            ).run()

    def test_non_tensor_forward_rejected(self):
        with pytest.raises(TypeError, match="forward must return a tensor, got str"):
            Calibrator(
                NonTensor(), _observations(), _calibration(), _base(), max_iter=2
            ).run()

    def test_non_finite_misfit_warns_then_refuses(self, caplog):
        """An overflowed misfit is reported and then refused.

        ``run`` cannot return a :class:`CalibrationResult` whose misfit is not
        finite, so the warning is always followed by that validation error.
        An *additive* offset of ``1e20`` overflows the float32 sum of squares
        while leaving the gradient finite -- multiplying the zero base state by
        ``1e20`` stays exactly zero, so it cannot reach the branch at all.
        """

        class Huge(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                torch.manual_seed(0)
                self.lin = torch.nn.Linear(12, 12)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.lin(x) + 1e20

        with caplog.at_level("WARNING", logger="flopy_surrogate.core.inverse"):
            with pytest.raises(ValueError, match="misfit must be finite"):
                Calibrator(
                    Huge(), _observations(), _calibration(), _base(), max_iter=2
                ).run()
        assert "initial misfit is not finite" in caplog.text

    def test_does_not_update_model_parameters(self):
        model = Linear()
        before = [p.detach().clone() for p in model.parameters()]
        Calibrator(model, _observations(), _calibration(), _base(), max_iter=5).run()
        for param, snapshot in zip(model.parameters(), before):
            assert torch.equal(param.detach(), snapshot)


# --------------------------------------------------------------------------- #
# mode restoration
# --------------------------------------------------------------------------- #
class TestTrainingModeRestoration:
    @staticmethod
    def _dropout_model() -> torch.nn.Module:
        return torch.nn.Sequential(torch.nn.Linear(12, 12), torch.nn.Dropout(0.5)).train()

    @pytest.mark.parametrize("call", ["misfit", "run", "jacobian"])
    def test_training_mode_restored(self, call):
        model = self._dropout_model()
        solver = Calibrator(model, _observations(), _calibration(), _base(), max_iter=2)
        if call == "misfit":
            solver.misfit(np.zeros(6))
        elif call == "run":
            solver.run()
        else:
            solver.jacobian(np.zeros(6))
        assert model.training is True

    def test_training_mode_restored_by_propagate(self):
        model = self._dropout_model()
        solver = Calibrator(model, _observations(), _calibration(), _base(), max_iter=2)
        result = solver.run()
        solver.propagate(result)
        assert model.training is True

    def test_training_mode_restored_on_error(self):
        model = self._dropout_model()
        solver = Calibrator(model, _observations(), _calibration(), _base(), max_iter=2)
        with pytest.raises(ValueError):
            solver.misfit(np.zeros(4))
        assert model.training is True

    def test_eval_mode_is_honoured(self):
        model = self._dropout_model().eval()
        solver = Calibrator(model, _observations(), _calibration(), _base(), max_iter=2)
        solver.misfit(np.zeros(6))
        assert model.training is False


# --------------------------------------------------------------------------- #
# jacobian
# --------------------------------------------------------------------------- #
class TestCalibratorJacobian:
    def test_shape(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        assert solver.jacobian(np.zeros(6)).shape == (12, 6)

    def test_indices_select_output_rows(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        assert solver.jacobian(np.zeros(6), indices=[0, 3]).shape == (2, 6)

    def test_matches_hand_finite_differences(self):
        """Agrees with a hand-written central difference on a linear model.

        The step is deliberately large.  ``jacobian`` perturbs a float32 model,
        so at the default ``step=1e-3`` the round-off floor is about ``1.2e-5``
        (measured); a tighter tolerance would test float32 noise rather than the
        arithmetic.  The parameters stay well inside ``[-2, 2]`` so neither side
        is clipped and both schemes perturb identically.
        """
        model = Linear()
        solver = Calibrator(model, _observations(), _calibration(), _base())
        vector = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.2])
        step = 0.5
        jacobian = solver.jacobian(vector, step=step)

        def predict(packed: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                out = model(torch.tensor(packed.reshape(1, -1).astype(np.float32)))
            return out.numpy().reshape(-1).astype(np.float64)

        packed = np.asarray(_calibration().apply(_base(), vector), dtype=np.float64).reshape(-1)
        numeric = np.zeros((12, 6))
        for j in range(6):
            plus = packed.copy()
            minus = packed.copy()
            plus[6 + j] += step
            minus[6 + j] -= step
            numeric[:, j] = (predict(plus) - predict(minus)) / (2 * step)
        assert np.allclose(jacobian, numeric, atol=1e-6)

    def test_matches_a_linear_models_exact_derivative(self):
        """For ``out = W x`` the derivative w.r.t. the unknown slots is ``W[:, 6:12]``."""
        model = Linear()
        solver = Calibrator(model, _observations(), _calibration(), _base())
        vector = np.array([0.1, -0.2, 0.3, 0.05, -0.1, 0.2])
        # Exactly linear, so a large step removes float32 round-off without
        # changing the answer: measured deviation 3e-8 at step 0.5.
        exact = model.lin.weight.detach().numpy()[:, 6:12]
        assert np.allclose(solver.jacobian(vector, step=0.5), exact, atol=1e-6)

    def test_independent_of_the_point_for_a_linear_model(self):
        """A linear model has a constant derivative everywhere."""
        model = Linear()
        solver = Calibrator(model, _observations(), _calibration(), _base())
        assert np.allclose(
            solver.jacobian(np.zeros(6), step=0.5),
            solver.jacobian(np.full(6, 0.4), step=0.5),
            atol=1e-6,
        )

    def test_matches_autograd(self):
        model = Linear()
        solver = Calibrator(model, _observations(), _calibration(), _base())
        vector = np.zeros(6)
        packed = np.asarray(_calibration().apply(_base(), vector), dtype=np.float64).reshape(-1)

        x = torch.tensor(packed.reshape(1, -1).astype(np.float32), requires_grad=True)
        out = model.forward(x)[0]
        autograd = np.stack(
            [
                torch.autograd.grad(out[k], x, retain_graph=True)[0]
                .detach()
                .reshape(-1)
                .numpy()
                for k in range(12)
            ]
        )[:, 6:12]
        # Step 0.5 rather than the default: measured deviation falls from
        # 1.2e-5 (float32 round-off at 1e-3) to 3e-8.
        assert np.allclose(solver.jacobian(vector, step=0.5), autograd, atol=1e-6)

    @pytest.mark.parametrize("step", [0.0, -1.0, float("nan")])
    def test_bad_step_rejected(self, step):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        with pytest.raises(ValueError, match="step must be a positive finite number"):
            solver.jacobian(np.zeros(6), step=step)

    def test_empty_indices_rejected(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        with pytest.raises(ValueError, match="at least one output index is required"):
            solver.jacobian(np.zeros(6), indices=[])

    def test_out_of_range_index_rejected(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        with pytest.raises(ValueError, match="must lie in \\[0, 12\\)"):
            solver.jacobian(np.zeros(6), indices=[99])

    def test_wrong_vector_length_rejected(self):
        solver = Calibrator(Linear(), _observations(), _calibration(), _base())
        with pytest.raises(ValueError, match="expected 6 unknown values"):
            solver.jacobian(np.zeros(4))

    def test_non_tensor_forward_rejected(self):
        solver = Calibrator(NonTensor(), _observations(), _calibration(), _base())
        with pytest.raises(TypeError, match="forward must return a tensor"):
            solver.jacobian(np.zeros(6))

    def test_finite_differences_need_no_gradient(self):
        """Unlike :meth:`run`, ``jacobian`` works without autograd."""
        solver = Calibrator(NoGrad(), _observations(), _calibration(), _base())
        jacobian = solver.jacobian(np.zeros(6))
        assert jacobian.shape == (12, 6)
        assert np.all(np.isfinite(jacobian))

    def test_a_coarser_step_reduces_round_off(self):
        """Pins why the linear-model tests above use a large step.

        A central difference on a float32 model is dominated by round-off at a
        small step, so a coarser step moves the estimate *towards* the exact
        derivative here.  Measured: 1.2e-5 at the default 1e-3 versus 3e-8 at
        0.5.  This keeps the tolerances above honest instead of loose.
        """
        model = Linear()
        solver = Calibrator(model, _observations(), _calibration(), _base())
        exact = model.lin.weight.detach().numpy()[:, 6:12]
        fine = float(np.max(np.abs(solver.jacobian(np.zeros(6)) - exact)))
        coarse = float(
            np.max(np.abs(solver.jacobian(np.zeros(6), step=0.5) - exact))
        )
        assert fine > coarse

    def test_one_sided_difference_when_a_bound_clips_the_step(self):
        """A step clipped by a bound still reports a usable derivative.

        At the upper bound only the backward side survives, so the documented
        one-sided branch divides by the perturbation actually taken.  Measured
        deviation from the exact derivative: 1.0e-4 at step 1e-3 down to
        2.7e-7 at step 0.5, so the default step is not tight enough here.
        """
        model = Linear()
        solver = Calibrator(model, _observations(), _calibration(), _base())
        exact = model.lin.weight.detach().numpy()[:, 6:12]
        for step, tolerance in ((1e-3, 1e-3), (0.5, 1e-6)):
            jacobian = solver.jacobian(np.full(6, 2.0), step=step)
            assert np.all(np.isfinite(jacobian))
            assert np.allclose(jacobian, exact, atol=tolerance), f"step {step}"

    def test_zero_width_interval_is_fixed_at_its_value(self):
        """A parameter pinned between equal bounds has no sensitivity.

        Both sides clip to the same point only when the evaluation sits *at*
        the fixed value, which is the documented all-zero column.  Away from it
        one side survives and the one-sided branch still reports a derivative
        (measured deviation 1.4e-5), so the assertion is made at the value the
        calibrator can actually return: :meth:`initial_vector`.
        """
        model = Linear()
        cal = CalibrationSpace(_space(), [FreeParameter("conductivity", 1.0, 1.0)])
        solver = Calibrator(model, _observations(), cal, _base())
        pinned = cal.initial_vector()
        assert np.allclose(pinned, 1.0)
        jacobian = solver.jacobian(pinned, step=1e-3)
        assert jacobian.shape == (12, 6)
        assert np.all(jacobian == 0.0)


# --------------------------------------------------------------------------- #
# posterior and propagation
# --------------------------------------------------------------------------- #
class TestUncertainty:
    @staticmethod
    def _solved() -> tuple[Calibrator, CalibrationResult]:
        solver = Calibrator(
            Linear(), _observations(), _calibration(), _base(), max_iter=5
        )
        return solver, solver.run()

    def test_posterior_shape_and_symmetry(self):
        solver, result = self._solved()
        posterior = solver.estimate_posterior(result)
        assert posterior.shape == (6, 6)
        assert np.allclose(posterior, posterior.T)
        assert np.all(np.isfinite(posterior))

    def test_ridge_shrinks_the_posterior(self):
        solver, result = self._solved()
        diag = [
            float(np.diag(solver.estimate_posterior(result, ridge=r)).mean())
            for r in (1e-8, 1e-1, 1e3)
        ]
        assert diag[0] > diag[1] > diag[2]

    @pytest.mark.parametrize("ridge", [-1.0, float("nan")])
    def test_negative_ridge_rejected(self, ridge):
        solver, result = self._solved()
        with pytest.raises(ValueError, match="ridge must be a non-negative finite number"):
            solver.estimate_posterior(result, ridge=ridge)

    def test_posterior_rejects_wrong_type(self):
        solver, _ = self._solved()
        with pytest.raises(TypeError, match="must be a CalibrationResult"):
            solver.estimate_posterior("nope")

    def test_posterior_defaults_to_a_fresh_run(self):
        solver, _ = self._solved()
        assert solver.estimate_posterior().shape == (6, 6)

    def test_propagate_returns_prediction_uncertainty(self):
        solver, result = self._solved()
        uncertainty = solver.propagate(result)
        assert isinstance(uncertainty, PredictionUncertainty)

    def test_uncertainty_shapes(self):
        solver, result = self._solved()
        uncertainty = solver.propagate(result)
        assert uncertainty.mean.shape == (12,)
        assert uncertainty.std.shape == (12,)
        assert uncertainty.covariance.shape == (6, 6)
        assert uncertainty.vector.shape == (6,)

    def test_uncertainty_std_is_finite_and_non_negative(self):
        solver, result = self._solved()
        std = solver.propagate(result).std
        assert np.all(np.isfinite(std))
        assert np.all(std >= 0.0)

    def test_uncertainty_covariance_is_symmetric(self):
        solver, result = self._solved()
        covariance = solver.propagate(result).covariance
        assert np.allclose(covariance, covariance.T)

    def test_uncertainty_per_variable_keys(self):
        solver, result = self._solved()
        per_variable = solver.propagate(result).per_variable
        assert sorted(per_variable) == ["conductivity", "head"]
        for entry in per_variable.values():
            assert sorted(entry) == ["mean", "std"]
            for array in entry.values():
                assert array.shape == (6,)

    def test_uncertainty_defaults_to_a_fresh_run(self):
        solver, _ = self._solved()
        assert isinstance(solver.propagate(), PredictionUncertainty)

    def test_uncertainty_rejects_wrong_type(self):
        solver, _ = self._solved()
        with pytest.raises(TypeError, match="must be a CalibrationResult"):
            solver.propagate("nope")

    @pytest.mark.parametrize("ridge", [-1.0, float("nan")])
    def test_propagate_rejects_negative_ridge(self, ridge):
        solver, result = self._solved()
        with pytest.raises(ValueError, match="ridge must be a non-negative finite number"):
            solver.propagate(result, ridge=ridge)

    def test_uncertainty_mean_matches_a_direct_prediction(self):
        solver, result = self._solved()
        uncertainty = solver.propagate(result)
        packed = _calibration().apply(_base(), result.vector)
        with torch.no_grad():
            direct = solver.model(
                torch.tensor(packed.reshape(1, -1).astype(np.float32))
            ).numpy()
        assert np.allclose(uncertainty.mean, direct.reshape(-1), atol=1e-6)

    def test_uncertainty_serialises(self):
        solver, result = self._solved()
        payload = solver.propagate(result).to_dict()
        assert sorted(payload) == [
            "covariance",
            "mean",
            "misfit",
            "per_variable",
            "space",
            "std",
            "vector",
        ]
        assert json.loads(json.dumps(payload)) == payload

    def test_uncertainty_space_is_the_calibration(self):
        solver, result = self._solved()
        assert solver.propagate(result).space.names == ("conductivity",)


# --------------------------------------------------------------------------- #
# results and serialisation
# --------------------------------------------------------------------------- #
class TestCalibrationResult:
    @staticmethod
    def _result() -> CalibrationResult:
        return Calibrator(
            Linear(), _observations(), _calibration(), _base(), max_iter=3
        ).run()

    def test_parameters_keyed_by_variable(self):
        result = self._result()
        assert sorted(result.parameters()) == ["conductivity"]
        assert result.parameters()["conductivity"].shape == (6,)

    def test_state_returns_a_multi_variable_state(self):
        state = self._result().state(_base())
        assert isinstance(state, MultiVariableState)
        assert sorted(state.names) == ["conductivity", "head"]

    def test_state_embeds_the_base_state(self):
        base = np.arange(12, dtype="float32")
        result = self._result()
        state = result.state(base)
        # ``field`` returns the declared shape, not the flat span.
        assert state.field("head").shape == (2, 3)
        assert np.allclose(state.field("head").ravel(), base[:6])
        assert state.names == ("head", "conductivity")
        assert np.allclose(
            state.field("conductivity").ravel(),
            result.parameters()["conductivity"].reshape(-1),
        )

    def test_parameters_match_the_unknown_vector(self):
        result = self._result()
        assert np.allclose(result.parameters()["conductivity"], result.vector)

    def test_to_dict_keys(self):
        payload = self._result().to_dict()
        assert sorted(payload) == [
            "converged",
            "iterations",
            "message",
            "misfit",
            "per_variable",
            "space",
            "vector",
        ]

    def test_to_dict_is_json_friendly(self):
        payload = self._result().to_dict()
        assert json.loads(json.dumps(payload)) == payload

    def test_round_trip(self):
        result = self._result()
        space, restored = CalibrationResult.from_dict(result.to_dict())
        assert isinstance(space, CalibrationSpace)
        assert isinstance(restored, CalibrationResult)
        assert restored.names == result.names
        assert np.allclose(restored.vector, result.vector)
        assert restored.misfit == result.misfit
        assert restored.iterations == result.iterations
        assert restored.converged == result.converged
        assert restored.message == result.message

    def test_misfit_must_be_finite(self):
        with pytest.raises(ValueError, match="misfit must be finite"):
            CalibrationResult(
                space=_calibration(),
                vector=np.zeros(6),
                misfit=float("nan"),
                per_variable={},
            )

    def test_vector_length_validated(self):
        with pytest.raises(ValueError, match="vector"):
            CalibrationResult(
                space=_calibration(),
                vector=np.zeros(4),
                misfit=0.0,
                per_variable={},
            )

    def test_non_space_rejected(self):
        with pytest.raises(TypeError, match="space"):
            CalibrationResult(
                space="nope", vector=np.zeros(6), misfit=0.0, per_variable={}
            )


# --------------------------------------------------------------------------- #
# calibrate()
# --------------------------------------------------------------------------- #
class TestCalibrate:
    def test_matches_a_direct_run(self):
        args = (Linear(), _observations(), _calibration(), _base())
        direct = calibrate(*args, learning_rate=0.05, max_iter=4)
        manual = Calibrator(*args, learning_rate=0.05, max_iter=4).run()
        assert isinstance(direct, CalibrationResult)
        assert direct.misfit == manual.misfit
        assert np.allclose(direct.vector, manual.vector)

    def test_forwards_keyword_options(self):
        result = calibrate(
            Linear(), _observations(), _calibration(), _base(), max_iter=2
        )
        assert result.iterations >= 1


# --------------------------------------------------------------------------- #
# exports
# --------------------------------------------------------------------------- #
class TestExports:
    @pytest.mark.parametrize(
        "name",
        [
            "Observation",
            "ObservationSet",
            "FreeParameter",
            "CalibrationSpace",
            "CalibrationResult",
            "Calibrator",
            "PredictionUncertainty",
            "calibrate",
        ],
    )
    def test_publicly_exported(self, name, monkeypatch):
        import flopy_surrogate
        import flopy_surrogate.core as core

        assert name in flopy_surrogate.__all__
        assert name in core.__all__
        assert hasattr(flopy_surrogate, name)
        assert hasattr(core, name)
        monkeypatch.setattr(flopy_surrogate, name, None, raising=False)

    def test_top_level_and_core_are_the_same_objects(self):
        import flopy_surrogate
        import flopy_surrogate.core as core

        assert flopy_surrogate.Calibrator is core.Calibrator
        assert flopy_surrogate.calibrate is core.calibrate


# --------------------------------------------------------------------------- #
# reachable validation branches
#
# Every test here targets a branch measured as uncovered, with the error text
# copied from an observed run rather than paraphrased.
# --------------------------------------------------------------------------- #
class TestBroadcastAndFullValues:
    """``_broadcast`` and ``_full_values`` validation paths."""

    def test_broadcast_broadcasts_a_scalar(self):
        out = _broadcast(0.5, 6, "owner", "what")
        assert out.tolist() == [0.5] * 6

    def test_broadcast_keeps_an_exact_size_array(self):
        assert _broadcast(np.arange(6.0), 6, "owner", "what").tolist() == [
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0
        ]

    def test_broadcast_rejects_a_partial_field(self):
        with pytest.raises(ValueError, match="expected a scalar or 6 values, got 2"):
            _broadcast([1.0, 2.0], 6, "owner", "what")

    def test_calibration_space_reaches_the_broadcast_guard(self):
        # Equal-size bounds pass FreeParameter's own check, so the mismatch is
        # only detected once the field size is known -- by _broadcast.
        with pytest.raises(
            ValueError, match="expected a scalar or 6 values, got 2"
        ):
            CalibrationSpace(
                _space(),
                [FreeParameter("conductivity", [1.0, 2.0], [1.0, 2.0])],
            )

    def test_full_values_accepts_a_multi_variable_state(self):
        state = MultiVariableState(
            _space(), {"head": np.zeros(6), "conductivity": np.ones(6)}
        )
        values = _full_values(_space(), state)
        assert sorted(values) == ["conductivity", "head"]
        assert values["conductivity"].tolist() == [1.0] * 6

    def test_full_values_rejects_another_type(self):
        with pytest.raises(TypeError, match="expected a MultiVariableState"):
            _full_values(_space(), 5)

    def test_full_values_rejects_a_missing_variable(self):
        with pytest.raises(KeyError, match=r"expected values for variable\(s\)"):
            _full_values(_space(), {"head": np.zeros(6)})

    def test_full_values_rejects_an_unknown_variable(self):
        with pytest.raises(KeyError, match=r"unknown variable\(s\) \['x'\]"):
            _full_values(
                _space(),
                {"head": np.zeros(6), "conductivity": np.zeros(6), "x": np.zeros(6)},
            )

    def test_full_values_rejects_a_size_mismatch(self):
        with pytest.raises(ValueError, match="variable 'conductivity' has 3 values"):
            _full_values(_space(), {"head": np.zeros(6), "conductivity": np.zeros(3)})


class TestObservationSetGuards:
    def test_non_integer_indices_rejected(self):
        with pytest.raises(ValueError, match="indices are not integer-like"):
            Observation("head", ["a"], [1.0])

    def test_non_observation_entry_rejected(self):
        with pytest.raises(TypeError, match="expected Observation, got str"):
            ObservationSet(_space(), ["not an observation"])

    def test_gather_rejects_unknown_variables(self):
        observations = _observations()
        predicted = {"head": np.zeros(6), "conductivity": np.zeros(6), "bogus": np.zeros(6)}
        with pytest.raises(KeyError) as info:
            observations.misfit(predicted)
        assert "bogus" in str(info.value)

    def test_serialisation_round_trip(self):
        observations = _observations()
        rebuilt = ObservationSet.from_dict(json.loads(json.dumps(observations.to_dict())))
        assert rebuilt.n_observations == observations.n_observations
        assert rebuilt.variables == observations.variables
        assert rebuilt.targets.tolist() == observations.targets.tolist()
        assert rebuilt.weights.tolist() == observations.weights.tolist()


class TestCalibratorGuards:
    def test_observations_type_checked(self):
        with pytest.raises(TypeError, match="observations must be an ObservationSet"):
            Calibrator(Linear(), [], _calibration(), _base())

    def test_calibration_type_checked(self):
        with pytest.raises(TypeError, match="calibration must be a CalibrationSpace"):
            Calibrator(Linear(), _observations(), [], _base())

    def test_mismatched_state_spaces_rejected(self):
        other = StateSpace(
            [
                VariableSpec("head", 6, shape=(2, 3)),
                VariableSpec("conductivity", 6, shape=(2, 3), domain="parameter"),
            ]
        )
        assert other.to_dict() == _space().to_dict()
        different = StateSpace(
            [
                VariableSpec("head", 4, shape=(2, 2)),
                VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
            ]
        )
        with pytest.raises(ValueError, match="different state spaces"):
            Calibrator(
                Linear(),
                ObservationSet(different, [Observation("head", [0], [1.0])]),
                _calibration(),
                _base(8),
            )

    def test_model_without_forward_rejected(self):
        class Opaque:
            def predict(self, x):
                return np.zeros(12)

        with pytest.raises(TypeError, match="needs a differentiable forward"):
            Calibrator(Opaque(), _observations(), _calibration(), _base())

    def test_negative_tolerance_rejected(self):
        with pytest.raises(ValueError, match="tol must be a non-negative finite"):
            Calibrator(Linear(), _observations(), _calibration(), _base(), tol=-1.0)

    def test_free_span_before_the_end_keeps_the_trailing_state(self):
        # Only a parameter-domain variable can be unknown, so the trailing-slice
        # path needs a space whose first variable is the free one.
        space = StateSpace(
            [
                VariableSpec("conductivity", 6, shape=(2, 3), domain="parameter"),
                VariableSpec("recharge", 6, shape=(2, 3), domain="parameter"),
            ]
        )
        calibration = CalibrationSpace(space, [FreeParameter("conductivity", -2.0, 2.0)])
        assert calibration.spans() == (("conductivity", slice(0, 6), slice(0, 6)),)
        observations = ObservationSet(space, [Observation("conductivity", [0, 3], [1.0, 2.0])])
        result = Calibrator(Linear(), observations, calibration, _base()).run()
        assert result.space.size == 6
        assert result.iterations >= 1

    def test_non_differentiable_forward_reported(self):
        """A forward whose output is disconnected from its input is refused.

        ``NoGrad`` detaches its input, so autograd raises first and the module's
        own guard never runs.  A model whose output does require a gradient but
        ignores its input -- here a learnable parameter -- is the case the guard
        exists for: ``backward()`` succeeds and ``values.grad`` stays ``None``.
        """

        class Disconnected(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(12))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.bias.reshape(1, -1) + 0.0 * x.sum(dim=1, keepdim=True).detach()

        with pytest.raises(RuntimeError, match="not differentiable"):
            Calibrator(Disconnected(), _observations(), _calibration(), _base()).run()

    def test_detached_forward_raises_from_autograd(self):
        """A fully detached forward fails earlier, inside autograd."""
        with pytest.raises(RuntimeError, match="does not require grad"):
            Calibrator(NoGrad(), _observations(), _calibration(), _base()).run()


class TestJacobianBounds:
    def test_one_sided_slope_at_a_lower_bound(self):
        """A parameter pinned at its lower bound has only one side to difference."""
        calibration = CalibrationSpace(_space(), [FreeParameter("conductivity", 0.0, 5.0)])
        jacobian = Calibrator(Linear(), _observations(), calibration, _base()).jacobian(
            np.zeros(6)
        )
        # Sensitivities are d(whole predicted state) / d(unknown), so the row
        # count is the state width, not the unknown count.
        assert jacobian.shape == (12, 6)
        assert np.all(np.isfinite(jacobian))


class TestPredictionUncertaintyGuards:
    def _valid(self, **overrides):
        calibration = _calibration()
        size = calibration.size
        kwargs = {
            "space": calibration,
            "vector": np.zeros(size),
            "misfit": 0.5,
            "mean": np.arange(size, dtype=float),
            "std": np.ones(size),
            "covariance": np.eye(size),
            "per_variable": {"head": {"mean": np.zeros(6), "std": np.ones(6)}},
        }
        kwargs.update(overrides)
        return PredictionUncertainty(**kwargs)

    def test_space_type_checked(self):
        with pytest.raises(TypeError, match="space must be a CalibrationSpace"):
            self._valid(space="not a calibration")

    def test_vector_length_checked(self):
        with pytest.raises(ValueError, match="vector has 3 values"):
            self._valid(vector=np.zeros(3))

    def test_mean_std_shape_checked(self):
        with pytest.raises(ValueError, match="mean and std have different shapes"):
            self._valid(std=np.ones(3))

    def test_covariance_shape_checked(self):
        with pytest.raises(ValueError, match="covariance has shape"):
            self._valid(covariance=np.eye(3))

    def test_negative_std_rejected(self):
        with pytest.raises(ValueError, match="std must be non-negative"):
            self._valid(std=-np.ones(6))

    def test_serialisation_round_trip(self):
        uncertainty = self._valid()
        space, rebuilt = PredictionUncertainty.from_dict(
            json.loads(json.dumps(uncertainty.to_dict()))
        )
        assert isinstance(space, CalibrationSpace)
        assert space.size == uncertainty.space.size
        assert rebuilt.mean.tolist() == uncertainty.mean.tolist()
        assert rebuilt.std.tolist() == uncertainty.std.tolist()
        assert rebuilt.misfit == pytest.approx(uncertainty.misfit)
        assert rebuilt.per_variable["head"]["std"].shape == (6,)


# --------------------------------------------------------------------------- #
# observation confidence must reach the parameter covariance
#
# The calibrator minimises ``0.5 * sum(weighted residual ** 2)``, so the
# Gauss-Newton Hessian of that objective is ``diag(w)^T J^T J diag(w)``.
# The ridge is *relative* to ``max(diag(H))``, so it is invariant under a
# uniform scaling of ``H`` and cannot mask a missing weight.
#
# Every case here is linearised at an explicitly constructed result, so the
# weight is the only thing that differs: running the optimiser would move the
# vector as well, because the gradient depends on the weight too.
# --------------------------------------------------------------------------- #
class TestWeightedHessian:
    """A weight of *w* must shrink the posterior variance by *w* squared."""

    @staticmethod
    def _single(weight: float, model: Any = None) -> tuple[Calibrator, CalibrationResult]:
        """Solver plus a fixed calibration point, with no optimisation."""
        observations = ObservationSet(
            _space(), [Observation("head", [0], [2.5], weight=weight, name="o")]
        )
        calibration = _calibration()
        solver = Calibrator(model or Linear(), observations, calibration, _base())
        return solver, CalibrationResult(calibration, np.zeros(6), 0.0, {})

    def test_posterior_variance_scales_with_inverse_weight_squared(self) -> None:
        variance = {
            weight: self._single(weight)[0].estimate_posterior(self._single(weight)[1])[0, 0]
            for weight in (1.0, 2.0, 4.0)
        }
        assert variance[1.0] / variance[2.0] == pytest.approx(4.0, rel=1e-6)
        assert variance[1.0] / variance[4.0] == pytest.approx(16.0, rel=1e-6)

    def test_prediction_spread_scales_with_inverse_weight(self) -> None:
        """Prediction spread follows the parameter variance, so it scales as 1/w."""
        spread = {
            weight: self._single(weight)[0].propagate(self._single(weight)[1]).std[0]
            for weight in (1.0, 2.0, 4.0)
        }
        assert spread[1.0] / spread[2.0] == pytest.approx(2.0, rel=1e-6)
        assert spread[1.0] / spread[4.0] == pytest.approx(4.0, rel=1e-6)

    def test_each_weight_lands_on_its_own_observation(self) -> None:
        """Two unknowns with unequal gains: swapping weights must flip the order.

        Head cell 0 sees the first unknown with gain 3 and cell 1 with gain 1.
        Weights ``(1, 4)`` give variances ``1/9`` and ``1/16``, so the *second*
        unknown is the tighter one; swapped weights ``(4, 1)`` give ``1/36`` and
        ``1``, reversing the order.  An unweighted or misaligned Hessian cannot
        produce both results.
        """

        class TwoChannels(torch.nn.Module):
            """Head cell 0 has gain 3 on unknown 0; cell 1 has gain 1 on unknown 1."""

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                k = x[:, 6:]
                head = torch.cat([3.0 * k[:, :1], 1.0 * k[:, 1:2], k[:, 2:]], dim=1)
                return torch.cat([head, k], dim=1)

        def covariance(weight_a: float, weight_b: float) -> np.ndarray:
            observations = ObservationSet(
                _space(),
                [
                    Observation("head", [0], [0.0], weight=weight_a, name="a"),
                    Observation("head", [1], [0.0], weight=weight_b, name="b"),
                ],
            )
            calibration = _calibration()
            solver = Calibrator(TwoChannels(), observations, calibration, _base())
            return solver.estimate_posterior(CalibrationResult(calibration, np.zeros(6), 0.0, {}))

        correct = covariance(1.0, 4.0)
        assert correct[0, 0] == pytest.approx(1.0 / 9.0, rel=1e-4)
        assert correct[1, 1] == pytest.approx(1.0 / 16.0, rel=1e-4)
        assert correct[1, 1] < correct[0, 0]

        swapped = covariance(4.0, 1.0)
        assert swapped[0, 0] < swapped[1, 1]
