"""Tests for physical consistency checks and scientific validation evidence.

Covers roadmap R8.5: declared budget closure, per-variable accuracy judged
against a caller-stated tolerance, and the consistency of a quoted prediction
spread against the error actually made.

The module's contract is that it measures and never invents a threshold, so
these tests assert the measured quantities and the guard behaviour rather than
a verdict chosen to look good.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from flopy_surrogate import (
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
from flopy_surrogate.core.consistency import _finite, _json_number
from flopy_surrogate.core.state import StateSpace, VariableSpec


# --------------------------------------------------------------------------- #
# verdict vocabulary
# --------------------------------------------------------------------------- #
class TestVerdictVocabulary:
    """The three verdicts are the whole reporting contract."""

    def test_verdicts_tuple_contents(self) -> None:
        assert VERDICTS == (CHECK_PASSED, CHECK_FAILED, CHECK_UNASSESSED)

    def test_verdict_strings_are_distinct(self) -> None:
        assert len(set(VERDICTS)) == 3

    @pytest.mark.parametrize("cls", [BudgetReport, AccuracyReport, SpreadConsistency])
    def test_unknown_verdict_rejected(self, cls) -> None:
        """A report must not be able to carry a verdict outside the vocabulary."""
        if cls is BudgetReport:
            kwargs = {
                "residual": [0.0],
                "relative_residual": [0.0],
                "worst": 0.0,
                "tolerance": 1e-6,
                "verdict": "maybe",
                "message": "",
            }
        elif cls is AccuracyReport:
            kwargs = {"verdict": "maybe"}
        else:
            kwargs = {
                "z": [0.0],
                "mean_z": 0.0,
                "max_z": 0.0,
                "share_exceeding": 0.0,
                "tolerance": 1.0,
                "verdict": "maybe",
                "message": "",
            }
        with pytest.raises(ValueError, match="unknown verdict"):
            cls(**kwargs)


# --------------------------------------------------------------------------- #
# internal helpers
# --------------------------------------------------------------------------- #
class TestFiniteHelper:
    def test_converts_and_flattens(self) -> None:
        out = _finite([[1.0, 2.0], [3.0, 4.0]], "values")
        assert out.dtype == np.float64
        assert out.tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_non_numeric_raises_and_names_the_argument(self) -> None:
        with pytest.raises(ValueError, match="inflow must be an array of numbers"):
            _finite(["a", "b"], "inflow")

    def test_nan_rejected(self) -> None:
        with pytest.raises(ValueError, match="only finite values"):
            _finite([1.0, np.nan], "values")

    def test_inf_rejected(self) -> None:
        with pytest.raises(ValueError, match="only finite values"):
            _finite([1.0, np.inf], "values")


class TestJsonNumber:
    """Strict-JSON contract: an undefined measurement serialises as null."""

    def test_finite_passes_through(self) -> None:
        assert _json_number(2.5) == 2.5

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_becomes_none(self, value: float) -> None:
        """json.dumps rejects the bare NaN/Infinity tokens under allow_nan=False."""
        assert _json_number(value) is None
        assert json.dumps({"v": _json_number(value)}, allow_nan=False) == '{"v": null}'


# --------------------------------------------------------------------------- #
# check_budget_closure
# --------------------------------------------------------------------------- #
class TestBudgetClosure:
    def test_exact_balance_passes_with_zero_residual(self) -> None:
        report = check_budget_closure(
            inflow=[10.0, 20.0], outflow=[4.0, 12.0], accumulation=[6.0, 8.0]
        )
        assert report.verdict == CHECK_PASSED
        assert report.residual.tolist() == [0.0, 0.0]
        assert report.relative_residual.tolist() == [0.0, 0.0]
        assert report.worst == 0.0
        assert report.n_steps == 2
        assert report.n_violations == 0

    def test_residual_is_inflow_minus_outflow_minus_accumulation(self) -> None:
        """The residual follows the declared identity, not a hidden sign convention."""
        report = check_budget_closure(
            inflow=[10.0], outflow=[3.0], accumulation=[5.0], tolerance=10.0
        )
        assert report.residual.tolist() == pytest.approx([2.0])

    def test_violation_fails_and_counts(self) -> None:
        report = check_budget_closure(
            inflow=[10.0, 20.0], outflow=[4.0, 12.0], accumulation=[6.0, 7.0]
        )
        assert report.verdict == CHECK_FAILED
        assert report.n_violations == 1
        assert report.relative_residual[1] == pytest.approx(0.05)
        assert report.worst == pytest.approx(0.05)

    def test_zero_budget_is_unassessed_not_passed(self) -> None:
        """An empty balance carries no evidence; it must not read as conserved."""
        report = check_budget_closure(inflow=[0.0], outflow=[0.0], accumulation=[0.0])
        assert report.verdict == CHECK_UNASSESSED
        assert np.isnan(report.worst)
        assert report.n_violations == 0

    def test_zero_budget_serialises_worst_as_null(self) -> None:
        """Regression: a bare NaN token used to break allow_nan=False."""
        report = check_budget_closure(inflow=[0.0], outflow=[0.0], accumulation=[0.0])
        payload = json.dumps(report.to_dict(), allow_nan=False)
        assert '"worst": null' in payload
        assert np.isnan(report.worst), "the attribute stays undefined"

    def test_custom_scale_changes_the_relative_measure(self) -> None:
        """A caller-supplied reference is used instead of the per-step maximum."""
        default = check_budget_closure(inflow=[100.0], outflow=[0.0], accumulation=[0.0])
        scaled = check_budget_closure(
            inflow=[100.0], outflow=[0.0], accumulation=[0.0], scale=[1.0]
        )
        assert default.worst == pytest.approx(1.0)
        assert scaled.worst == pytest.approx(100.0)

    def test_scale_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="scale has 1 entries"):
            check_budget_closure([1.0, 2.0], [0.0, 0.0], [1.0, 2.0], scale=[1.0])

    def test_length_mismatch_between_series_raises(self) -> None:
        with pytest.raises(ValueError, match="must have the same length"):
            check_budget_closure([1.0, 2.0], [1.0], [1.0])

    def test_empty_series_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one step"):
            check_budget_closure([], [], [])

    @pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf")])
    def test_bad_tolerance_raises(self, tolerance: float) -> None:
        with pytest.raises(ValueError, match="finite non-negative"):
            check_budget_closure([1.0], [0.0], [1.0], tolerance=tolerance)

    def test_non_finite_entry_raises(self) -> None:
        with pytest.raises(ValueError, match="only finite values"):
            check_budget_closure([1.0, np.nan], [0.0, 0.0], [1.0, 0.0])

    def test_message_carries_the_measured_numbers(self) -> None:
        report = check_budget_closure(
            inflow=[10.0], outflow=[4.0], accumulation=[5.0], tolerance=1e-6
        )
        assert report.message.startswith(CHECK_FAILED)
        assert "worst relative residual 0.1" in report.message

    def test_report_rejects_disagreeing_array_lengths(self) -> None:
        with pytest.raises(ValueError, match="disagree in length"):
            BudgetReport(
                residual=[0.0],
                relative_residual=[0.0, 0.0],
                worst=0.0,
                tolerance=1e-6,
                verdict=CHECK_PASSED,
                message="",
            )

    def test_arrays_are_flattened_float64(self) -> None:
        report = check_budget_closure([[10.0]], [[4.0]], [[6.0]])
        assert report.residual.dtype == np.float64
        assert report.residual.shape == (1,)


class TestBudgetReportDict:
    def test_keys_and_json_roundtrip(self) -> None:
        report = check_budget_closure(inflow=[10.0], outflow=[4.0], accumulation=[6.0])
        loaded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        assert loaded["verdict"] == CHECK_PASSED
        assert loaded["n_steps"] == 1
        assert loaded["worst"] == 0.0


def test_budget_report_repr() -> None:
    report = check_budget_closure(inflow=[10.0], outflow=[4.0], accumulation=[6.0])
    assert "BudgetReport" in repr(report)
    assert CHECK_PASSED in repr(report)


# --------------------------------------------------------------------------- #
# check_accuracy
# --------------------------------------------------------------------------- #
class TestCheckAccuracy:
    def test_identical_prediction_is_perfect(self) -> None:
        target = {"head": np.array([1.0, 2.0, 3.0], dtype="float32")}
        report = check_accuracy(target, target, tolerance={"head": 0.1})
        assert report.verdict == CHECK_PASSED
        assert report.metrics["head"]["rmse"] == 0.0
        assert report.metrics["head"]["mae"] == 0.0
        assert report.metrics["head"]["max_abs"] == 0.0
        assert report.metrics["head"]["nse"] == pytest.approx(1.0)

    def test_metric_keys_come_from_per_variable_metrics(self) -> None:
        values = {"head": np.array([1.0, 2.0], dtype="float32")}
        report = check_accuracy(values, values)
        assert set(report.metrics) == {"head"}
        assert set(report.metrics["head"]) == {"mae", "rmse", "max_abs", "nse"}

    def test_no_tolerance_measures_without_judging(self) -> None:
        values = {"head": np.array([1.0, 2.0], dtype="float32")}
        report = check_accuracy(values, values)
        assert report.verdict == CHECK_UNASSESSED
        assert report.tolerances == {}
        assert report.verdicts == {"head": CHECK_UNASSESSED}
        assert "not judged" in report.message

    def test_scalar_tolerance_applies_to_every_variable(self) -> None:
        """Regression: an unexpanded scalar used to judge nothing, silently."""
        values = {
            "head": np.array([1.0, 2.0], dtype="float32"),
            "conc": np.array([4.0, 5.0], dtype="float32"),
        }
        report = check_accuracy(values, values, tolerance=0.5)
        assert report.tolerances == {"head": 0.5, "conc": 0.5}
        assert report.verdicts == {"head": CHECK_PASSED, "conc": CHECK_PASSED}
        assert report.verdict == CHECK_PASSED

    def test_scalar_tolerance_can_fail(self) -> None:
        """The failing scalar branch is proven, not presumed."""
        predictions = {"head": np.array([10.0, 10.0], dtype="float32")}
        targets = {"head": np.array([1.0, 2.0], dtype="float32")}
        report = check_accuracy(predictions, targets, tolerance=0.1)
        assert report.verdicts == {"head": CHECK_FAILED}
        assert report.verdict == CHECK_FAILED

    def test_failure_dominates_over_pass(self) -> None:
        predictions = {
            "head": np.array([1.0, 2.0], dtype="float32"),
            "conc": np.array([10.0, 10.0], dtype="float32"),
        }
        targets = {
            "head": np.array([1.0, 2.0], dtype="float32"),
            "conc": np.array([1.0, 1.0], dtype="float32"),
        }
        report = check_accuracy(
            predictions, targets, tolerance={"head": 0.1, "conc": 0.1}
        )
        assert report.verdicts["head"] == CHECK_PASSED
        assert report.verdicts["conc"] == CHECK_FAILED
        assert report.verdict == CHECK_FAILED

    def test_partial_tolerance_leaves_the_rest_unassessed(self) -> None:
        values = {
            "head": np.array([1.0, 2.0], dtype="float32"),
            "conc": np.array([4.0, 5.0], dtype="float32"),
        }
        report = check_accuracy(values, values, tolerance={"head": 0.1})
        assert report.verdicts["head"] == CHECK_PASSED
        assert report.verdicts["conc"] == CHECK_UNASSESSED
        assert report.verdict == CHECK_PASSED

    def test_unknown_tolerance_variable_raises(self) -> None:
        values = {"head": np.array([1.0], dtype="float32")}
        with pytest.raises(ValueError, match=r"tolerance names variable\(s\) \['zzz'\]"):
            check_accuracy(values, values, tolerance={"zzz": 1.0})

    @pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
    def test_bad_tolerance_raises(self, bad: float) -> None:
        values = {"head": np.array([1.0], dtype="float32")}
        with pytest.raises(ValueError, match="finite non-negative"):
            check_accuracy(values, values, tolerance=bad)

    @pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
    def test_bad_mapping_tolerance_raises(self, bad: float) -> None:
        """The per-variable guard is proven, not just the scalar one.

        Both branches share the words ``finite non-negative``, so the match
        names the variable: that is what distinguishes the mapping branch
        raising from the scalar branch happening to raise.
        """
        values = {"head": np.array([1.0], dtype="float32")}
        with pytest.raises(ValueError, match=r"tolerance for 'head'"):
            check_accuracy(values, values, tolerance={"head": bad})

    def test_packed_vectors_are_unpacked_with_space(self) -> None:
        """A packed state is judged per component and under its own key.

        ``per_variable_metrics`` merges the unpacked components *alongside*
        the caller's original key, so the packed vector keeps an entry of its
        own.  That is R8.1 behaviour this check inherits unchanged.
        """
        space = StateSpace(
            [
                VariableSpec("head", 2, shape=(2,)),
                VariableSpec("conductivity", 2, shape=(2,), domain="parameter"),
            ]
        )
        packed = {"packed": np.array([1.0, 2.0, 3.0, 4.0], dtype="float32")}
        report = check_accuracy(packed, packed, tolerance=0.0, space=space)
        assert set(report.metrics) == {"head", "conductivity", "packed"}
        assert report.metrics["head"]["rmse"] == 0.0
        assert report.metrics["conductivity"]["rmse"] == 0.0
        # the scalar bound was expanded over the full key set
        assert report.tolerances == {
            "head": 0.0,
            "conductivity": 0.0,
            "packed": 0.0,
        }
        assert report.verdict == CHECK_PASSED

    def test_mismatched_variable_set_raises(self) -> None:
        predictions = {"head": np.array([1.0], dtype="float32")}
        targets = {"conc": np.array([1.0], dtype="float32")}
        with pytest.raises(Exception):
            check_accuracy(predictions, targets)

    def test_message_reports_the_judged_count(self) -> None:
        values = {"head": np.array([1.0, 2.0], dtype="float32")}
        report = check_accuracy(values, values, tolerance=0.1)
        assert "judged 1 of 1" in report.message
        assert "largest rmse" in report.message

    def test_constant_target_nse_is_undefined_but_serialises(self) -> None:
        """Regression: nse=nan from a constant target used to break strict JSON."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = check_accuracy(
                {"head": np.array([1.0, 2.0, 3.0], dtype="float32")},
                {"head": np.array([2.0, 2.0, 2.0], dtype="float32")},
            )
        assert np.isnan(report.metrics["head"]["nse"])
        assert report.to_dict()["metrics"]["head"]["nse"] is None
        assert '"nse": null' in json.dumps(report.to_dict(), allow_nan=False)


class TestAccuracyReportDict:
    def test_json_roundtrip(self) -> None:
        values = {"head": np.array([1.0, 2.0], dtype="float32")}
        report = check_accuracy(values, values, tolerance=0.1)
        loaded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        assert loaded["tolerances"] == {"head": 0.1}
        assert loaded["verdicts"] == {"head": CHECK_PASSED}
        assert loaded["verdict"] == CHECK_PASSED

    def test_default_report_is_empty_and_unassessed(self) -> None:
        report = AccuracyReport()
        assert report.metrics == {}
        assert report.verdict == CHECK_UNASSESSED
        loaded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        assert loaded["verdict"] == CHECK_UNASSESSED


def test_accuracy_report_repr() -> None:
    values = {"head": np.array([1.0], dtype="float32")}
    assert "AccuracyReport" in repr(check_accuracy(values, values))


# --------------------------------------------------------------------------- #
# check_error_vs_spread
# --------------------------------------------------------------------------- #
class TestErrorVsSpread:
    def test_honest_spread_passes(self) -> None:
        actual = np.array([1.0, 2.0])
        report = check_error_vs_spread(
            actual, np.array([1.2, 2.0]), np.array([1.0, 0.1])
        )
        assert report.verdict == CHECK_PASSED
        assert report.mean_z == pytest.approx(0.1)
        assert report.max_z == pytest.approx(0.2)
        assert report.share_exceeding == 0.0

    def test_overconfident_spread_fails(self) -> None:
        actual = np.array([1.0, 2.0])
        report = check_error_vs_spread(
            actual, np.array([5.0, 2.0]), np.array([1.0, 0.1])
        )
        assert report.verdict == CHECK_FAILED
        assert report.z.tolist() == pytest.approx([4.0, 0.0])
        assert report.max_z == pytest.approx(4.0)
        assert report.mean_z == pytest.approx(2.0)
        assert report.share_exceeding == pytest.approx(0.5)

    def test_z_is_absolute_error_over_spread(self) -> None:
        report = check_error_vs_spread(
            np.array([1.0]), np.array([3.0]), np.array([2.0]), tolerance=5.0
        )
        assert report.z.tolist() == pytest.approx([1.0])
        assert report.verdict == CHECK_PASSED

    def test_exact_zero_error_is_finite(self) -> None:
        report = check_error_vs_spread(
            np.array([1.0]), np.array([1.0]), np.array([0.5])
        )
        assert report.z.tolist() == [0.0]
        assert report.share_exceeding == 0.0
        assert report.verdict == CHECK_PASSED

    def test_two_dimensional_inputs_flatten(self) -> None:
        actual = np.array([[1.0, 2.0], [3.0, 4.0]])
        report = check_error_vs_spread(actual, actual + 0.1, np.full((2, 2), 0.5))
        assert report.z.shape == (4,)
        assert report.mean_z == pytest.approx(0.2)
        assert report.verdict == CHECK_PASSED

    def test_a_stated_tolerance_can_accept_a_larger_error(self) -> None:
        report = check_error_vs_spread(
            np.array([1.0, 2.0]),
            np.array([5.0, 2.0]),
            np.array([1.0, 0.1]),
            tolerance=3.0,
        )
        assert report.tolerance == 3.0
        assert report.verdict == CHECK_PASSED

    def test_zero_spread_rejected(self) -> None:
        """A zero spread is not a claim this check can score."""
        with pytest.raises(ValueError, match="strictly positive"):
            check_error_vs_spread(np.array([1.0]), np.array([1.0]), np.array([0.0]))

    def test_negative_spread_rejected(self) -> None:
        with pytest.raises(ValueError, match="strictly positive"):
            check_error_vs_spread(np.array([1.0]), np.array([1.0]), np.array([-1.0]))

    def test_shape_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="shape mismatch"):
            check_error_vs_spread(
                np.array([1.0, 2.0]), np.array([1.0]), np.array([1.0, 1.0])
            )

    def test_empty_inputs_rejected(self) -> None:
        with pytest.raises(ValueError, match="nothing to compare"):
            check_error_vs_spread(np.array([]), np.array([]), np.array([]))

    @pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf")])
    def test_bad_tolerance_rejected(self, tolerance: float) -> None:
        with pytest.raises(ValueError, match="finite non-negative"):
            check_error_vs_spread(
                np.array([1.0]), np.array([1.0]), np.array([1.0]), tolerance=tolerance
            )

    def test_non_finite_inputs_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be finite"):
            check_error_vs_spread(
                np.array([1.0]), np.array([np.nan]), np.array([1.0])
            )
        with pytest.raises(ValueError, match="spread must be finite"):
            check_error_vs_spread(
                np.array([1.0]), np.array([1.0]), np.array([np.inf])
            )

    def test_message_reports_the_share_exceeding(self) -> None:
        report = check_error_vs_spread(
            np.array([1.0, 2.0]), np.array([5.0, 2.0]), np.array([1.0, 0.1])
        )
        assert report.message.startswith(CHECK_FAILED)
        assert "50.0%" in report.message


class TestSpreadConsistencyDict:
    def test_json_roundtrip(self) -> None:
        report = check_error_vs_spread(
            np.array([1.0]), np.array([1.2]), np.array([1.0])
        )
        loaded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        assert loaded["n_elements"] == 1
        assert loaded["z"] == pytest.approx([0.2])
        assert loaded["verdict"] == CHECK_PASSED


def test_spread_consistency_repr() -> None:
    report = check_error_vs_spread(
        np.array([1.0]), np.array([1.2]), np.array([1.0])
    )
    assert "SpreadConsistency" in repr(report)


# --------------------------------------------------------------------------- #
# ConsistencyReport
# --------------------------------------------------------------------------- #
class TestConsistencyReport:
    def test_empty_report_is_not_ok(self) -> None:
        """Absence of evidence must not read as evidence of consistency."""
        report = ConsistencyReport()
        assert report.verdicts == {}
        assert report.ok is False

    def test_only_run_checks_appear_in_verdicts(self) -> None:
        report = ConsistencyReport(closure=check_budget_closure([10.0], [4.0], [6.0]))
        assert list(report.verdicts) == ["closure"]
        assert report.ok is True

    def test_one_failure_makes_the_report_not_ok(self) -> None:
        report = ConsistencyReport(
            closure=check_budget_closure([10.0], [4.0], [7.0]),
            spread=check_error_vs_spread(
                np.array([1.0]), np.array([1.1]), np.array([1.0])
            ),
        )
        assert report.verdicts["closure"] == CHECK_FAILED
        assert report.verdicts["spread"] == CHECK_PASSED
        assert report.ok is False

    def test_all_three_checks_together(self) -> None:
        values = {"head": np.array([1.0, 2.0], dtype="float32")}
        report = ConsistencyReport(
            accuracy=check_accuracy(values, values, tolerance=0.1),
            closure=check_budget_closure(
                [10.0, 20.0], [4.0, 12.0], [6.0, 8.0]
            ),
            spread=check_error_vs_spread(
                np.array([1.0, 2.0]),
                np.array([1.05, 2.1]),
                np.array([0.1, 0.1]),
            ),
        )
        assert set(report.verdicts) == {"accuracy", "closure", "spread"}
        assert report.ok is True

    def test_to_dict_keys_and_strict_json(self) -> None:
        report = ConsistencyReport(closure=check_budget_closure([0.0], [0.0], [0.0]))
        loaded = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        assert list(loaded["checks"]) == ["closure"]
        assert loaded["verdicts"] == {"closure": CHECK_UNASSESSED}
        assert loaded["ok"] is False

    def test_to_dict_omits_checks_that_were_not_run(self) -> None:
        payload = ConsistencyReport().to_dict()
        assert payload["checks"] == {}
        assert payload["verdicts"] == {}

    def test_an_unassessed_check_blocks_a_clean_claim(self) -> None:
        values = {"head": np.array([1.0], dtype="float32")}
        report = ConsistencyReport(
            closure=check_budget_closure([10.0], [4.0], [6.0]),
            accuracy=check_accuracy(values, values),
        )
        assert report.verdicts["closure"] == CHECK_PASSED
        assert report.verdicts["accuracy"] == CHECK_UNASSESSED
        assert report.ok is False


def test_consistency_report_repr() -> None:
    assert "ConsistencyReport" in repr(ConsistencyReport())
