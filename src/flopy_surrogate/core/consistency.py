"""Physical consistency checks and evidence reporting (roadmap R8.5).

This module supplies the *evidence* the roadmap asks for: measured quantities
plus a verdict against a criterion the **caller** states.  It never invents a
threshold and never claims a balance it cannot measure.

What this module deliberately does **not** do
---------------------------------------------
It contains no Darcy, storage or flux computation and it does not parse
MODFLOW 6 budget files.  The conservation law checked here is the accounting
identity ``inflow - outflow = accumulation``; the numbers must come from the
caller, which is what an MF6 ``.bud`` file provides per stress period.  A
surrogate that predicts a state can be *checked* for consistency, but the
consistency of a state this package never decomposed into fluxes cannot be
invented.

Checks
------
:func:`check_budget_closure`
    Closure of a declared water (or mass, or energy) balance, per step.
:func:`check_accuracy`
    :func:`~flopy_surrogate.core.multivariate.per_variable_metrics` judged
    against a caller-supplied per-variable tolerance.
:func:`check_error_vs_spread`
    Whether a predicted spread is consistent with the error actually made.

:class:`ConsistencyReport` aggregates any subset into one JSON-friendly
artefact that can be attached to a benchmark.

Out-of-distribution detection is **not** reimplemented here:
:func:`~flopy_surrogate.core.scenario.classify_regime` and
:class:`~flopy_surrogate.core.scenario.TrainingEnvelope` already own that
question, and :class:`~flopy_surrogate.core.inverse.PredictionUncertainty`
owns the spread.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from flopy_surrogate.core.multivariate import per_variable_metrics
from flopy_surrogate.core.state import StateSpace

logger = logging.getLogger(__name__)

_EPS = 1e-12

#: The check ran and its measured evidence met the caller's criterion.
CHECK_PASSED = "passed"
#: The check ran and its measured evidence did not meet the criterion.
CHECK_FAILED = "failed"
#: The check produced no evidence, so it says nothing either way.
CHECK_UNASSESSED = "unassessed"

#: Every verdict a check in this module can return.
VERDICTS = (CHECK_PASSED, CHECK_FAILED, CHECK_UNASSESSED)


def _finite(values: Any, name: str) -> np.ndarray:
    """Return *values* as a finite ``float64`` flat array.

    Raises
    ------
    ValueError
        If *values* is not convertible or holds a non-finite entry.
    """
    try:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an array of numbers: {exc}") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _summarise(verdict: str, detail: str) -> str:
    return f"{verdict}: {detail}"


def _json_number(value: Any) -> float | None:
    """Return *value* as a float, or ``None`` when it is not finite.

    ``json.dumps`` rejects the bare ``NaN`` and ``Infinity`` tokens under
    ``allow_nan=False``, so an undefined measurement serialises as JSON
    ``null`` instead of breaking a benchmark artefact.  ``nan`` is kept on the
    attribute: an undefined measurement is genuinely undefined, and a numeric
    stand-in such as ``0.0`` would read as a perfect result.
    """
    number = float(value)
    return number if bool(np.isfinite(number)) else None


@dataclass(frozen=True)
class BudgetReport:
    """Measured closure of a declared balance.

    The closure identity is ``inflow - outflow = accumulation``.  The residual
    is what is left over, so a conserved balance has a residual of zero.

    Parameters
    ----------
    residual, relative_residual : np.ndarray
        One entry per step.  ``relative_residual`` is the residual divided by
        the reference magnitude of that step.
    worst : float
        Largest ``relative_residual``.  ``nan`` when it is undefined.
    tolerance : float
        Caller-supplied acceptance bound on ``relative_residual``.
    verdict : str
        One of :data:`VERDICTS`.
    message : str
        Human-readable summary carrying the measured numbers.
    """

    residual: np.ndarray
    relative_residual: np.ndarray
    worst: float
    tolerance: float
    verdict: str
    message: str

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(
                f"BudgetReport: unknown verdict '{self.verdict}'; "
                f"expected one of {list(VERDICTS)}"
            )
        object.__setattr__(
            self, "residual", np.asarray(self.residual, dtype=np.float64).reshape(-1)
        )
        object.__setattr__(
            self,
            "relative_residual",
            np.asarray(self.relative_residual, dtype=np.float64).reshape(-1),
        )
        if self.residual.size != self.relative_residual.size:
            raise ValueError(
                "BudgetReport: residual and relative_residual disagree in length "
                f"({self.residual.size} vs {self.relative_residual.size})"
            )

    @property
    def n_steps(self) -> int:
        """Number of balance steps this report covers."""
        return int(self.residual.size)

    @property
    def n_violations(self) -> int:
        """Steps whose ``relative_residual`` exceeds :attr:`tolerance`."""
        return int(np.count_nonzero(self.relative_residual > self.tolerance))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the report.

        ``worst`` serialises as ``None`` when it is undefined: an all-zero
        budget has no reference magnitude, and ``json.dumps`` rejects the bare
        ``NaN`` token that ``nan`` produces under ``allow_nan=False``.

        Examples
        --------
        >>> import json
        >>> report = check_budget_closure([0.0], [0.0], [0.0])
        >>> "null" in json.dumps(report.to_dict(), allow_nan=False)
        True
        """
        return {
            "residual": self.residual.tolist(),
            "relative_residual": self.relative_residual.tolist(),
            "worst": _json_number(self.worst),
            "tolerance": float(self.tolerance),
            "n_steps": self.n_steps,
            "n_violations": self.n_violations,
            "verdict": str(self.verdict),
            "message": str(self.message),
        }

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"BudgetReport(verdict={self.verdict!r}, worst={self.worst:.6g}, "
            f"n_steps={self.n_steps})"
        )


def check_budget_closure(
    inflow: Any,
    outflow: Any,
    accumulation: Any,
    tolerance: float = 1e-6,
    scale: Any = None,
) -> BudgetReport:
    """Measure the closure of a declared balance, step by step.

    Checks ``inflow - outflow = accumulation``.  The residual is reported as a
    **measurement**; the verdict compares it against the *caller's* tolerance.
    A conserved balance is not asserted here, only measured.

    Parameters
    ----------
    inflow, outflow, accumulation : array-like
        One entry per balance step, in the same order.  Positive values.
    tolerance : float
        Relative acceptance bound, ``>= 0``.  Default ``1e-6``.
    scale : array-like, optional
        Reference magnitude per step used to make the residual relative.
        Defaults to ``max(|inflow|, |outflow|, |accumulation|)`` per step, so a
        large flux is not judged by the same absolute bound as a small one.

    Returns
    -------
    BudgetReport
        Residuals, relative residuals, the worst one, and a verdict.

    Raises
    ------
    ValueError
        On a non-finite entry, a length mismatch between the three series, or a
        negative ``tolerance``.

    Notes
    -----
    When every reference magnitude is zero the relative residual is undefined
    and the verdict is :data:`CHECK_UNASSESSED`.  That is the honest outcome for
    a completely empty budget: the identity holds trivially, but it is no
evidence that anything is conserved.

    Examples
    --------
    >>> report = check_budget_closure(
    ...     inflow=[10.0, 20.0], outflow=[4.0, 12.0], accumulation=[6.0, 8.0]
    ... )
    >>> report.verdict
    'passed'
    >>> report.worst
    0.0
    >>> broken = check_budget_closure(
    ...     inflow=[10.0, 20.0], outflow=[4.0, 12.0], accumulation=[6.0, 7.0]
    ... )
    >>> broken.verdict
    'failed'
    >>> broken.n_violations
    1
    >>> empty = check_budget_closure(
    ...     inflow=[0.0], outflow=[0.0], accumulation=[0.0]
    ... )
    >>> empty.verdict
    'unassessed'
    """
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tolerance must be a finite non-negative number, got {tolerance}")

    fin = _finite(inflow, "inflow")
    fout = _finite(outflow, "outflow")
    dacc = _finite(accumulation, "accumulation")

    sizes = {"inflow": fin.size, "outflow": fout.size, "accumulation": dacc.size}
    if len(set(sizes.values())) != 1:
        raise ValueError(
            "check_budget_closure: inflow, outflow and accumulation must have the "
            f"same length, got {sizes}"
        )
    if fin.size == 0:
        raise ValueError("check_budget_closure: the balance must have at least one step")

    if scale is None:
        reference = np.maximum.reduce([np.abs(fin), np.abs(fout), np.abs(dacc)])
    else:
        reference = np.abs(_finite(scale, "scale"))
        if reference.size != fin.size:
            raise ValueError(
                f"check_budget_closure: scale has {reference.size} entries but the "
                f"balance has {fin.size}"
            )

    residual = fin - fout - dacc
    absolute = np.abs(residual)

    if not np.any(reference > _EPS):
        worst = float("nan")
        relative = np.zeros_like(absolute)
        verdict = CHECK_UNASSESSED
        message = _summarise(
            CHECK_UNASSESSED,
            "every reference magnitude is zero, so the relative residual is "
            "undefined and the balance carries no evidence",
        )
    else:
        relative = absolute / np.maximum(reference, _EPS)
        worst = float(np.max(relative))
        violations = int(np.count_nonzero(relative > tol))
        verdict = CHECK_FAILED if violations else CHECK_PASSED
        detail = (
            f"worst relative residual {worst:.6g} against tolerance {tol:.6g} "
            f"over {residual.size} step(s)"
        )
        if violations:
            message = _summarise(
                verdict, f"{detail}; {violations} step(s) exceed the tolerance"
            )
        else:
            message = _summarise(verdict, detail)

    if verdict == CHECK_PASSED:
        logger.debug("budget closure %s", message)
    elif verdict == CHECK_FAILED:
        logger.warning("budget closure %s", message)

    return BudgetReport(
        residual=residual,
        relative_residual=relative,
        worst=worst,
        tolerance=tol,
        verdict=verdict,
        message=message,
    )


@dataclass(frozen=True)
class AccuracyReport:
    """Per-variable accuracy judged against a caller-supplied tolerance.

    Parameters
    ----------
    metrics : dict
        Output of :func:`~flopy_surrogate.core.multivariate.per_variable_metrics`.
    tolerances : dict
        Per-variable RMSE bound actually applied.  A variable absent here was
        **not** judged and its verdict is :data:`CHECK_UNASSESSED`.
    verdicts : dict
        Per-variable verdict, one of :data:`VERDICTS`.
    verdict : str
        Overall verdict.  A failure dominates: the report fails if any variable
        fails, passes if at least one passed, and is unassessed otherwise.
    message : str
        Human-readable summary carrying the measured numbers.
    """

    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    tolerances: dict[str, float] = field(default_factory=dict)
    verdicts: dict[str, str] = field(default_factory=dict)
    verdict: str = CHECK_UNASSESSED
    message: str = ""

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(
                f"AccuracyReport: unknown verdict '{self.verdict}'; "
                f"expected one of {list(VERDICTS)}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the report."""
        return {
            "metrics": {
                k: {m: _json_number(v) for m, v in row.items()}
                for k, row in self.metrics.items()
            },
            "tolerances": {k: float(v) for k, v in self.tolerances.items()},
            "verdicts": dict(self.verdicts),
            "verdict": str(self.verdict),
            "message": str(self.message),
        }

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"AccuracyReport(verdict={self.verdict!r}, variables={len(self.metrics)})"


def check_accuracy(
    predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    tolerance: Mapping[str, float] | float | None = None,
    space: StateSpace | None = None,
) -> AccuracyReport:
    """Measure per-variable accuracy and judge it against a stated bound.

    The metrics themselves are the measured output of
    :func:`~flopy_surrogate.core.multivariate.per_variable_metrics`, so the
    accuracy stays variable-specific rather than one aggregate number.  What
    this adds is the **judgement**, and only against a bound the caller supplies.

    Parameters
    ----------
    predictions, targets : mapping
        Variable name to array, or a packed vector when *space* is given.
    tolerance : mapping or float or None
        Per-variable RMSE bound.  A scalar applies to every variable.
        ``None`` measures the accuracy without judging it, which is the default
        because an invented bound would be worse than no bound.
    space : StateSpace, optional
        Layout used to unpack flat ``predictions``/``targets``.

    Returns
    -------
    AccuracyReport
        Metrics, the tolerances actually applied, and per-variable verdicts.

    Raises
    ------
    ValueError
        On a negative or non-finite tolerance, or a variable named in the
        tolerance that is absent from the metrics.
    KeyError
        If a variable is missing from either mapping, as raised by the
        underlying metrics.

    Examples
    --------
    >>> target = {"head": np.array([1.0, 2.0, 3.0], dtype="float32")}
    >>> report = check_accuracy(target, target, tolerance={"head": 0.1})
    >>> report.verdict
    'passed'
    >>> head = report.metrics["head"]
    >>> head["rmse"]
    0.0
    >>> measured = check_accuracy(target, target)
    >>> measured.verdict
    'unassessed'
    >>> scalar = check_accuracy(target, target, tolerance=0.1)
    >>> scalar.verdicts
    {'head': 'passed'}
    >>> two = {"head": target["head"], "conc": np.array([4.0, 5.0], dtype="float32")}
    >>> both = check_accuracy(two, two, tolerance={"head": 0.1, "conc": 1.0})
    >>> both.verdicts
    {'head': 'passed', 'conc': 'passed'}
    >>> both.tolerances
    {'head': 0.1, 'conc': 1.0}
    """
    bounds: dict[str, float] = {}
    scalar: float | None = None
    if isinstance(tolerance, Mapping):
        for name, bound in tolerance.items():
            value = float(bound)
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"tolerance for '{name}' must be a finite non-negative number, "
                    f"got {bound}"
                )
            bounds[str(name)] = value
    elif tolerance is not None:
        scalar = float(tolerance)
        if not np.isfinite(scalar) or scalar < 0.0:
            raise ValueError(
                "tolerance must be a finite non-negative number or a mapping, "
                f"got {tolerance}"
            )

    metrics = per_variable_metrics(predictions, targets, space=space)

    if scalar is not None:
        # A scalar bound applies to every variable, but the variable set is only
        # known once the metrics exist.  Storing it unexpanded would judge
        # nothing and report "unassessed" as though the check had been skipped.
        bounds = {name: scalar for name in metrics}

    unknown = sorted(set(bounds) - set(metrics))
    if unknown:
        raise ValueError(
            f"check_accuracy: tolerance names variable(s) {unknown} which are "
            f"not in the metrics {sorted(metrics)}"
        )

    verdicts: dict[str, str] = {}
    for name in metrics:
        # Named apart from the loop variable above: that one is typed ``float``
        # by the tolerance parsing, so reusing it here would clash with the
        # ``float | None`` that ``dict.get`` returns for unassessed variables.
        limit = bounds.get(name)
        if limit is None:
            verdicts[name] = CHECK_UNASSESSED
        else:
            rmse = float(metrics[name]["rmse"])
            verdicts[name] = CHECK_FAILED if rmse > limit else CHECK_PASSED

    if CHECK_FAILED in verdicts.values():
        verdict = CHECK_FAILED
    elif CHECK_PASSED in verdicts.values():
        verdict = CHECK_PASSED
    else:
        verdict = CHECK_UNASSESSED

    if verdict == CHECK_UNASSESSED:
        detail = "no tolerance was supplied, so the accuracy is measured but not judged"
    else:
        judged = sum(1 for v in verdicts.values() if v != CHECK_UNASSESSED)
        worst_name, worst_rmse = max(
            ((k, float(v["rmse"])) for k, v in metrics.items()), key=lambda kv: kv[1]
        )
        detail = (
            f"judged {judged} of {len(metrics)} variable(s); largest rmse "
            f"{worst_rmse:.6g} on '{worst_name}'"
        )
    message = _summarise(verdict, detail)

    if verdict == CHECK_FAILED:
        logger.warning("accuracy %s", message)

    return AccuracyReport(
        metrics=metrics,
        tolerances=bounds,
        verdicts=verdicts,
        verdict=verdict,
        message=message,
    )


@dataclass(frozen=True)
class SpreadConsistency:
    """Whether a predicted spread agrees with the error actually made.

    A surrogate that quotes a spread it cannot honour is **overconfident**, and
    that is measurable: divide each absolute error by the spread predicted for
    the same element and compare the result with one.

    Parameters
    ----------
    z : np.ndarray
        Absolute error divided by predicted spread, one entry per element.
    mean_z, max_z : float
        Mean and largest ``z``.
    share_exceeding : float
        Fraction of elements whose error exceeds their own predicted spread.
    tolerance : float
        Caller-supplied acceptance bound on :attr:`mean_z`.
    verdict : str
        One of :data:`VERDICTS`.
    message : str
        Human-readable summary carrying the measured numbers.
    """

    z: np.ndarray
    mean_z: float
    max_z: float
    share_exceeding: float
    tolerance: float
    verdict: str
    message: str

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(
                f"SpreadConsistency: unknown verdict '{self.verdict}'; "
                f"expected one of {list(VERDICTS)}"
            )
        object.__setattr__(self, "z", np.asarray(self.z, dtype=np.float64).reshape(-1))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the report."""
        return {
            "z": [_json_number(v) for v in self.z.tolist()],
            "mean_z": _json_number(self.mean_z),
            "max_z": _json_number(self.max_z),
            "share_exceeding": float(self.share_exceeding),
            "tolerance": float(self.tolerance),
            "n_elements": int(self.z.size),
            "verdict": str(self.verdict),
            "message": str(self.message),
        }

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"SpreadConsistency(verdict={self.verdict!r}, mean_z={self.mean_z:.6g}, "
            f"n_elements={int(self.z.size)})"
        )


def check_error_vs_spread(
    actual: Any,
    predicted: Any,
    spread: Any,
    tolerance: float = 1.0,
) -> SpreadConsistency:
    """Check a predicted spread against the error actually made.

    This is the measured link between R8.4's
    :class:`~flopy_surrogate.core.inverse.PredictionUncertainty` and the error
    R8.1 measures: if the error routinely exceeds the quoted spread, the
    uncertainty estimate is overconfident and the prediction cannot be trusted
    on the strength of that spread alone.

    Parameters
    ----------
    actual, predicted, spread : array-like
        Reference values, surrogate output and one-sigma spread.  Shapes must
        agree and may be flat or 2-D; they are compared element-wise.
    tolerance : float
        Acceptance bound on :attr:`mean_z`, ``>= 0``.  Default ``1.0``, which
        is the value a perfectly honest spread produces on average.

    Returns
    -------
    SpreadConsistency
        Per-element ``z``, its mean and maximum, the share of elements exceeding
        their own spread, and a verdict.

    Raises
    ------
    ValueError
        On a non-finite entry, a shape mismatch, a non-positive spread, or a
        negative ``tolerance``.

    Examples
    --------
    >>> actual = np.array([1.0, 2.0])
    >>> honest = check_error_vs_spread(
    ...     actual, np.array([1.2, 2.0]), np.array([1.0, 0.1])
    ... )
    >>> honest.verdict
    'passed'
    >>> overconfident = check_error_vs_spread(
    ...     actual, np.array([5.0, 2.0]), np.array([1.0, 0.1])
    ... )
    >>> overconfident.verdict
    'failed'
    >>> overconfident.share_exceeding
    0.5
    >>> overconfident.max_z
    4.0
    """
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tolerance must be a finite non-negative number, got {tolerance}")

    true = np.asarray(actual, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    sig = np.asarray(spread, dtype=np.float64)

    if not (np.all(np.isfinite(true)) and np.all(np.isfinite(pred))):
        raise ValueError("check_error_vs_spread: actual and predicted must be finite")
    if not np.all(np.isfinite(sig)):
        raise ValueError("check_error_vs_spread: spread must be finite")
    if true.shape != pred.shape or true.shape != sig.shape:
        raise ValueError(
            f"check_error_vs_spread: shape mismatch between actual {true.shape}, "
            f"predicted {pred.shape} and spread {sig.shape}"
        )
    if true.size == 0:
        raise ValueError("check_error_vs_spread: nothing to compare")
    if not np.all(sig > 0.0):
        worst = float(np.min(sig))
        raise ValueError(
            f"check_error_vs_spread: spread must be strictly positive, found "
            f"{worst:.6g}; a zero spread is not a claim this check can score"
        )

    flat_z = np.abs(pred.reshape(-1) - true.reshape(-1)) / sig.reshape(-1)
    mean_z = float(np.mean(flat_z))
    share = float(np.count_nonzero(flat_z > 1.0)) / float(flat_z.size)
    verdict = CHECK_FAILED if mean_z > tol else CHECK_PASSED

    if verdict == CHECK_FAILED:
        detail = (
            f"mean z {mean_z:.6g} exceeds tolerance {tol:.6g}; the quoted spread "
            f"is overconfident for {share * 100.0:.1f}% of elements"
        )
        logger.warning("error vs spread %s", detail)
    else:
        detail = (
            f"mean z {mean_z:.6g} within tolerance {tol:.6g}; the spread is "
            f"exceeded for {share * 100.0:.1f}% of elements"
        )

    return SpreadConsistency(
        z=flat_z,
        mean_z=mean_z,
        max_z=float(np.max(flat_z)),
        share_exceeding=share,
        tolerance=tol,
        verdict=verdict,
        message=_summarise(verdict, detail),
    )


@dataclass(frozen=True)
class ConsistencyReport:
    """Evidence that a surrogate run is scientifically consistent.

    Holds whichever checks were actually run.  A missing check is
    ``None``, not a pass: an artefact that claims conservation it never
    measured is worse than one that says so.

    Parameters
    ----------
    accuracy : AccuracyReport, optional
        Result of :func:`check_accuracy`.
    closure : BudgetReport, optional
        Result of :func:`check_budget_closure`.
    spread : SpreadConsistency, optional
        Result of :func:`check_error_vs_spread`.

    Examples
    --------
    >>> report = ConsistencyReport(closure=check_budget_closure(
    ...     inflow=[10.0], outflow=[4.0], accumulation=[6.0]
    ... ))
    >>> report.verdicts
    {'closure': 'passed'}
    >>> report.ok
    True
    >>> ConsistencyReport().ok
    False
    """

    accuracy: AccuracyReport | None = None
    closure: BudgetReport | None = None
    spread: SpreadConsistency | None = None

    @property
    def verdicts(self) -> dict[str, str]:
        """Verdict of every check that was run, keyed by check name."""
        out: dict[str, str] = {}
        if self.accuracy is not None:
            out["accuracy"] = self.accuracy.verdict
        if self.closure is not None:
            out["closure"] = self.closure.verdict
        if self.spread is not None:
            out["spread"] = self.spread.verdict
        return out

    @property
    def ok(self) -> bool:
        """True only when at least one check ran and every one of them passed.

        An empty report is **not** ok.  Absence of evidence is not evidence.
        """
        verdicts = self.verdicts
        return bool(verdicts) and all(v == CHECK_PASSED for v in verdicts.values())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly summary suitable for a benchmark artefact."""
        return {
            "verdicts": self.verdicts,
            "ok": bool(self.ok),
            "checks": {
                name: report.to_dict()
                for name, report in (
                    ("accuracy", self.accuracy),
                    ("closure", self.closure),
                    ("spread", self.spread),
                )
                if report is not None
            },
        }

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"ConsistencyReport(verdicts={self.verdicts}, ok={bool(self.ok)})"


__all__ = [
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
