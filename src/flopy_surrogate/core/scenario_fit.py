"""Fit prescribed forcing to transient observations through a scenario rollout.

This is the join between the two halves of roadmap R8.4 that existed but did
not meet: :mod:`flopy_surrogate.core.scenario` can roll a model forward under a
prescribed forcing, and :mod:`flopy_surrogate.core.inverse` can calibrate
unknowns against observations, but until now nothing connected them. A
calibration fitted a single state snapshot; a scenario consumed a forcing the
caller already knew.

Why the unknown lives in the schedule and not in the state
----------------------------------------------------------
:func:`~flopy_surrogate.core.scenario.rollout` treats every parameter-domain
variable as prescribed.  It refuses a schedule that misses one, and it overwrites
the parameter slice of the prediction at every step::

    next_state = next_state.with_values(schedule.at_step(step))

An unknown written into the state is therefore erased before it can be observed.
The only place an unknown can act is the forcing itself: the
:class:`~flopy_surrogate.core.scenario.ForcingSchedule` supplies the prior rows
and the unknown overrides the ones it names.

Because step 0 is predicted from *initial_state* -- which the schedule never
touches -- the unknown is applied in two places from one vector: the initial
state's parameter rows and every schedule row.  Setting only the schedule would
leave an unknown with exactly zero sensitivity to any observation taken at step
0, which is a dead zone rather than a fit.

Scope limits stated plainly
---------------------------
- **Constant over the window.**  A
  :class:`~flopy_surrogate.core.inverse.CalibrationSpace` unknown has width
  :meth:`~flopy_surrogate.core.state.StateSpace.dim_of`, the per-cell size, so it
  cannot express a per-step series.  One value per unknown cell is held for the
  whole rollout.  Time-varying recharge is a follow-on, not a silent gap here.
- **Finite differences.**  A rollout returns numpy-backed
  :class:`~flopy_surrogate.core.state.MultiVariableState` objects, so autograd
  cannot reach the unknown.  Sensitivities are central differences in parameter
  units, matching :meth:`~flopy_surrogate.core.inverse.Calibrator.jacobian`.
- **Local optimiser.**  Projected gradient descent with backtracking, so a
  non-convex misfit surface can stop at a local minimum.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from flopy_surrogate.core.inverse import CalibrationSpace
from flopy_surrogate.core.scenario import ForcingSchedule, rollout
from flopy_surrogate.core.state import MultiVariableState, StateSpace
from flopy_surrogate.core.transient import TransientObservationSet

logger = logging.getLogger(__name__)

__all__ = [
    "ScenarioCalibrationResult",
    "ScenarioCalibrator",
    "calibrate_scenario",
]

_BACKTRACKS = 20


@dataclass
class ScenarioCalibrationResult:
    """Outcome of a :class:`ScenarioCalibrator` run.

    The first seven fields carry the same names and meanings as
    :class:`flopy_surrogate.core.inverse.CalibrationResult`, so a snapshot fit
    and a scenario fit stay directly comparable.  The two extra fields return the
    forcing that produced the fit and the initial state it started from, because
    a misfit number alone does not tell a caller what was actually simulated.

    Attributes
    ----------
    space :
        The unknown container that was optimised.
    vector :
        Calibrated unknown vector.
    misfit :
        ``0.5 * sum(residual ** 2)`` over every observed step, measured **at the
        returned vector**.
    per_variable :
        ``{variable: {"n", "rmse", "max_abs", "misfit"}}`` aggregated over the
        observed steps, the same shape a snapshot calibration reports.
    iterations :
        Misfit evaluations, not outer steps.  Backtracking can evaluate more
        than once per step and the Jacobian costs ``size + 1`` evaluations each
        step, so this routinely exceeds *max_iter*: the example below reports
        632 evaluations under the default budget of 200 outer steps.
    converged :
        Whether the loop stopped on the convergence tolerance rather than on the
        budget, a non-finite gradient or a stalled step.
    message :
        Why the run stopped, in words.
    schedule :
        The forcing schedule the returned vector produces.
    initial_state :
        The initial state the returned vector produces, including its parameter
        rows.
    """

    space: CalibrationSpace
    vector: np.ndarray
    misfit: float
    per_variable: dict[str, dict[str, float]]
    iterations: int
    converged: bool
    message: str
    schedule: ForcingSchedule
    initial_state: MultiVariableState

    def __post_init__(self) -> None:
        if not isinstance(self.space, CalibrationSpace):
            raise TypeError(
                "ScenarioCalibrationResult.space must be a CalibrationSpace, "
                f"got {type(self.space).__name__}"
            )
        object.__setattr__(
            self, "vector", np.asarray(self.vector, dtype=np.float64).reshape(-1)
        )
        if self.vector.size != self.space.size:
            raise ValueError(
                f"ScenarioCalibrationResult.vector has {self.vector.size} "
                f"values, expected {self.space.size}"
            )
        misfit = float(self.misfit)
        if not np.isfinite(misfit):
            raise ValueError("ScenarioCalibrationResult.misfit must be finite")
        object.__setattr__(self, "misfit", misfit)


class ScenarioCalibrator:
    """Calibrate forcing unknowns against transient observations by rolling out.

    Parameters
    ----------
    model :
        Surrogate exposing ``forward`` or ``predict``, as :func:`rollout` expects.
    observations :
        Transient observation set carrying a ``step`` per observation.
    prior :
        Forcing schedule supplying the rows for **every** parameter variable.
        :func:`rollout` requires complete coverage, so a partial prior cannot be
        completed here; the unknown overrides a subset of what *prior* provides.
    calibration :
        Unknown container.  Its variables must be parameter-domain, which
        :class:`~flopy_surrogate.core.inverse.CalibrationSpace` already enforces.
    initial_state :
        Starting snapshot.  Its parameter rows are replaced by the unknown before
        every prediction, so the initial condition stays consistent with the
        forcing being fitted.

    Other Parameters
    ----------------
    learning_rate :
        Initial projected step size.  Default ``0.05``.
    max_iter :
        Maximum number of **outer optimiser steps**.  Default ``200``.  This is
        not a misfit-evaluation count: each outer step also evaluates the
        Jacobian and may backtrack, so
        :attr:`ScenarioCalibrationResult.iterations` exceeds *max_iter* by a
        wide margin rather than being capped by it.
    tol :
        Relative improvement below which the run is called converged.
        Default ``1e-8``.
    step :
        Finite-difference step in parameter units.  Default ``1e-3``.

    Raises
    ------
    TypeError
        If an argument is not of its declared type.
    ValueError
        If the observation space is not *prior*'s space, if the prior is shorter
        than the observation window, or if a scalar option is not usable.

    Notes
    -----
    The prior must span the whole observation window.  :meth:`ForcingSchedule.at_step`
    **clamps** an out-of-range step instead of raising, so a short prior would
    hold forcing constant past its end and a calibration could report a clean fit
    against a schedule that was never simulated.  That is refused at construction.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.inverse import (
    ...     CalibrationSpace,
    ...     FreeParameter,
    ...     Observation,
    ... )
    >>> from flopy_surrogate.core.scenario import ForcingSchedule
    >>> from flopy_surrogate.core.scenario_fit import ScenarioCalibrator
    >>> from flopy_surrogate.core.state import (
    ...     MultiVariableState,
    ...     StateSpace,
    ...     VariableSpec,
    ... )
    >>> from flopy_surrogate.core.transient import TransientObservationSet
    >>> class _Aquifer:  # head drops with total abstraction
    ...     def __init__(self, space, gain=0.5):
    ...         self.h = space.slice_of("head")
    ...         self.p = space.slice_of("pumping")
    ...         self.gain = float(gain)
    ...     def forward(self, packed):
    ...         out = np.array(packed, dtype="float32").copy()
    ...         out[self.h] = -self.gain * float(np.sum(out[self.p]))
    ...         return out
    >>> space = StateSpace([
    ...     VariableSpec("head", 2, shape=(2,)),
    ...     VariableSpec("pumping", 2, domain="parameter"),
    ... ])
    >>> prior = ForcingSchedule(
    ...     {"pumping": np.zeros((2, 2), dtype="float32")}, space=space
    ... )
    >>> obs = TransientObservationSet(space, [
    ...     Observation("head", [0], [-1.0], step=0),
    ...     Observation("head", [0], [-1.0], step=1),
    ... ])
    >>> free = CalibrationSpace(
    ...     space, [FreeParameter("pumping", 0.0, 10.0)]
    ... )
    >>> initial = MultiVariableState(space, {
    ...     "head": np.zeros(2, dtype="float32"),
    ...     "pumping": np.zeros(2, dtype="float32"),
    ... })
    >>> result = ScenarioCalibrator(
    ...     _Aquifer(space), obs, prior, free, initial
    ... ).run()
    >>> bool(result.converged)
    True
    >>> bool(result.misfit < 1e-7)
    True
    >>> np.round(result.vector, 3)
    array([1., 1.])
    >>> sorted(result.schedule.names)
    ['pumping']
    >>> result.schedule.n_steps
    2
    """

    def __init__(
        self,
        model: Any,
        observations: TransientObservationSet,
        prior: ForcingSchedule,
        calibration: CalibrationSpace,
        initial_state: MultiVariableState,
        *,
        learning_rate: float = 0.05,
        max_iter: int = 200,
        tol: float = 1e-8,
        step: float = 1e-3,
    ) -> None:
        if not isinstance(observations, TransientObservationSet):
            raise TypeError(
                "ScenarioCalibrator: observations must be a "
                f"TransientObservationSet, got {type(observations).__name__}"
            )
        if not isinstance(prior, ForcingSchedule):
            raise TypeError(
                f"ScenarioCalibrator: prior must be a ForcingSchedule, got "
                f"{type(prior).__name__}"
            )
        if not isinstance(calibration, CalibrationSpace):
            raise TypeError(
                "ScenarioCalibrator: calibration must be a CalibrationSpace, got "
                f"{type(calibration).__name__}"
            )
        if not isinstance(initial_state, MultiVariableState):
            raise TypeError(
                "ScenarioCalibrator: initial_state must be a MultiVariableState, "
                f"got {type(initial_state).__name__}"
            )

        space = observations.space
        if prior.space is not space:
            raise ValueError(
                "ScenarioCalibrator: prior.space must be the observation space "
                "itself; the two schedules and the observations have to describe "
                "one layout, not two that happen to look alike"
            )
        if initial_state.space is not space:
            raise ValueError(
                "ScenarioCalibrator: initial_state.space must be the observation "
                "space itself"
            )

        unknown = tuple(calibration.names)
        absent = sorted(name for name in unknown if name not in prior)
        if absent:
            raise ValueError(
                f"ScenarioCalibrator: prior does not carry unknown variable(s) "
                f"{absent}; rollout needs the schedule to cover every "
                f"parameter variable, so the unknown must be a subset of it"
            )

        last_step = max(observations.steps)
        if last_step >= prior.n_steps:
            raise ValueError(
                f"ScenarioCalibrator: observations reach step {last_step} but the "
                f"prior holds only {prior.n_steps} step(s); at_step() clamps "
                "instead of raising, so a short prior would silently simulate "
                "constant forcing past its end"
            )

        for name, value in (
            ("learning_rate", learning_rate),
            ("tol", tol),
            ("step", step),
        ):
            number = float(value)
            if not np.isfinite(number) or number <= 0.0:
                raise ValueError(
                    f"ScenarioCalibrator: {name} must be a positive finite "
                    f"number, got {value!r}"
                )
        if int(max_iter) < 1:
            raise ValueError(
                f"ScenarioCalibrator: max_iter must be at least 1, got {max_iter!r}"
            )

        self._model = model
        self._observations = observations
        self._prior = prior
        self._calibration = calibration
        self._initial = initial_state
        self._learning_rate = float(learning_rate)
        self._max_iter = int(max_iter)
        self._tol = float(tol)
        self._step = float(step)
        self._unknown = unknown
        self._lower, self._upper = calibration.bounds()

    # ------------------------------------------------------------------ #
    # description
    # ------------------------------------------------------------------ #
    @property
    def space(self) -> StateSpace:
        """Layout the observations, prior and unknowns share."""
        return self._observations.space

    @property
    def observations(self) -> TransientObservationSet:
        """Observations being fitted."""
        return self._observations

    @property
    def prior(self) -> ForcingSchedule:
        """Forcing schedule the unknowns override."""
        return self._prior

    @property
    def calibration(self) -> CalibrationSpace:
        """Unknown container being optimised."""
        return self._calibration

    @property
    def unknown_names(self) -> tuple[str, ...]:
        """Names of the variables the unknown vector controls."""
        return self._unknown

    @property
    def size(self) -> int:
        """Length of the unknown vector."""
        return self._calibration.size

    # ------------------------------------------------------------------ #
    # assembly
    # ------------------------------------------------------------------ #
    def _split(self, vector: Any) -> dict[str, np.ndarray]:
        """Return each unknown read back as a ``float64`` row."""
        data = np.asarray(vector, dtype=np.float64).reshape(-1)
        if data.size != self.size:
            raise ValueError(
                f"expected {self.size} unknown values, got {data.size}"
            )
        out: dict[str, np.ndarray] = {}
        for name, free, _state in self._calibration.spans():
            out[name] = data[free]
        return out

    def schedule_for(self, vector: Any) -> ForcingSchedule:
        """Return the forcing schedule *vector* produces.

        Every unknown variable is held constant across the whole window: its
        values are written into **one row per timestep**.  A single row would be
        read by :class:`ForcingSchedule` as a one-step schedule, collapsing
        ``n_steps`` and silently shortening the rollout, so the window length is
        taken from the prior and the row is replicated to match it.  Non-unknown
        variables keep the prior's rows, copied rather than aliased so a
        caller's buffer is not rewritten by later construction.

        Parameters
        ----------
        vector : array-like
            Unknown vector of length :attr:`size`.

        Returns
        -------
        ForcingSchedule
            Schedule covering every parameter variable.

        Raises
        ------
        ValueError
            If *vector* has the wrong length.
        """
        values = self._split(vector)
        window = int(self._prior.n_steps)
        stored: dict[str, np.ndarray] = {}
        for name in self.prior.names:
            if name in values:
                stored[name] = np.repeat(
                    np.asarray(values[name], dtype=np.float32).reshape(1, -1),
                    window,
                    axis=0,
                )
            else:
                stored[name] = np.array(
                    np.asarray(self._prior[name], dtype=np.float32), copy=True
                )
        return ForcingSchedule(
            stored,
            space=self.space,
            times=None if self._prior.times is None else self._prior.times.copy(),
        )

    def initial_state_for(self, vector: Any) -> MultiVariableState:
        """Return the initial state whose parameter rows *vector* supplies.

        Parameters
        ----------
        vector : array-like
            Unknown vector of length :attr:`size`.

        Returns
        -------
        MultiVariableState
            Copy of the constructor's initial state with the unknown rows
            replaced.

        Raises
        ------
        ValueError
            If *vector* has the wrong length.
        """
        return self._initial.with_values(self._split(vector))

    def predict(self, vector: Any) -> dict[int, dict[str, np.ndarray]]:
        """Roll out under *vector* and return the observed frames.

        Parameters
        ----------
        vector : array-like
            Unknown vector of length :attr:`size`.

        Returns
        -------
        dict
            ``{step: {variable: array}}`` restricted to the observed steps and
            the observed variables, which is exactly what
            :meth:`TransientObservationSet.misfit` consumes.

        Raises
        ------
        ValueError
            If *vector* has the wrong length.
        """
        schedule = self.schedule_for(vector)
        result = rollout(
            self._model,
            self.space,
            self.initial_state_for(vector),
            schedule,
        )
        wanted = self._observations.variables
        frames: dict[int, dict[str, np.ndarray]] = {}
        for step in self._observations.steps:
            state = result.states[step]
            frames[step] = {
                name: np.asarray(state.get(name), dtype=np.float64)
                for name in wanted
            }
        return frames

    # ------------------------------------------------------------------ #
    # objective
    # ------------------------------------------------------------------ #
    def residual(self, vector: Any) -> np.ndarray:
        """Return the weighted residual vector over every observed step.

        Raises
        ------
        ValueError
            If *vector* has the wrong length.
        """
        return self._observations.residual(self.predict(vector))

    def misfit(self, vector: Any) -> float:
        """Return ``0.5 * sum(residual ** 2)`` over the observed steps.

        Raises
        ------
        ValueError
            If *vector* has the wrong length.
        """
        return self._observations.misfit(self.predict(vector))

    def per_step(self, vector: Any) -> dict[int, float]:
        """Return the misfit of every observed step separately.

        Raises
        ------
        ValueError
            If *vector* has the wrong length.
        """
        return self._observations.per_step(self.predict(vector))

    def per_variable(self, vector: Any) -> dict[str, dict[str, float]]:
        """Aggregate the fit per variable across every observed step.

        Returns
        -------
        dict
            ``{variable: {"n", "rmse", "max_abs", "misfit"}}``, the same shape
            :meth:`ObservationSet.per_variable` reports for a snapshot, so a
            scenario fit and a snapshot fit are read the same way.  ``rmse`` is
            reconstructed exactly from the per-step sums: a step's squared
            residual total is ``2 * misfit``.

        Raises
        ------
        ValueError
            If *vector* has the wrong length.
        """
        frames = self.predict(vector)
        buckets: dict[str, dict[str, float]] = {}
        for step in self._observations.steps:
            for name, stats in self._observations.snapshot(step).per_variable(
                frames[step]
            ).items():
                bucket = buckets.setdefault(
                    name, {"n": 0.0, "square": 0.0, "max_abs": float("-inf")}
                )
                bucket["n"] += float(stats["n"])
                bucket["square"] += 2.0 * float(stats["misfit"])
                bucket["max_abs"] = max(
                    bucket["max_abs"], float(stats["max_abs"])
                )
        out: dict[str, dict[str, float]] = {}
        for name, bucket in buckets.items():
            count = bucket["n"]
            out[name] = {
                "n": count,
                "rmse": (
                    float(np.sqrt(bucket["square"] / count))
                    if count
                    else float("nan")
                ),
                "max_abs": bucket["max_abs"],
                "misfit": 0.5 * bucket["square"],
            }
        return out

    def jacobian(self, vector: Any, *, step: float | None = None) -> np.ndarray:
        """Return ``d(residual) / d(unknown)`` at *vector*.

        Central differences in parameter units, with both probes clipped into the
        unknown's bounds.  Clipping makes the two spacings unequal at a bound,
        which the formula uses rather than pretending they match; an unknown
        already pinned at both bounds reports an exactly zero column, because the
        misfit cannot be moved from there.

        Parameters
        ----------
        vector : array-like
            Unknown vector the sensitivities are taken at.
        step : float, optional
            Finite-difference step in parameter units.  Defaults to the
            constructor's *step*.

        Returns
        -------
        np.ndarray
            Shape ``(len(residual), size)``.

        Raises
        ------
        ValueError
            If *vector* has the wrong length or *step* is not positive.
        """
        width = self._step if step is None else float(step)
        if not np.isfinite(width) or width <= 0.0:
            raise ValueError(
                f"jacobian(): step must be a positive finite number, got {step!r}"
            )
        base = np.asarray(vector, dtype=np.float64).reshape(-1)
        if base.size != self.size:
            raise ValueError(
                f"jacobian(): expected {self.size} unknown values, got {base.size}"
            )
        centre = self.residual(base)
        out = np.empty((centre.size, self.size), dtype=np.float64)
        for column in range(self.size):
            plus = min(base[column] + width, float(self._upper[column]))
            minus = max(base[column] - width, float(self._lower[column]))
            if plus == minus:
                out[:, column] = 0.0
                continue
            probe = base.copy()
            probe[column] = plus
            high = self.residual(probe)
            probe[column] = minus
            low = self.residual(probe)
            out[:, column] = (high - low) / (plus - minus)
        return out

    # ------------------------------------------------------------------ #
    # optimisation
    # ------------------------------------------------------------------ #
    def run(self) -> ScenarioCalibrationResult:
        """Run projected gradient descent and return the calibration.

        Each step takes the misfit downhill along the finite-difference gradient,
        halving the step until it improves, then clamps back into the bounds.
        The loop stops on the first of a non-finite gradient, no improving step at
        any scale, the convergence tolerance, or the outer-step budget being
        exhausted.  *Which* one stopped it is reported in *message*, because
        "it stopped" alone does not say whether the answer can be trusted.

        Returns
        -------
        ScenarioCalibrationResult
            Calibrated vector, the misfit **measured at the returned vector**, the
            per-variable fit, the stopping reason, the forcing it produces and the
            initial state it starts from.

        Raises
        ------
        ValueError
            If the model cannot be evaluated or produces a non-finite misfit at
            the starting point.
        """
        vector = self._calibration.initial_vector().copy()
        best_misfit = self.misfit(vector)
        if not np.isfinite(best_misfit):
            raise ValueError(
                "run(): the misfit at the initial unknown is not finite; the "
                "model or the prior cannot be evaluated at the starting point"
            )

        grad = self.jacobian(vector)
        # Steepest descent on 0.5 * sum(r ** 2) is J^T r; the sign convention
        # matches the residual returned by ObservationSet.
        grad = grad.T @ self.residual(vector)

        iterations = 0
        converged = False
        message = f"optimiser budget exhausted after {self._max_iter} steps"
        for _ in range(self._max_iter):
            if not bool(np.all(np.isfinite(grad))):
                message = (
                    "gradient became non-finite; stopped at the last finite "
                    "iterate"
                )
                break
            if float(np.max(np.abs(grad))) == 0.0:
                message = (
                    "gradient is exactly zero at every unknown; no sensitivity "
                    "was measured, which usually means the unknown cannot reach "
                    "any observation"
                )
                break

            accepted = False
            alpha = 1.0
            for _ in range(_BACKTRACKS):
                candidate = np.clip(
                    vector - (alpha * self._learning_rate) * grad,
                    self._lower,
                    self._upper,
                )
                candidate_misfit = self.misfit(candidate)
                iterations += 1
                if np.isfinite(candidate_misfit) and (
                    best_misfit - candidate_misfit > 0.0
                ):
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted:
                message = (
                    f"no improving step found after {iterations} evaluations; "
                    "stopped at the best iterate"
                )
                break

            improvement = best_misfit - candidate_misfit
            vector, best_misfit = candidate, candidate_misfit
            grad = self.jacobian(vector)
            grad = grad.T @ self.residual(vector)
            iterations += self.size + 1

            if improvement <= self._tol * max(1.0, abs(best_misfit)):
                converged = True
                message = (
                    f"converged after {iterations} evaluations; relative "
                    f"improvement {improvement:.3e}"
                )
                break

        if not converged and np.isfinite(best_misfit):
            logger.info(
                "scenario calibration stopped: %s (misfit %.6g)",
                message,
                best_misfit,
            )

        return ScenarioCalibrationResult(
            space=self._calibration,
            vector=vector,
            misfit=best_misfit,
            per_variable=self.per_variable(vector),
            iterations=iterations,
            converged=converged,
            message=message,
            schedule=self.schedule_for(vector),
            initial_state=self.initial_state_for(vector),
        )


def calibrate_scenario(
    model: Any,
    observations: TransientObservationSet,
    prior: ForcingSchedule,
    calibration: CalibrationSpace,
    initial_state: MultiVariableState,
    **kwargs: Any,
) -> ScenarioCalibrationResult:
    """Construct a :class:`ScenarioCalibrator` and run it once.

    Parameters
    ----------
    model :
        Surrogate exposing ``forward`` or ``predict``.
    observations :
        Transient observation set carrying a ``step`` per observation.
    prior :
        Forcing schedule covering every parameter variable.
    calibration :
        Unknown container over parameter-domain variables.
    initial_state :
        Starting snapshot; its parameter rows are replaced by the unknown.
    **kwargs :
        Forwarded to :class:`ScenarioCalibrator`.

    Returns
    -------
    ScenarioCalibrationResult
        The calibration.

    Raises
    ------
    TypeError
        If an argument is not of its declared type.
    ValueError
        If the arguments do not describe one consistent simulation.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.inverse import (
    ...     CalibrationSpace,
    ...     FreeParameter,
    ...     Observation,
    ... )
    >>> from flopy_surrogate.core.scenario import ForcingSchedule
    >>> from flopy_surrogate.core.scenario_fit import calibrate_scenario
    >>> from flopy_surrogate.core.state import (
    ...     MultiVariableState,
    ...     StateSpace,
    ...     VariableSpec,
    ... )
    >>> from flopy_surrogate.core.transient import TransientObservationSet
    >>> class _Fixed:  # head equals a fixed fraction of abstraction
    ...     def __init__(self, space):
    ...         self.h = space.slice_of("head")
    ...         self.p = space.slice_of("pumping")
    ...     def forward(self, packed):
    ...         out = np.array(packed, dtype="float32").copy()
    ...         out[self.h] = -2.0 * float(np.sum(out[self.p]))
    ...         return out
    >>> space = StateSpace([
    ...     VariableSpec("head", 1, shape=(1,)),
    ...     VariableSpec("pumping", 1, domain="parameter"),
    ... ])
    >>> prior = ForcingSchedule(
    ...     {"pumping": np.zeros((3, 1), dtype="float32")}, space=space
    ... )
    >>> obs = TransientObservationSet(space, [
    ...     Observation("head", [0], [-3.0], step=0),
    ...     Observation("head", [0], [-3.0], step=1),
    ...     Observation("head", [0], [-3.0], step=2),
    ... ])
    >>> state = MultiVariableState(space, {
    ...     "head": np.zeros(1, dtype="float32"),
    ...     "pumping": np.zeros(1, dtype="float32"),
    ... })
    >>> result = calibrate_scenario(
    ...     _Fixed(space),
    ...     obs,
    ...     prior,
    ...     CalibrationSpace(space, [FreeParameter("pumping", 0.0, 10.0)]),
    ...     state,
    ... )
    >>> bool(result.misfit < 1e-9)
    True
    >>> np.round(result.vector, 4)
    array([1.5])
    >>> result.schedule.n_steps
    3
    """
    return ScenarioCalibrator(
        model, observations, prior, calibration, initial_state, **kwargs
    ).run()
