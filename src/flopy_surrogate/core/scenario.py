"""Scenario-based transient simulation with regime reporting (roadmap R8.3).

This module queries a trained surrogate under **alternative forcing conditions**
-- new pumping rates, recharge scenarios, boundary-condition changes -- without
re-running the underlying MODFLOW 6 simulation.

The central concept is the **regime**.  A scenario result is only scientifically
meaningful when its relationship to the training data is stated explicitly:
a surrogate interpolating inside conditions it was trained on is expected to be
accurate, while one extrapolating to unseen forcing is not.  The ROADMAP
requires the two to be reported separately, so :func:`rollout` always returns a
:class:`ScenarioResult` carrying a regime.

Variables with ``domain="parameter"`` in a
:class:`~flopy_surrogate.core.state.StateSpace` are the forcing inputs.  A
:class:`ForcingSchedule` prescribes their values at every timestep.  During a
rollout the predicted **parameter slice is overwritten** with the prescribed
forcing, because forcing is an input the user controls rather than a quantity
the surrogate predicts.  That is what lets this build directly on the R8.1
multi-variable representation instead of requiring a second model class.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from flopy_surrogate.core.state import MultiVariableState, StateSpace

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# regime constants
# --------------------------------------------------------------------------- #

REGIME_INTERPOLATION = "interpolation"
"""Every prescribed forcing value lies inside the training envelope."""

REGIME_EXTRAPOLATION = "extrapolation"
"""No prescribed forcing value lies inside the training envelope."""

REGIME_MIXED = "mixed"
"""Some forcing values are inside the envelope, others are outside."""

REGIMES = (REGIME_INTERPOLATION, REGIME_EXTRAPOLATION, REGIME_MIXED)


def _parameter_names(space: StateSpace) -> tuple[str, ...]:
    """Return the names of the parameter-domain variables of *space*."""
    return tuple(spec.name for spec in space.parameter_specs)


def _validate_time_axis(
    times: Any, n_steps: int, owner: str
) -> np.ndarray | None:
    """Normalise an optional per-step simulation-time axis.

    Parameters
    ----------
    times : array_like or None
        Candidate time axis, or ``None`` when no axis is declared.
    n_steps : int
        Expected number of entries, one per timestep.
    owner : str
        Name of the owning class, used in error messages.

    Returns
    -------
    numpy.ndarray or None
        A 1-D ``float64`` array of *times*, or ``None``.

    Raises
    ------
    ValueError
        If *times* is not 1-D, has the wrong length, holds non-finite values,
        or is not strictly increasing.  A non-monotonic axis would make
        time-based queries return meaningless blends, so it is refused rather
        than sorted silently.
    """
    if times is None:
        return None
    # ``np.asarray`` does not copy an array that is already float64, so the copy
    # is explicit: the axis must not alias a buffer the caller can rewrite.
    axis = np.array(times, dtype=np.float64, copy=True)
    if axis.ndim != 1:
        raise ValueError(f"{owner}: times must be 1-D, got {axis.ndim}-D")
    if axis.size != n_steps:
        raise ValueError(
            f"{owner}: times has {axis.size} entries, expected {n_steps} "
            "to match the number of steps"
        )
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"{owner}: times must contain finite values")
    if axis.size > 1 and not np.all(np.diff(axis) > 0):
        raise ValueError(f"{owner}: times must be strictly increasing")
    return axis


# --------------------------------------------------------------------------- #
# forcing schedule
# --------------------------------------------------------------------------- #


@dataclass
class ForcingSchedule:
    """Prescribed parameter values at each timestep of a scenario.

    Parameters
    ----------
    values : mapping
        Parameter variable name to an array of shape ``(n_steps, size)``.  A
        1-D array of shape ``(size,)`` is accepted and held **constant** across
        every step.  Arrays are copied, so the caller's data is never mutated.
    space : StateSpace
        Layout used to validate names and sizes.
    times : array_like, optional
        Simulation time of each timestep, one entry per step, in the time unit
        of the underlying MODFLOW model.  Optional: without it the schedule is
        indexed by step only and carries no physical timeline.  Must be finite
        and strictly increasing, because a non-monotonic axis would make
        time-based queries return meaningless blends.

    Raises
    ------
    KeyError
        If a parameter variable is missing from *values*, or if *values* names
        something that is not a parameter-domain variable.
    ValueError
        If an array does not match the declared variable size, is neither
        1-D nor 2-D, or if *times* does not describe every step.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(1, 2, 2)),
    ...     VariableSpec("pumping", 4, domain="parameter"),
    ... ])
    >>> sched = ForcingSchedule(
    ...     {"pumping": np.zeros((3, 4), dtype="float32")}, space=space,
    ... )
    >>> len(sched)
    3
    >>> "pumping" in sched
    True
    >>> sched.space is space
    True
    """

    values: dict[str, np.ndarray]
    space: StateSpace
    times: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.space, StateSpace):
            raise TypeError(
                "ForcingSchedule expects a StateSpace, got "
                f"{type(self.space).__name__}"
            )
        known = set(_parameter_names(self.space))
        missing = sorted(known - set(self.values))
        if missing:
            raise KeyError(
                f"ForcingSchedule: missing parameter variable(s) {missing}"
            )
        extra = sorted(set(self.values) - known)
        if extra:
            raise KeyError(
                f"ForcingSchedule: unknown or non-parameter variable(s) {extra}; "
                f"parameter variables: {sorted(known)}"
            )
        # Copy rather than reshape in place: ``np.asarray`` does not copy an
        # array that is already float32, so assigning back into ``self.values``
        # would silently rewrite the caller's buffer.
        stored: dict[str, np.ndarray] = {}
        for spec in self.space.parameter_specs:
            array = np.asarray(self.values[spec.name], dtype=np.float32)
            if array.ndim == 1:
                if array.size != spec.size:
                    raise ValueError(
                        f"ForcingSchedule: variable '{spec.name}' has size "
                        f"{array.size}, expected {spec.size}"
                    )
                array = array.reshape(1, -1)
            elif array.ndim == 2:
                if array.shape[1] != spec.size:
                    raise ValueError(
                        f"ForcingSchedule: variable '{spec.name}' has width "
                        f"{array.shape[1]}, expected {spec.size}"
                    )
            else:
                raise ValueError(
                    f"ForcingSchedule: variable '{spec.name}' must be 1-D or "
                    f"2-D, got {array.ndim}-D"
                )
            stored[spec.name] = np.array(array, dtype=np.float32, copy=True)
        self.values = stored
        self.times = _validate_time_axis(
            self.times, self.n_steps, "ForcingSchedule"
        )

    @property
    def names(self) -> tuple[str, ...]:
        """Parameter variable names held by this schedule."""
        return _parameter_names(self.space)

    @property
    def n_steps(self) -> int:
        """Number of timesteps in the schedule.

        Returns the longest per-variable schedule; shorter (constant) arrays are
        broadcast by :meth:`at_step`.
        """
        return max((array.shape[0] for array in self.values.values()), default=0)

    def at_step(self, step: int) -> dict[str, np.ndarray]:
        """Return forcing values at *step*.

        Parameters
        ----------
        step : int
            Timestep index, clamped to ``[0, n_steps - 1]`` so that a rollout
            longer than the schedule holds the final forcing constant, matching
            the period-cursor convention used by the MODFLOW environments.

        Returns
        -------
        dict
            Parameter name to a copied ``float32`` array of shape ``(size,)``.
        """
        step = max(0, min(int(step), self.n_steps - 1))
        out: dict[str, np.ndarray] = {}
        for spec in self.space.parameter_specs:
            array = self.values[spec.name]
            row = array[0] if array.shape[0] == 1 else array[step]
            out[spec.name] = np.array(row, dtype=np.float32, copy=True)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the schedule."""
        payload: dict[str, Any] = {
            "values": {name: array.tolist() for name, array in self.values.items()},
            "n_steps": self.n_steps,
        }
        if self.times is not None:
            # Emitted only when an axis exists, so payloads written before the
            # time axis existed still rebuild.
            payload["times"] = self.times.tolist()
        return payload

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any], space: StateSpace
    ) -> ForcingSchedule:
        """Rebuild a schedule from :meth:`to_dict` output.

        Parameters
        ----------
        payload : mapping
            Output of :meth:`to_dict`.
        space : StateSpace
            Layout the schedule belonged to.
        """
        values = {
            name: np.asarray(array, dtype=np.float32)
            for name, array in payload["values"].items()
        }
        return cls(values=values, space=space, times=payload.get("times"))

    def __len__(self) -> int:
        return self.n_steps

    def __contains__(self, name: object) -> bool:
        return name in self.values

    def __iter__(self):
        return iter(self.names)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.values[name]


# --------------------------------------------------------------------------- #
# training envelope and regime classification
# --------------------------------------------------------------------------- #


@dataclass
class TrainingEnvelope:
    """Per-element minimum and maximum forcing seen in the training data.

    This is the measured distribution the scenario is compared against.  It is
    deliberately a plain range check: no fitted density, no invented threshold.

    Parameters
    ----------
    mins, maxs : mapping
        Parameter name to a ``float32`` array.  Shapes must agree per variable.

    Raises
    ------
    ValueError
        If the mins and maxs of one variable disagree in shape.

    Examples
    --------
    >>> import numpy as np
    >>> env = TrainingEnvelope(
    ...     mins={"pumping": np.array([0.0], dtype="float32")},
    ...     maxs={"pumping": np.array([100.0], dtype="float32")},
    ... )
    >>> env.contains("pumping", np.array([50.0], dtype="float32"))
    True
    >>> env.contains("pumping", np.array([150.0], dtype="float32"))
    False
    """

    mins: dict[str, np.ndarray]
    maxs: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        self.mins = {
            name: np.asarray(array, dtype=np.float32).reshape(-1)
            for name, array in self.mins.items()
        }
        self.maxs = {
            name: np.asarray(array, dtype=np.float32).reshape(-1)
            for name, array in self.maxs.items()
        }
        missing = sorted(set(self.maxs) - set(self.mins))
        if missing:
            raise ValueError(f"TrainingEnvelope: maxs without mins for {missing}")
        for name, low in self.mins.items():
            high = self.maxs[name]
            if low.shape != high.shape:
                raise ValueError(
                    f"TrainingEnvelope: variable '{name}' mins and maxs have "
                    f"different shapes {low.shape} vs {high.shape}"
                )

    @classmethod
    def from_trajectories(
        cls, trajectories: Sequence[np.ndarray], space: StateSpace
    ) -> TrainingEnvelope:
        """Measure the forcing envelope of packed training trajectories.

        Parameters
        ----------
        trajectories : sequence of np.ndarray
            Each entry has shape ``(T, space.total_size)`` and holds the full
            packed ``[state | parameter]`` vector.  A 1-D vector of
            ``space.total_size`` elements is treated as a single frame, the
            same convention ``ForcingSchedule`` uses.
        space : StateSpace
            Layout used to locate the parameter-domain slices.

        Raises
        ------
        ValueError
            If *trajectories* is empty, a trajectory has the wrong width or
            rank, or every trajectory holds no frames.

        Returns
        -------
        TrainingEnvelope
            Envelope over the parameter-domain variables only.
        """
        if not len(trajectories):
            raise ValueError("TrainingEnvelope.from_trajectories: no trajectories given")
        prepared = []
        for index, traj in enumerate(trajectories):
            array = np.asarray(traj, dtype=np.float32)
            if array.ndim == 1:
                if array.size != space.total_size:
                    raise ValueError(
                        f"TrainingEnvelope: trajectory {index} has size "
                        f"{array.size}, expected {space.total_size}"
                    )
                array = array.reshape(1, -1)
            elif array.ndim != 2:
                raise ValueError(
                    f"TrainingEnvelope: trajectory {index} must be 1-D or "
                    f"2-D, got {array.ndim}-D"
                )
            elif array.shape[1] != space.total_size:
                raise ValueError(
                    f"TrainingEnvelope: trajectory {index} has width "
                    f"{array.shape[1]}, expected {space.total_size} for state "
                    f"space '{space.name}'"
                )
            prepared.append(array)
        spans = {name: space.slice_of(name) for name in _parameter_names(space)}
        mins = {
            name: np.full(sl.stop - sl.start, np.inf, dtype=np.float32)
            for name, sl in spans.items()
        }
        maxs = {
            name: np.full(sl.stop - sl.start, -np.inf, dtype=np.float32)
            for name, sl in spans.items()
        }
        measured = 0
        for array in prepared:
            if array.shape[0] == 0:
                continue
            measured += 1
            for name, sl in spans.items():
                block = array[:, sl]
                mins[name] = np.minimum(mins[name], block.min(axis=0))
                maxs[name] = np.maximum(maxs[name], block.max(axis=0))
        if not measured:
            raise ValueError(
                "TrainingEnvelope.from_trajectories: every trajectory is empty"
            )
        return cls(mins=mins, maxs=maxs)

    def contains(self, name: str, values: np.ndarray) -> bool:
        """Return True when every element of *values* is within the envelope.

        Raises
        ------
        KeyError
            If *name* is not a variable of this envelope.
        """
        if name not in self.mins:
            raise KeyError(
                f"TrainingEnvelope: unknown variable '{name}'; "
                f"available: {sorted(self.mins)}"
            )
        array = np.asarray(values, dtype=np.float32).reshape(-1)
        return bool(
            np.all(array >= self.mins[name]) and np.all(array <= self.maxs[name])
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the envelope."""
        return {
            "mins": {name: array.tolist() for name, array in self.mins.items()},
            "maxs": {name: array.tolist() for name, array in self.maxs.items()},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TrainingEnvelope:
        """Rebuild an envelope from :meth:`to_dict` output."""
        return cls(
            mins={
                name: np.asarray(array, dtype=np.float32)
                for name, array in payload["mins"].items()
            },
            maxs={
                name: np.asarray(array, dtype=np.float32)
                for name, array in payload["maxs"].items()
            },
        )


def classify_regime(
    schedule: ForcingSchedule,
    envelope: TrainingEnvelope | None,
) -> str:
    """Classify a scenario against the training envelope.

    Parameters
    ----------
    schedule : ForcingSchedule
        Prescribed forcing for the scenario.
    envelope : TrainingEnvelope or None
        Measured training distribution.  ``None`` means the distribution was
        never measured, so the scenario is **conservatively** reported as
        :data:`REGIME_EXTRAPOLATION` rather than silently trusted.

    Returns
    -------
    str
        One of :data:`REGIMES`.

    Raises
    ------
    ValueError
        If *schedule* has no timesteps, so there is nothing to classify.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4),
    ...     VariableSpec("pumping", 4, domain="parameter"),
    ... ])
    >>> sched = ForcingSchedule(
    ...     {"pumping": np.ones((2, 4), dtype="float32")}, space=space,
    ... )
    >>> classify_regime(sched, None)
    'extrapolation'
    >>> env = TrainingEnvelope(
    ...     mins={"pumping": np.zeros(4, dtype="float32")},
    ...     maxs={"pumping": np.full(4, 10.0, dtype="float32")},
    ... )
    >>> classify_regime(sched, env)
    'interpolation'
    >>> wide = ForcingSchedule(
    ...     {"pumping": np.full((1, 4), 1e4, dtype="float32")}, space=space,
    ... )
    >>> classify_regime(wide, env)
    'extrapolation'
    """
    if schedule.n_steps < 1:
        raise ValueError("classify_regime: schedule has no timesteps")
    if envelope is None:
        return REGIME_EXTRAPOLATION
    flags = [
        envelope.contains(name, values)
        for step in range(schedule.n_steps)
        for name, values in schedule.at_step(step).items()
    ]
    if all(flags):
        return REGIME_INTERPOLATION
    if not any(flags):
        return REGIME_EXTRAPOLATION
    return REGIME_MIXED


# --------------------------------------------------------------------------- #
# scenario result
# --------------------------------------------------------------------------- #


@dataclass
class ScenarioResult:
    """Output of a scenario rollout.

    Parameters
    ----------
    states : list of MultiVariableState
        Predicted state after each timestep.
    regime : str
        Relationship of the prescribed forcing to the training envelope.
    rebase_log : list of dict, optional
        Ground-truth anchoring events, one per anchored step, with ``step`` and
        ``rebased`` keys.  Empty when no environment was supplied.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.state import (
    ...     MultiVariableState,
    ...     StateSpace,
    ...     VariableSpec,
    ... )
    >>> space = StateSpace([VariableSpec("head", 4)])
    >>> state = MultiVariableState(space, {"head": np.zeros(4, dtype="float32")})
    >>> result = ScenarioResult(states=[state], regime="interpolation")
    >>> len(result)
    1
    >>> result.regime
    'interpolation'
    >>> sorted(result.trajectory)
    ['head']
    """

    states: list[MultiVariableState]
    regime: str
    rebase_log: list[dict[str, Any]] = field(default_factory=list)
    times: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(
                f"ScenarioResult: unknown regime '{self.regime}'; "
                f"expected one of {list(REGIMES)}"
            )
        self.times = _validate_time_axis(self.times, len(self.states), "ScenarioResult")

    @property
    def time_span(self) -> tuple[float, float] | None:
        """Simulated ``(start, stop)`` times, or ``None`` without a time axis.

        Returns ``None`` when the rollout was indexed by step only, so a caller
        cannot mistake a step count for a physical period.
        """
        if self.times is None or self.times.size == 0:
            return None
        return float(self.times[0]), float(self.times[-1])

    def state_at_time(self, time: float) -> MultiVariableState:
        """Return the state at requested simulation time *time*.

        Linear interpolation between the bracketing timesteps.  This is what the
        roadmap's "prediction of physical states at requested simulation times"
        capability needs: the rollout advances in discrete steps, but a scenario
        is usually compared against a MODFLOW output at a specific time.

        Parameters
        ----------
        time : float
            Requested simulation time in the same unit as the time axis.

        Returns
        -------
        MultiVariableState
            Interpolated snapshot.  Exactly a stored state when *time* lands on a
            timestep.

        Raises
        ------
        ValueError
            If the result carries no time axis, or *time* lies outside the
            simulated span.  Out-of-range queries are refused rather than clamped
            or extrapolated: a state beyond the simulated window is an unmeasured
            region, which this module never trusts silently.
        """
        if not self.states:
            # Checked first: an empty result has nothing to return whatever the
            # timeline says.  Validation guarantees an empty result never carries
            # an axis, so this is the error such a caller actually sees.
            raise ValueError("ScenarioResult.state_at_time: result holds no states")
        if self.times is None:
            raise ValueError(
                "ScenarioResult.state_at_time: this result has no time axis; "
                "pass times= when building the ForcingSchedule"
            )
        span = (float(self.times[0]), float(self.times[-1]))
        if not span[0] <= float(time) <= span[1]:
            raise ValueError(
                f"ScenarioResult.state_at_time: time {time} is outside the "
                f"simulated span [{span[0]}, {span[1]}]"
            )
        if self.times.size == 1:
            return self.states[0]
        index = int(np.searchsorted(self.times, time, side="right")) - 1
        index = max(0, min(index, self.times.size - 2))
        window = self.times[index : index + 2]
        fraction = (float(time) - window[0]) / (window[1] - window[0])
        left = np.stack([state.vector for state in self.states[index : index + 2]])
        blended = left[0] * (1.0 - fraction) + left[1] * fraction
        # ``states`` is non-empty here (checked above), so the first state carries
        # a concrete space.  Reading it directly keeps the layout non-optional
        # instead of going through the ``StateSpace | None`` property that only
        # exists to describe empty results.
        space = self.states[0].space
        return MultiVariableState(space, space.unpack(blended))

    @property
    def space(self) -> StateSpace | None:
        """Layout of the predicted states, or ``None`` when there are none."""
        return self.states[0].space if self.states else None

    @property
    def n_rebases(self) -> int:
        """Number of steps that were successfully anchored to ground truth."""
        return sum(1 for entry in self.rebase_log if entry.get("rebased"))

    @property
    def trajectory(self) -> dict[str, np.ndarray]:
        """Per-variable trajectories of shape ``(n_steps, size)``.

        Returns an empty mapping when the result holds no states.
        """
        space = self.space
        if space is None:
            return {}
        return {
            spec.name: np.stack(
                [state[spec.name] for state in self.states], axis=0
            ).astype(np.float32, copy=False)
            for spec in space.specs
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly summary of the run."""
        return {
            "n_steps": len(self),
            "regime": self.regime,
            "rebase_count": self.n_rebases,
        }

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> MultiVariableState:
        return self.states[idx]

    def __iter__(self):
        return iter(self.states)


# --------------------------------------------------------------------------- #
# rollout
# --------------------------------------------------------------------------- #


def _predict_packed(
    model: Any, packed: np.ndarray, space: StateSpace
) -> np.ndarray:
    """Return the model output for *packed* as one flat ``float32`` vector.

    Models that expose :meth:`predict` returning a per-variable mapping are
    repacked through *space*, so both interfaces reduce to the packed contract
    that :class:`~flopy_surrogate.core.state.StateSpace` defines.  Packing by
    variable name rather than by dict order is deliberate: a mapping returned
    in a different order would otherwise land in the wrong variables silently.
    """
    if hasattr(model, "predict"):
        out = model.predict(packed)
        if isinstance(out, Mapping):
            return space.pack(out)
        return np.asarray(out, dtype=np.float32).reshape(-1)
    if hasattr(model, "forward"):
        tensor = model.forward(np.asarray(packed, dtype=np.float32))
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().cpu().numpy()
        return np.asarray(tensor, dtype=np.float32).reshape(-1)
    raise KeyError(
        f"rollout: model {type(model).__name__} exposes neither predict() "
        "nor forward()"
    )


def _apply_ground_truth(
    state: MultiVariableState,
    ground_truth: np.ndarray,
    space: StateSpace,
) -> MultiVariableState:
    """Merge an environment result into *state*.

    The environments in this package return a **state-domain** vector (a flat
    head field), so that is the primary interpretation.  A full packed vector is
    also accepted for environments that emit every variable.

    Raises
    ------
    ValueError
        If the array matches neither the state width nor the full width.
    """
    array = np.asarray(ground_truth, dtype=np.float32).reshape(-1)
    if array.size == space.state_size:
        return state.with_values(
            {
                name: array[sl]
                for name, sl in (
                    (spec.name, space.slice_of(spec.name))
                    for spec in space.state_specs
                )
            }
        )
    if array.size == space.total_size:
        return state.with_values(space.unpack(array))
    raise ValueError(
        f"rollout: ground-truth vector has {array.size} elements, expected "
        f"{space.state_size} (state variables) or {space.total_size} (all "
        f"variables) for state space '{space.name}'"
    )


def rollout(
    model: Any,
    space: StateSpace,
    initial_state: MultiVariableState,
    schedule: ForcingSchedule,
    *,
    envelope: TrainingEnvelope | None = None,
    env: Any | None = None,
) -> ScenarioResult:
    """Run a forcing-aware transient rollout and report its regime.

    At every timestep the model is queried with the current packed state, the
    **parameter slice of the prediction is replaced** by the schedule's
    prescribed forcing, and the result becomes the next state.

    Parameters
    ----------
    model : BaseSurrogateModel
        Trained surrogate.  Must expose ``predict(x)`` returning a per-variable
        mapping (or a packed vector), or ``forward(x)`` returning a packed
        vector.  A ``horizon`` attribute, if present, sets the anchoring
        interval.
    space : StateSpace
        Layout of every variable in *initial_state*.
    initial_state : MultiVariableState
        Initial snapshot conforming to *space*.
    schedule : ForcingSchedule
        Prescribed forcing at each timestep.
    envelope : TrainingEnvelope, optional
        Measured training distribution used to classify the regime.  Without
        it the result is conservatively reported as ``extrapolation``, because
        the distribution was never measured.
    env : Any, optional
        Optional MODFLOW environment for ground-truth anchoring, which is the
        adaptive-rebase concept (roadmap R6.4) applied at scenario scale.  Its
        ``step(n)`` result is merged into the state every ``horizon`` steps.

    Returns
    -------
    ScenarioResult
        Predicted states plus the stated regime and anchoring log.

    Raises
    ------
    ValueError
        If *schedule* does not cover every parameter variable of *space*, has no
        timesteps, or the model emits the wrong number of values.

    Notes
    -----
    A failing ground-truth step is **not** raised: anchoring is best effort, so
    the failure is logged and recorded as ``{"rebased": False}`` and the rollout
    continues on the surrogate prediction alone.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.multivariate import MultiVariablePredictor
    >>> from flopy_surrogate.core.state import (
    ...     MultiVariableState,
    ...     StateSpace,
    ...     VariableSpec,
    ... )
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(1, 2, 2)),
    ...     VariableSpec("pumping", 4, domain="parameter"),
    ... ])
    >>> model = MultiVariablePredictor(
    ...     space, arch="mlp", arch_kwargs={"hidden_dims": (8,)},
    ... )
    >>> initial = MultiVariableState(space, {
    ...     "head": np.zeros(4, dtype="float32"),
    ...     "pumping": np.zeros(4, dtype="float32"),
    ... })
    >>> sched = ForcingSchedule(
    ...     {"pumping": np.zeros((2, 4), dtype="float32")}, space=space,
    ... )
    >>> env_box = TrainingEnvelope(
    ...     mins={"pumping": np.zeros(4, dtype="float32")},
    ...     maxs={"pumping": np.full(4, 10.0, dtype="float32")},
    ... )
    >>> result = rollout(model, space, initial, sched, envelope=env_box)
    >>> len(result)
    2
    >>> result.regime
    'interpolation'
    """
    if not isinstance(space, StateSpace):
        raise TypeError(
            f"rollout expects a StateSpace, got {type(space).__name__}"
        )
    if not isinstance(initial_state, MultiVariableState):
        raise TypeError(
            "rollout expects a MultiVariableState for initial_state, got "
            f"{type(initial_state).__name__}"
        )
    if not isinstance(schedule, ForcingSchedule):
        raise TypeError(
            f"rollout expects a ForcingSchedule, got {type(schedule).__name__}"
        )
    missing = [name for name in _parameter_names(space) if name not in schedule]
    if missing:
        raise ValueError(
            f"rollout: schedule is missing parameter variable(s) {missing}"
        )
    if schedule.n_steps < 1:
        raise ValueError("rollout: schedule has no timesteps")

    regime = classify_regime(schedule, envelope)
    horizon = max(int(getattr(model, "horizon", 1) or 1), 1)

    current = initial_state.copy()
    states: list[MultiVariableState] = []
    rebase_log: list[dict[str, Any]] = []

    for step in range(schedule.n_steps):
        predicted = _predict_packed(model, current.vector, space)
        if predicted.size != space.total_size:
            raise ValueError(
                f"rollout: model produced {predicted.size} values at step "
                f"{step}, expected {space.total_size} for state space "
                f"'{space.name}'"
            )
        next_state = MultiVariableState(space, space.unpack(predicted))
        # Forcing is prescribed, not predicted: the user controls it.
        next_state = next_state.with_values(schedule.at_step(step))

        if env is not None and (step + 1) % horizon == 0:
            try:
                ground_truth = env.step(n=horizon)
                if isinstance(ground_truth, tuple):
                    ground_truth = ground_truth[0]
                next_state = _apply_ground_truth(
                    next_state, ground_truth, space
                )
                rebase_log.append({"step": step, "rebased": True})
            except Exception as exc:  # anchoring is best effort; keep rolling
                logger.warning(
                    "rollout: ground-truth anchoring failed at step %d: %s",
                    step,
                    exc,
                )
                rebase_log.append({"step": step, "rebased": False})

        states.append(next_state)
        current = next_state

    return ScenarioResult(
        states=states, regime=regime, rebase_log=rebase_log, times=schedule.times
    )


__all__ = [
    "ForcingSchedule",
    "REGIME_EXTRAPOLATION",
    "REGIME_INTERPOLATION",
    "REGIME_MIXED",
    "REGIMES",
    "ScenarioResult",
    "TrainingEnvelope",
    "classify_regime",
    "rollout",
]
