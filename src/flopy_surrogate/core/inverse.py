"""Inverse modelling, calibration and parameter uncertainty (roadmap R8.4).

Roadmap item **R8.4** records that ``EnsembleSurrogate.predict_with_uncertainty``
and ``DeepEnsemble.predict_uncertainty`` already quantify prediction spread, but
that *"no inverse, optimisation or observation-mismatch machinery exists in the
project today, so this capability is new scope."*

This module supplies that layer.  It answers the inverse question -- *which
parameter field reproduces these observations?* -- and then propagates the
resulting parameter uncertainty into prediction uncertainty.  That is a
different quantity from ensemble spread: ensemble spread measures disagreement
between network members, whereas this measures how much the predicted state
moves when the unknown parameters move.

Design constraints observed:

* **pure NumPy and torch** -- no new dependency.  Calibration uses :mod:`torch`
  autograd through the surrogate's differentiable ``forward``, and sensitivities
  use central finite differences,
* **no invented physics** -- which variables are unknowns, which locations are
  observed and what the bounds are all come from the caller,
* **backward compatible** -- nothing existing changes; this module only reads
  :class:`~flopy_surrogate.core.state.StateSpace` layouts,
* **per-variable reporting** -- misfit is reported per observed variable, so a
  well fitted head field cannot hide an unfitted concentration field.

Examples
--------
>>> import numpy as np
>>> from flopy_surrogate.core.inverse import (
...     CalibrationSpace,
...     FreeParameter,
...     Observation,
...     ObservationSet,
... )
>>> from flopy_surrogate.core.state import StateSpace, VariableSpec
>>> space = StateSpace([
...     VariableSpec("head", 4, shape=(2, 2), units="m"),
...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
... ])
>>> observations = ObservationSet(space, [Observation("head", [0, 3], [1.0, 2.0])])
>>> (len(observations), observations.variables)
(2, ('head',))
>>> calibration = CalibrationSpace(space, [FreeParameter("conductivity", 0.0, 10.0)])
>>> (calibration.names, calibration.size)
(('conductivity',), 4)
>>> calibration.initial_vector().tolist()
[0.0, 0.0, 0.0, 0.0]
>>> calibration.bounds()[1].tolist()
[10.0, 10.0, 10.0, 10.0]
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from flopy_surrogate.core.state import MultiVariableState, StateSpace

logger = logging.getLogger(__name__)

#: Floor used when dividing by a misfit, a variance or a bound width.
_EPS = 1e-12
_BACKTRACKS = 20


def _finite_array(owner: str, what: str, value: Any) -> np.ndarray:
    """Return *value* as a flattened ``float64`` array of finite numbers.

    Raises
    ------
    ValueError
        If the result is empty, non-numeric or contains a non-finite value.
    """
    try:
        array = np.array(value, dtype=np.float64, copy=True).reshape(-1)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{owner}.{what}: values are not numeric") from error
    if array.size < 1:
        raise ValueError(f"{owner}.{what}: expected at least one value")
    if not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{owner}.{what}: values must be finite")
    return array


def _broadcast(values: Any, size: int, owner: str, what: str) -> np.ndarray:
    """Return *values* as exactly *size* finite numbers, broadcasting a scalar.

    A single value describes every cell of a parameter field, so one number can
    bound a whole field while a per-cell array is also accepted.

    Raises
    ------
    ValueError
        If the result is neither one value nor *size* values.
    """
    array = _finite_array(owner, what, values)
    if array.size == 1:
        return np.full(size, float(array[0]), dtype=np.float64)
    if array.size != size:
        raise ValueError(
            f"{owner}.{what}: expected a scalar or {size} values, got {array.size}"
        )
    return array


def _full_values(space: StateSpace, source: Any) -> dict[str, np.ndarray]:
    """Return the complete per-variable layout of *source* over *space*.

    Accepts a :class:`~flopy_surrogate.core.state.MultiVariableState`, a mapping
    of variable name to array, or a flat packed vector.

    Raises
    ------
    TypeError
        If *source* is none of those.
    KeyError
        If a variable of *space* is missing or *source* holds an unknown name.
    ValueError
        On a size mismatch.
    """
    if isinstance(source, MultiVariableState):
        values = {name: np.asarray(source[name]).reshape(-1) for name in source.names}
    elif isinstance(source, Mapping):
        values = {name: np.asarray(array).reshape(-1) for name, array in source.items()}
    elif isinstance(source, np.ndarray) and source.ndim == 1:
        values = {name: np.asarray(a).reshape(-1) for name, a in space.unpack(source).items()}
    else:
        raise TypeError(
            "expected a MultiVariableState, a per-variable mapping or a flat "
            f"packed vector, got {type(source).__name__}"
        )

    missing = sorted(name for name in space.names if name not in values)
    if missing:
        raise KeyError(f"expected values for variable(s) {missing}")
    unknown = sorted(name for name in values if name not in space)
    if unknown:
        raise KeyError(f"unknown variable(s) {unknown}")
    for name, array in values.items():
        size = space.dim_of(name)
        if array.size != size:
            raise ValueError(
                f"variable '{name}' has {array.size} values, expected {size}"
            )
    return values


# --------------------------------------------------------------------------- #
# observations
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Observation:
    """One set of measured values at known locations of one variable.

    Parameters
    ----------
    variable : str
        Name of the observed variable, for example ``"head"``.
    indices : sequence of int
        Locations **inside that variable's flattened field**, not inside the
        packed state vector.  Negative indices are rejected, because an index
        that could silently mean two different cells is worse than an error.
    values : sequence of float
        Measured values, one per index.
    weight : float
        Positive multiplier on this observation's residual.  Use ``1 / sigma``
        to express a measurement uncertainty.  Default ``1.0``.
    name : str, optional
        Human-readable label for reporting.
    step : int, optional
        Index of the timestep this observation refers to.  ``None`` marks a
        snapshot observation, which an :class:`ObservationSet` can address
        directly.  A non-``None`` step marks a **temporal** observation and
        must be grouped with ``TransientObservationSet``: a flat set describes
        one snapshot, so a step on it would be silently ignored.

    Raises
    ------
    ValueError
        On an empty name, empty or non-integer indices, mismatched lengths,
        non-finite values, a non-positive weight, an empty label, or a step
        that is not a non-negative integer.

    Examples
    --------
    >>> obs = Observation("head", [0, 2], [1.0, 2.5], weight=2.0, name="well A")
    >>> (obs.variable, obs.size, obs.weight, obs.label())
    ('head', 2, 2.0, 'well A')
    >>> Observation("head", [1], [0.5]).label()
    'head[1]'
    >>> Observation("head", [1], [0.5]).step is None
    True
    >>> Observation("head", [1], [0.5], step=3).step
    3
    >>> Observation("head", [1], [0.5], step=1.5)
    Traceback (most recent call last):
        ...
    ValueError: Observation 'head': step must be a non-negative integer or None, got 1.5
    """

    variable: str
    indices: Sequence[int]
    values: Sequence[float]
    weight: float = 1.0
    name: str | None = None
    step: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.variable, str) or not self.variable.strip():
            raise ValueError("Observation.variable must be a non-empty string")
        if self.name is not None and not str(self.name).strip():
            raise ValueError("Observation.name must be a non-empty string when given")
        object.__setattr__(self, "variable", self.variable.strip())

        try:
            indices = np.asarray(self.indices, dtype=np.int64).reshape(-1)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Observation '{self.variable}': indices are not integer-like"
            ) from error
        if indices.size < 1:
            raise ValueError(
                f"Observation '{self.variable}': at least one index is required"
            )
        if np.any(indices < 0):
            raise ValueError(
                f"Observation '{self.variable}': indices must be non-negative, "
                f"got {indices[indices < 0].tolist()}"
            )
        values = _finite_array(f"Observation '{self.variable}'", "values", self.values)
        if values.size != indices.size:
            raise ValueError(
                f"Observation '{self.variable}': {values.size} values for "
                f"{indices.size} indices"
            )
        object.__setattr__(self, "indices", tuple(int(i) for i in indices))
        object.__setattr__(self, "values", values)

        weight = float(self.weight)
        if not np.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                f"Observation '{self.variable}': weight must be a positive "
                f"finite number, got {self.weight!r}"
            )
        object.__setattr__(self, "weight", weight)

        if self.step is not None:
            # Refused rather than coerced: ``int(1.5)`` would silently become
            # ``1`` and point the caller at a timestep they never asked for,
            # which is the same reasoning that rejects a negative index.
            # ``bool`` is excluded because it is an ``int`` subclass and
            # ``step=True`` would quietly mean timestep one.
            if isinstance(self.step, bool) or not isinstance(
                self.step, (int, np.integer)
            ):
                raise ValueError(
                    f"Observation '{self.variable}': step must be a "
                    f"non-negative integer or None, got {self.step!r}"
                )
            if int(self.step) < 0:
                raise ValueError(
                    f"Observation '{self.variable}': step must be a "
                    f"non-negative integer or None, got {self.step!r}"
                )
            object.__setattr__(self, "step", int(self.step))

    @property
    def size(self) -> int:
        """Number of measured values in this observation."""
        return int(np.asarray(self.indices).size)

    def label(self) -> str:
        """Return the display label, falling back to ``variable[index]``."""
        if self.name is not None:
            return str(self.name)
        return f"{self.variable}[{self.indices[0]}]"


def _observation_entry(entry: Observation) -> dict[str, Any]:
    """Return the JSON-friendly description of one observation.

    The ``step`` key is **omitted** for a snapshot observation, so a payload
    written before the time axis existed round-trips byte-for-byte instead of
    gaining a ``step: null`` field that a strict reader would reject.
    """
    payload: dict[str, Any] = {
        "variable": entry.variable,
        "indices": list(entry.indices),
        "values": [float(v) for v in entry.values],
        "weight": float(entry.weight),
        "name": entry.name,
    }
    if entry.step is not None:
        payload["step"] = int(entry.step)
    return payload


@dataclass
class _Group:
    """Precomputed extraction data for one observed variable."""

    name: str
    positions: np.ndarray
    local: np.ndarray


class ObservationSet:
    """Measured values at known locations of one or more variables.

    The set precomputes the packed-vector offset of every measured value, so a
    residual costs one gather instead of repeated slicing.  Weights turn into a
    negative log-likelihood when set to ``1 / sigma``, which is what makes a
    mixed head-and-concentration calibration a single weighted objective.

    Parameters
    ----------
    space : StateSpace
        Layout the observations refer to.
    observations : sequence of Observation
        At least one observation.

    Raises
    ------
    TypeError
        If *space* is not a :class:`StateSpace` or an entry is not an
        :class:`Observation`.
    KeyError
        If an observation names a variable the space does not contain.
    ValueError
        If the set is empty, an index lies outside its variable, or an entry
        carries a ``step``.  A temporal entry belongs in
        ``TransientObservationSet``, because this class describes one
        snapshot only.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> obs = ObservationSet(space, [Observation("head", [0, 3], [1.0, 2.0])])
    >>> (len(obs), obs.variables, obs.n_observations)
    (2, ('head',), 2)
    >>> obs.offsets.tolist()
    [0, 3]
    >>> obs.targets.tolist()
    [1.0, 2.0]
    >>> misfit = obs.misfit({"head": np.array([1.0, 2.0, 3.0, 2.0])})
    >>> round(misfit, 6)
    0.0
    """

    def __init__(self, space: StateSpace, observations: Sequence[Observation]) -> None:
        if not isinstance(space, StateSpace):
            raise TypeError(
                f"ObservationSet: space must be a StateSpace, got {type(space).__name__}"
            )
        entries = list(observations)
        if not entries:
            raise ValueError("ObservationSet: at least one observation is required")
        for entry in entries:
            if not isinstance(entry, Observation):
                raise TypeError(
                    "ObservationSet: expected Observation, got "
                    f"{type(entry).__name__}"
                )

        temporal = sorted({int(o.step) for o in entries if o.step is not None})
        if temporal:
            # A flat set addresses one snapshot, so a step here would be
            # dropped without changing the residual.  Refusing beats that.
            raise ValueError(
                "ObservationSet: it describes a single snapshot, but these "
                f"observations carry step(s) {temporal}; group them with "
                "TransientObservationSet instead"
            )

        unknown = sorted({o.variable for o in entries if o.variable not in space})
        if unknown:
            raise KeyError(f"ObservationSet: unknown variable(s) {unknown}")
        for entry in entries:
            size = space.dim_of(entry.variable)
            outside = [int(i) for i in entry.indices if int(i) >= size]
            if outside:
                raise ValueError(
                    f"Observation '{entry.variable}': index/indices {outside} lie "
                    f"outside a field of size {size}"
                )

        total = sum(int(o.size) for o in entries)
        offsets = np.empty(total, dtype=np.int64)
        weights = np.empty(total, dtype=np.float64)
        groups: dict[str, list[int]] = {}
        locals_: dict[str, list[int]] = {}
        position = 0
        for entry in entries:
            start = int(space.slice_of(entry.variable).start)
            count = int(entry.size)
            offsets[position : position + count] = [start + int(i) for i in entry.indices]
            weights[position : position + count] = float(entry.weight)
            groups.setdefault(entry.variable, []).extend(
                range(position, position + count)
            )
            locals_.setdefault(entry.variable, []).extend(int(i) for i in entry.indices)
            position += count

        self._space = space
        self._observations = tuple(entries)
        self._offsets = offsets
        self._weights = weights
        self._targets = np.concatenate([np.asarray(o.values) for o in entries])
        self._groups = tuple(
            _Group(
                name,
                np.asarray(groups[name], dtype=np.int64),
                np.asarray(locals_[name], dtype=np.int64),
            )
            for name in groups
        )

    # ------------------------------------------------------------------ #
    # description
    # ------------------------------------------------------------------ #
    @property
    def space(self) -> StateSpace:
        """Layout these observations refer to."""
        return self._space

    @property
    def observations(self) -> tuple[Observation, ...]:
        """The observations, in the order they were supplied."""
        return self._observations

    @property
    def n_observations(self) -> int:
        """Total number of measured values."""
        return int(self._offsets.size)

    @property
    def variables(self) -> tuple[str, ...]:
        """Observed variable names, in first-appearance order."""
        return tuple(group.name for group in self._groups)

    @property
    def offsets(self) -> np.ndarray:
        """Packed-vector offset of every measured value."""
        return self._offsets.copy()

    @property
    def weights(self) -> np.ndarray:
        """Per-measurement weight, aligned with :attr:`offsets`."""
        return self._weights.copy()

    @property
    def targets(self) -> np.ndarray:
        """Measured values, aligned with :attr:`offsets`."""
        return self._targets.copy()

    def _gather(self, predicted: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return the weighted residual vector for *predicted*.

        Raises
        ------
        KeyError
            If an observed variable is missing from *predicted*.
        ValueError
            On a size mismatch, or if *predicted* holds unknown variables.
        """
        missing = sorted(name for name in self.variables if name not in predicted)
        if missing:
            raise KeyError(f"predicted values missing for variable(s) {missing}")
        unknown = sorted(name for name in predicted if name not in self._space)
        if unknown:
            raise KeyError(f"predicted values contain unknown variable(s) {unknown}")

        parts: list[np.ndarray] = []
        for group in self._groups:
            field = np.asarray(predicted[group.name], dtype=np.float64).reshape(-1)
            size = int(self._space.dim_of(group.name))
            if field.size != size:
                raise ValueError(
                    f"variable '{group.name}': prediction has {field.size} values, "
                    f"expected {size}"
                )
            residual = field[group.local] - self._targets[self._group_slice(group)]
            parts.append(residual * self._weights[self._group_slice(group)])
        return np.concatenate(parts)

    def _group_slice(self, group: _Group) -> slice:
        """Return where this group's measurements live in the flat arrays."""
        return slice(int(group.positions[0]), int(group.positions[-1]) + 1)

    def residual(self, predicted: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return the weighted residual vector, one entry per measurement."""
        return self._gather(predicted)

    def misfit(self, predicted: Mapping[str, np.ndarray]) -> float:
        """Return ``0.5 * sum(residual ** 2)``, the calibration objective.

        With weights of ``1 / sigma`` this is the negative log-likelihood of
        independent Gaussian measurements up to a constant.
        """
        return float(0.5 * np.sum(self._gather(predicted) ** 2))

    def per_variable(self, predicted: Mapping[str, np.ndarray]) -> dict[str, dict[str, float]]:
        """Report the fit separately for every observed variable.

        A single aggregate misfit is dominated by whichever variable has the
        largest residual, so it cannot answer *how well is the head fitted*.

        Returns
        -------
        dict
            ``{variable: {"n": ..., "rmse": ..., "max_abs": ..., "misfit": ...}}``.
            ``rmse`` and ``misfit`` are measured on the **weighted** residual.
        """
        weighted = self._gather(predicted)
        out: dict[str, dict[str, float]] = {}
        for group in self._groups:
            chunk = weighted[self._group_slice(group)]
            square = chunk**2
            out[group.name] = {
                "n": float(chunk.size),
                "rmse": float(np.sqrt(np.mean(square))) if chunk.size else float("nan"),
                "max_abs": float(np.max(np.abs(chunk))) if chunk.size else float("nan"),
                "misfit": float(0.5 * np.sum(square)),
            }
        return out

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the observation set."""
        return {
            "space": self._space.to_dict(),
            "observations": [_observation_entry(entry) for entry in self._observations],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ObservationSet:
        """Rebuild a set from :meth:`to_dict` output.

        Parameters
        ----------
        payload : mapping
            A previously produced description.
        """
        return cls(
            StateSpace.from_dict(payload["space"]),
            [
                Observation(
                    variable=entry["variable"],
                    indices=list(entry["indices"]),
                    values=list(entry["values"]),
                    weight=entry.get("weight", 1.0),
                    name=entry.get("name"),
                    step=entry.get("step"),
                )
                for entry in payload["observations"]
            ],
        )

    def __len__(self) -> int:
        return self.n_observations

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"ObservationSet(n_observations={self.n_observations}, "
            f"variables={list(self.variables)})"
        )


# --------------------------------------------------------------------------- #
# unknowns
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FreeParameter:
    """One unknown parameter field with optional bounds.

    An unknown is a whole **field**, not a single scalar: a conductivity, a
    recharge distribution or a boundary-condition field.  Bounds broadcast
    across the field, so one number can bound every cell while a per-cell array
    is also accepted.

    Parameters
    ----------
    name : str
        Name of a **parameter-domain** variable of the state space.
    lower : float or sequence of float
        Lower bound.
    upper : float or sequence of float
        Upper bound.
    initial : float or sequence of float, optional
        Starting field.  Defaults to zeros, clipped into the bounds when the
        box does not contain zero.

        A positive-definite parameter such as conductivity has no sensible zero
        default, and an explicit ``initial`` outside the bounds is rejected, so
        the implicit default must obey the same rule.

    Raises
    ------
    ValueError
        On an empty name, non-finite or mismatched bounds, ``lower > upper``, or
        an initial guess outside the bounds.

    Examples
    --------
    >>> fp = FreeParameter("conductivity", 1e-6, 1e-2, initial=1e-4)
    >>> fp.name
    'conductivity'
    >>> fp.lower.tolist(), fp.upper.tolist(), fp.initial.tolist()
    ([1e-06], [0.01], [0.0001])
    >>> FreeParameter("recharge", 0.0, 1.0).initial is None
    True
    """

    name: str
    lower: Any
    upper: Any
    initial: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("FreeParameter.name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())

        lower = _finite_array(f"FreeParameter '{self.name}'", "lower", self.lower)
        upper = _finite_array(f"FreeParameter '{self.name}'", "upper", self.upper)
        if lower.size != upper.size:
            raise ValueError(
                f"FreeParameter '{self.name}': bounds have incompatible sizes "
                f"{lower.size} and {upper.size}"
            )
        if bool(np.any(lower > upper)):
            raise ValueError(
                f"FreeParameter '{self.name}': lower bound exceeds upper bound"
            )
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

        if self.initial is None:
            object.__setattr__(self, "initial", None)
            return
        start = _finite_array(f"FreeParameter '{self.name}'", "initial", self.initial)
        if start.size != lower.size:
            raise ValueError(
                f"FreeParameter '{self.name}': initial has {start.size} values, "
                f"expected {lower.size}"
            )
        if bool(np.any(start < lower)) or bool(np.any(start > upper)):
            raise ValueError(
                f"FreeParameter '{self.name}': initial value lies outside the bounds"
            )
        object.__setattr__(self, "initial", start)


@dataclass(frozen=True)
class _Span:
    """Where one free variable lives in the unknown vector and in the state."""

    name: str
    free: slice
    state: slice


class CalibrationSpace:
    """The unknowns of an inverse problem, with their bounds.

    Parameters
    ----------
    space : StateSpace
        Layout the unknowns are expressed over.
    free : sequence of FreeParameter
        At least one entry, each naming a parameter-domain variable of *space*.

    Raises
    ------
    TypeError
        If *space* is not a :class:`StateSpace` or an entry is not a
        :class:`FreeParameter`.
    KeyError
        If an entry names a variable the space does not contain.
    ValueError
        On an empty set, duplicate names, a state-domain variable or a bound
        that does not match the variable's size.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> cal = CalibrationSpace(space, [FreeParameter("conductivity", 0.0, 5.0)])
    >>> (cal.names, cal.size)
    (('conductivity',), 4)
    >>> cal.initial_vector().tolist()
    [0.0, 0.0, 0.0, 0.0]
    >>> cal.bounds()[1].tolist()
    [5.0, 5.0, 5.0, 5.0]
    >>> packed = space.pack({
    ...     "head": np.arange(4),
    ...     "conductivity": np.arange(4) + 10,
    ... }).astype("float64")
    >>> cal.split(packed)["conductivity"].tolist()
    [10.0, 11.0, 12.0, 13.0]
    >>> positive = CalibrationSpace(
    ...     space, [FreeParameter("k", 2.0, 3.0)],
    ... ) if False else CalibrationSpace(
    ...     StateSpace([
    ...         VariableSpec("head", 4, shape=(2, 2)),
    ...         VariableSpec("k", 4, shape=(2, 2), domain="parameter"),
    ...     ]),
    ...     [FreeParameter("k", 2.0, 3.0)],
    ... )
    >>> positive.initial_vector().tolist()
    [2.0, 2.0, 2.0, 2.0]
    """

    def __init__(
        self, space: StateSpace, free: Sequence[FreeParameter] = ()
    ) -> None:
        if not isinstance(space, StateSpace):
            raise TypeError(
                f"CalibrationSpace: space must be a StateSpace, got "
                f"{type(space).__name__}"
            )
        entries = list(free)
        if not entries:
            raise ValueError("CalibrationSpace: at least one free parameter is required")
        for entry in entries:
            if not isinstance(entry, FreeParameter):
                raise TypeError(
                    "CalibrationSpace: expected FreeParameter, got "
                    f"{type(entry).__name__}"
                )

        names = [entry.name for entry in entries]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"CalibrationSpace: duplicate free parameter(s) {duplicates}")
        for entry in entries:
            if entry.name not in space:
                raise KeyError(f"CalibrationSpace: unknown variable '{entry.name}'")
            if not space[entry.name].is_parameter:
                raise ValueError(
                    f"CalibrationSpace: '{entry.name}' is a state-domain variable; "
                    f"only parameter-domain variables can be unknowns"
                )

        self._space = space
        self._free = tuple(entries)
        spans: list[_Span] = []
        lower_parts: list[np.ndarray] = []
        upper_parts: list[np.ndarray] = []
        init_parts: list[np.ndarray] = []
        cursor = 0
        for entry in entries:
            size = int(space.dim_of(entry.name))
            lower = _broadcast(entry.lower, size, f"CalibrationSpace '{entry.name}'", "lower")
            upper = _broadcast(entry.upper, size, f"CalibrationSpace '{entry.name}'", "upper")
            if entry.initial is None:
                # Zeros is the documented default, but it is not always inside
                # the bounds, and a box that excludes zero is ordinary for a
                # positive-definite parameter such as conductivity.  An explicit
                # ``initial`` outside the bounds is rejected, so the implicit
                # default has to obey the same rule: ``run`` clips only its
                # steps, never the starting point, so an out-of-box default
                # could otherwise be returned as the calibrated answer.
                start = np.clip(np.zeros(size, dtype=np.float64), lower, upper)
            else:
                start = _broadcast(
                    entry.initial, size, f"CalibrationSpace '{entry.name}'", "initial"
                )
            spans.append(
                _Span(entry.name, slice(cursor, cursor + size), space.slice_of(entry.name))
            )
            cursor += size
            lower_parts.append(lower)
            upper_parts.append(upper)
            init_parts.append(start)

        self._spans = tuple(spans)
        self._lower = np.concatenate(lower_parts)
        self._upper = np.concatenate(upper_parts)
        self._initial = np.concatenate(init_parts)

    # ------------------------------------------------------------------ #
    # description
    # ------------------------------------------------------------------ #
    @property
    def space(self) -> StateSpace:
        """Layout the unknowns are expressed over."""
        return self._space

    @property
    def free(self) -> tuple[FreeParameter, ...]:
        """The free-parameter definitions, in order."""
        return self._free

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the unknown variables, in order."""
        return tuple(span.name for span in self._spans)

    @property
    def size(self) -> int:
        """Total number of unknown values."""
        return int(self._lower.size)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` bounds over the unknown vector."""
        return self._lower.copy(), self._upper.copy()

    def initial_vector(self) -> np.ndarray:
        """Return the starting guess over the unknown vector."""
        return self._initial.copy()

    def spans(self) -> tuple[tuple[str, slice, slice], ...]:
        """Return ``(name, free_slice, state_slice)`` for every unknown."""
        return tuple((span.name, span.free, span.state) for span in self._spans)

    # ------------------------------------------------------------------ #
    # vector assembly
    # ------------------------------------------------------------------ #
    def apply(self, state: Any, values: Any) -> np.ndarray:
        """Return a packed state vector with the unknown slices replaced.

        Parameters
        ----------
        state : MultiVariableState, mapping or packed vector
            Base state supplying every variable of the space.
        values : array-like
            Unknown vector of length :attr:`size`.

        Returns
        -------
        np.ndarray
            ``float32`` packed vector.

        Raises
        ------
        ValueError
            If *values* has the wrong length.
        """
        data = np.asarray(values, dtype=np.float64).reshape(-1)
        if data.size != self.size:
            raise ValueError(
                f"apply(): expected {self.size} unknown values, got {data.size}"
            )
        packed = self._space.pack(_full_values(self._space, state))
        out = np.asarray(packed, dtype=np.float32).reshape(-1)
        for span in self._spans:
            out[span.state] = data[span.free].astype(np.float32)
        return out

    def split(self, packed: Any) -> dict[str, np.ndarray]:
        """Return each unknown variable read back from a packed state vector.

        Raises
        ------
        ValueError
            If the vector length does not match the state space.
        """
        unpacked = self._space.unpack(np.asarray(packed, dtype=np.float64).reshape(-1))
        return {name: unpacked[name] for name in self.names}

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the unknowns."""
        return {
            "space": self._space.to_dict(),
            "free": [
                {
                    "name": entry.name,
                    "lower": entry.lower.tolist(),
                    "upper": entry.upper.tolist(),
                    "initial": None if entry.initial is None else entry.initial.tolist(),
                }
                for entry in self._free
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CalibrationSpace:
        """Rebuild unknowns from :meth:`to_dict` output.

        Parameters
        ----------
        payload : mapping
            A previously produced description.
        """
        return cls(
            StateSpace.from_dict(payload["space"]),
            [
                FreeParameter(
                    name=entry["name"],
                    lower=entry["lower"],
                    upper=entry["upper"],
                    initial=entry.get("initial"),
                )
                for entry in payload["free"]
            ],
        )

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"CalibrationSpace(names={list(self.names)}, size={self.size})"


# --------------------------------------------------------------------------- #
# evaluation helpers
# --------------------------------------------------------------------------- #
def _model_device(model: Any) -> torch.device:
    """Return the device *model* runs on, defaulting to CPU."""
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        for param in parameters():
            return param.device
    return torch.device("cpu")


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of a calibration run.

    Parameters
    ----------
    vector : np.ndarray
        Calibrated unknown vector.
    misfit : float
        Final objective value, ``0.5 * sum(weighted residual ** 2)``.
    per_variable : dict
        Per-observed-variable fit from
        :meth:`ObservationSet.per_variable`.
    iterations : int
        Number of optimisation steps taken.
    converged : bool
        Whether the run met its convergence tolerance.
    message : str
        Human-readable summary of the outcome.

    Attributes
    ----------
    space : CalibrationSpace
        Unknowns this result is expressed over.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> cal = CalibrationSpace(space, [FreeParameter("conductivity", 0.0, 5.0)])
    >>> result = CalibrationResult(
    ...     cal, np.array([1.0, 2.0, 3.0, 4.0]), 0.25, {"head": {"rmse": 0.5}}, 3, True, "ok"
    ... )
    >>> (result.converged, result.iterations)
    (True, 3)
    >>> result.parameters()["conductivity"].tolist()
    [1.0, 2.0, 3.0, 4.0]
    """

    space: CalibrationSpace
    vector: np.ndarray
    misfit: float
    per_variable: dict[str, dict[str, float]]
    iterations: int = 0
    converged: bool = False
    message: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.space, CalibrationSpace):
            raise TypeError(
                f"CalibrationResult.space must be a CalibrationSpace, got "
                f"{type(self.space).__name__}"
            )
        object.__setattr__(
            self, "vector", np.asarray(self.vector, dtype=np.float64).reshape(-1)
        )
        if self.vector.size != self.space.size:
            raise ValueError(
                f"CalibrationResult.vector has {self.vector.size} values, expected "
                f"{self.space.size}"
            )
        misfit = float(self.misfit)
        if not np.isfinite(misfit):
            raise ValueError("CalibrationResult.misfit must be finite")
        object.__setattr__(self, "misfit", misfit)

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the calibrated variables, in space order."""
        return self.space.names

    def parameters(self) -> dict[str, np.ndarray]:
        """Return each calibrated variable as an independent array copy."""
        return {name: self.vector[free].copy() for name, free, _ in self.space.spans()}

    def state(self, base: Any) -> MultiVariableState:
        """Return a :class:`MultiVariableState` over *base* with calibrated unknowns.

        Parameters
        ----------
        base : MultiVariableState or mapping
            Base state supplying the variables that are not unknowns.
        """
        packed = self.space.apply(base, self.vector)
        return MultiVariableState(self.space.space, self.space.space.unpack(packed))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the result."""
        return {
            "space": self.space.to_dict(),
            "vector": self.vector.tolist(),
            "misfit": float(self.misfit),
            "per_variable": {k: dict(v) for k, v in self.per_variable.items()},
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
            "message": str(self.message),
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> tuple[CalibrationSpace, CalibrationResult]:
        """Rebuild a result from :meth:`to_dict` output.

        Returns
        -------
        tuple
            ``(CalibrationSpace, CalibrationResult)`` -- the space is returned
            alongside because named parameter arrays are only meaningful with
            the layout they came from.
        """
        space = CalibrationSpace.from_dict(payload["space"])
        return space, CalibrationResult(
            space=space,
            vector=payload["vector"],
            misfit=float(payload["misfit"]),
            per_variable={
                k: dict(v) for k, v in payload.get("per_variable", {}).items()
            },
            iterations=int(payload.get("iterations", 0)),
            converged=bool(payload.get("converged", False)),
            message=str(payload.get("message", "")),
        )

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"CalibrationResult(misfit={self.misfit:.6g}, "
            f"iterations={self.iterations}, converged={self.converged})"
        )


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
@contextmanager
def _eval_mode(model: object) -> Iterator[None]:
    """Evaluate *model* in ``eval`` mode, restoring its previous mode after.

    Calibration must not leave the caller's surrogate mutated.  A freshly
    constructed model defaults to ``train=True`` and
    :class:`~flopy_surrogate.models.mlp.MLPHeadPredictor` contains
    :class:`torch.nn.Dropout`, so an un-restored ``eval()`` would silently
    change every later prediction -- including the gradient itself.  This
    mirrors ``core.transfer._inference`` minus its ``no_grad``, because
    :meth:`Calibrator._loss_grad` differentiates through the model.
    """
    was_training = bool(getattr(model, "training", False))
    setter = getattr(model, "eval", None)
    if callable(setter):
        setter()
    try:
        yield
    finally:
        restorer = getattr(model, "train", None)
        if callable(restorer):
            restorer(was_training)


def _assemble(space: CalibrationSpace, base: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Concatenate *values* into a differentiable packed state tensor.

    The unknown slices are interleaved with the fixed state slices, so the
    packed vector is rebuilt piece by piece rather than by index assignment.
    Only *values* carries a gradient, so :func:`torch.cat` propagates it
    without touching the base state.
    """
    pieces: list[torch.Tensor] = []
    cursor = 0
    for _, free, state in space.spans():
        start = int(state.start)
        if start > cursor:
            pieces.append(base[:, cursor:start])
        pieces.append(values[free])
        cursor = int(state.stop)
    if base.shape[1] > cursor:
        pieces.append(base[:, cursor:])
    return torch.cat(pieces, dim=1)


class Calibrator:
    """Fit unknown parameter fields to observations by projected gradient descent.

    Each step differentiates the misfit with respect to the unknown vector
    through the surrogate's :meth:`forward`, takes a gradient step and then
    clamps back into the bounds.  Clamping rather than reparameterising keeps
    every reported value in physical units -- a logit transform would return
    numbers that are no longer conductivities.

    The surrogate's own weights stay frozen: only the unknown vector carries a
    gradient, so this calibrates parameters against a fixed trained model.

    Parameters
    ----------
    model : Any
        Surrogate exposing ``forward(x)`` returning a packed vector.
    observations : ObservationSet
        Measured values to fit.
    calibration : CalibrationSpace
        Unknowns to solve for.
    base_state : MultiVariableState or mapping or packed vector
        State supplying every variable that is not an unknown.
    learning_rate : float
        Step size in units of misfit gradient.  Default ``0.05``.
    max_iter : int
        Maximum number of steps.  Default ``200``.
    tol : float
        Relative misfit improvement below which the run is converged.
        Default ``1e-8``.

    Raises
    ------
    TypeError
        If *observations*/*calibration* are the wrong type or *model* has no
        differentiable ``forward``.
    ValueError
        If the two spaces disagree, the base state is incomplete or a
        solver setting is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> from flopy_surrogate.models.mlp import MLPHeadPredictor
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> model = MLPHeadPredictor(8, 8, hidden_dims=(8,))
    >>> observations = ObservationSet(space, [Observation("head", [0, 3], [0.0, 1.0])])
    >>> calibration = CalibrationSpace(space, [FreeParameter("conductivity", -1.0, 1.0)])
    >>> cal = Calibrator(model, observations, calibration, np.zeros(8, dtype="float32"))
    >>> cal.size, cal.calibration.size
    (4, 4)
    >>> cal.misfit(cal.calibration.initial_vector()) >= 0.0
    True
    """

    def __init__(
        self,
        model: Any,
        observations: ObservationSet,
        calibration: CalibrationSpace,
        base_state: Any,
        *,
        learning_rate: float = 0.05,
        max_iter: int = 200,
        tol: float = 1e-8,
    ) -> None:
        if not isinstance(observations, ObservationSet):
            raise TypeError(
                "Calibrator: observations must be an ObservationSet, got "
                f"{type(observations).__name__}"
            )
        if not isinstance(calibration, CalibrationSpace):
            raise TypeError(
                "Calibrator: calibration must be a CalibrationSpace, got "
                f"{type(calibration).__name__}"
            )
        if observations.space.to_dict() != calibration.space.to_dict():
            raise ValueError(
                "Calibrator: observations and calibration refer to different "
                "state spaces"
            )
        if not hasattr(model, "forward"):
            raise TypeError(
                f"{type(model).__name__}: calibration needs a differentiable "
                "forward(x); BaseSurrogateModel defines no predict()"
            )

        lr = float(learning_rate)
        if not np.isfinite(lr) or lr <= 0.0:
            raise ValueError(
                f"Calibrator: learning_rate must be a positive finite number, "
                f"got {learning_rate!r}"
            )
        if int(max_iter) < 1:
            raise ValueError(f"Calibrator: max_iter must be >= 1, got {max_iter!r}")
        tolerance = float(tol)
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(
                f"Calibrator: tol must be a non-negative finite number, got {tol!r}"
            )

        self._model = model
        self._observations = observations
        self._calibration = calibration
        self._learning_rate = lr
        self._max_iter = int(max_iter)
        self._tol = tolerance

        values = _full_values(calibration.space, base_state)
        packed = calibration.space.pack(values)
        self._base_values = values
        base_array = np.atleast_2d(np.asarray(packed, dtype=np.float32))
        self._base = torch.from_numpy(base_array).to(_model_device(model))
        lower, upper = calibration.bounds()
        self._lower = torch.as_tensor(lower, dtype=torch.float32, device=self._base.device)
        self._upper = torch.as_tensor(upper, dtype=torch.float32, device=self._base.device)
        self._offsets = torch.as_tensor(
            observations.offsets, dtype=torch.long, device=self._base.device
        )
        self._targets = torch.as_tensor(
            observations.targets, dtype=torch.float32, device=self._base.device
        )
        self._weights = torch.as_tensor(
            observations.weights, dtype=torch.float32, device=self._base.device
        )

    # ------------------------------------------------------------------ #
    # description
    # ------------------------------------------------------------------ #
    @property
    def model(self) -> Any:
        """The surrogate being calibrated against."""
        return self._model

    @property
    def observations(self) -> ObservationSet:
        """Observations being fitted."""
        return self._observations

    @property
    def calibration(self) -> CalibrationSpace:
        """Unknowns being solved for."""
        return self._calibration

    @property
    def size(self) -> int:
        """Number of unknown values."""
        return self._calibration.size

    # ------------------------------------------------------------------ #
    # objective
    # ------------------------------------------------------------------ #
    def misfit(self, vector: Any) -> float:
        """Return the misfit of *vector*, measured through the surrogate.

        Parameters
        ----------
        vector : array-like
            Unknown vector of length :attr:`size`.

        Raises
        ------
        ValueError
            If the length is wrong or the misfit is not finite.
        """
        return float(self._loss_grad(np.asarray(vector, dtype=np.float64).reshape(-1))[0])

    def _loss_grad(self, vector: np.ndarray) -> tuple[float, np.ndarray]:
        """Return ``(misfit, gradient)`` at *vector*.

        Raises
        ------
        ValueError
            If the length is wrong.
        """
        if vector.size != self._calibration.size:
            raise ValueError(
                f"expected {self._calibration.size} unknown values, got "
                f"{vector.size}"
            )
        with _eval_mode(self._model):
            # Built 2-D at creation so it stays a *leaf* tensor and actually
            # receives .grad -- reshaping afterwards would make it non-leaf
            # and silently leave values.grad as None.
            values = torch.tensor(
                np.asarray(vector, dtype=np.float32).reshape(1, -1),
                device=self._base.device,
                requires_grad=True,
            )
            packed = _assemble(self._calibration, self._base, values)
            out = self._model.forward(packed)
            if not torch.is_tensor(out):
                raise TypeError(
                    f"{type(self._model).__name__}: forward must return a tensor, got "
                    f"{type(out).__name__}"
                )
            flat = out.reshape(out.shape[0], -1)[0]
            residual = (flat[self._offsets] - self._targets) * self._weights
            loss = 0.5 * torch.sum(residual**2)
            loss.backward()
            grad = values.grad
            if grad is None:
                raise RuntimeError(
                    f"{type(self._model).__name__}: forward is not differentiable "
                    "with respect to its input, so calibration cannot proceed"
                )
            return (
                float(loss.detach().cpu()),
                grad.detach().cpu().numpy().reshape(-1).astype(np.float64),
            )

    # ------------------------------------------------------------------ #
    # optimisation
    # ------------------------------------------------------------------ #
    def run(self) -> CalibrationResult:
        """Run projected gradient descent and return the calibration.

        Each step takes ``misfit`` downhill and then clamps back into the
        bounds, halving the step until it improves.  The loop stops on the
        first of: a non-finite gradient, no improving step at any scale, the
        convergence tolerance being met, or the iteration budget being
        exhausted.  *Which* one stopped it is reported in
        :attr:`CalibrationResult.message`, because "it stopped" on its own does
        not tell a caller whether to trust the answer.

        Notes
        -----
        :attr:`CalibrationResult.iterations` counts **misfit evaluations**, not
        outer steps: backtracking can evaluate more than once per step.

        Returns
        -------
        CalibrationResult
            Calibrated vector, the misfit **measured at the returned vector**,
            the per-variable fit and the reason the run stopped.

        Raises
        ------
        RuntimeError
            If the surrogate's ``forward`` is not differentiable with respect
            to its input.
        """
        lower, upper = self._calibration.bounds()
        vector = self._calibration.initial_vector()
        best_misfit, grad = self._loss_grad(vector)
        if not np.isfinite(best_misfit):
            logger.warning("calibration: initial misfit is not finite")

        iterations = 0
        converged = False
        message = f"iteration budget exhausted after {self._max_iter} steps"
        for _ in range(self._max_iter):
            if not bool(np.all(np.isfinite(grad))):
                message = "gradient became non-finite; stopped at the last finite iterate"
                break

            # Projected step with backtracking.  A fixed step overshoots
            # whenever the parameters are not already scaled to the misfit,
            # and halting at the first overshoot would leave the calibrator
            # doing nothing at its default learning rate.  Halving until the
            # step improves keeps every accepted step genuinely downhill.
            accepted = False
            alpha = 1.0
            for _ in range(_BACKTRACKS):
                step = np.clip(
                    vector - (alpha * self._learning_rate) * grad, lower, upper
                )
                candidate_misfit, candidate_grad = self._loss_grad(step)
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
            # Only an improving step is accepted, so the returned vector is
            # always the best iterate and best_misfit always describes it.
            vector, best_misfit, grad = step, candidate_misfit, candidate_grad

            if improvement <= self._tol * max(abs(best_misfit), _EPS):
                converged = True
                message = (
                    f"converged after {iterations} steps "
                    f"(relative improvement {improvement:.3g} <= tol {self._tol:g})"
                )
                break

        # ``vector`` is the best accepted iterate, so ``best_misfit`` already
        # describes exactly the vector returned below.
        # Predict from the real base state, so the per-variable fit
        # describes the same state the misfit was measured on.
        predicted = self._predict(
            self._calibration.apply(self._base_values, vector)
        )
        return CalibrationResult(
            space=self._calibration,
            vector=vector,
            misfit=float(best_misfit),
            per_variable=self._observations.per_variable(predicted),
            iterations=iterations,
            converged=converged,
            message=message,
        )

    def _predict(self, packed: np.ndarray) -> dict[str, np.ndarray]:
        """Return per-variable predictions for one packed vector (no gradient).

        Raises
        ------
        TypeError
            If the surrogate cannot be evaluated without a gradient.
        """
        with torch.no_grad(), _eval_mode(self._model):
            out = self._model.forward(
                torch.from_numpy(np.atleast_2d(packed).astype(np.float32)).to(
                    self._base.device
                )
            )
        if not torch.is_tensor(out):
            raise TypeError(
                f"{type(self._model).__name__}: forward must return a tensor, got "
                f"{type(out).__name__}"
            )
        flat = out.detach().cpu().numpy().reshape(-1)
        return {
            name: np.asarray(a, dtype=np.float64).reshape(-1)
            for name, a in self._calibration.space.unpack(flat).items()
        }

    # ------------------------------------------------------------------ #
    # sensitivities
    # ------------------------------------------------------------------ #
    def _flat(self, vector: np.ndarray) -> np.ndarray:
        """Return the predicted packed state in :attr:`StateSpace.names` order.

        :meth:`_predict` returns a mapping, so this concatenates the variables
        back into packed order.  ``StateSpace`` builds both ``names`` and its
        internal spans from the same ordered spec list, which is what makes this
        reconstruction exact; :meth:`jacobian` relies on it to index by packed
        offset.

        Raises
        ------
        TypeError
            If the surrogate cannot be evaluated without a gradient.
        """
        predicted = self._predict(self._calibration.apply(self._base_values, vector))
        return np.concatenate(
            [predicted[name] for name in self._calibration.space.names]
        )

    def jacobian(
        self,
        vector: Any,
        *,
        indices: Any = None,
        step: float = 1e-3,
    ) -> np.ndarray:
        """Return central finite-difference sensitivities ``d(output) / d(unknown)``.

        Parameters
        ----------
        vector : array-like
            Parameter vector the sensitivities are taken at.
        indices : sequence of int, optional
            Packed-state offsets whose sensitivity is wanted.  Defaults to every
            output.  Pass
            :attr:`ObservationSet.offsets` to get the observation Jacobian.
        step : float
            Finite-difference step in parameter units.  Default ``1e-3``.

        Returns
        -------
        np.ndarray
            Shape ``(len(indices), size)``.

        Raises
        ------
        ValueError
            On an invalid step, a wrong-length vector or out-of-range indices.
        TypeError
            If the surrogate cannot be evaluated without a gradient.

        Notes
        -----
        Steps are clipped into the bounds.  When only one side survives the clip
        a **one-sided** difference is taken using the step actually taken, so the
        reported derivative always matches the perturbation that was evaluated.
        A zero-width interval yields an all-zero column: that parameter cannot
        move, so it has no sensitivity.

        This costs ``2 * size + 1`` forward passes.  For a large parameter field
        a coarser *step* does not reduce that cost, so calibrate on a reduced
        unknown set when the field is big.

        Examples
        --------
        >>> import numpy as np
        >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
        >>> from flopy_surrogate.models.mlp import MLPHeadPredictor
        >>> space = StateSpace([
        ...     VariableSpec("head", 4, shape=(2, 2)),
        ...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
        ... ])
        >>> model = MLPHeadPredictor(8, 8, hidden_dims=(8,))
        >>> obs = ObservationSet(space, [Observation("head", [0, 3], [0.0, 1.0])])
        >>> cal = CalibrationSpace(space, [FreeParameter("conductivity", -1.0, 1.0)])
        >>> solver = Calibrator(model, obs, cal, np.zeros(8, dtype="float32"))
        >>> J = solver.jacobian(np.zeros(4), indices=[0, 3])
        >>> J.shape
        (2, 4)
        """
        size = float(step)
        if not np.isfinite(size) or size <= 0.0:
            raise ValueError(
                f"jacobian(): step must be a positive finite number, got {step!r}"
            )
        data = np.asarray(vector, dtype=np.float64).reshape(-1)
        if data.size != self.size:
            raise ValueError(
                f"jacobian(): expected {self.size} unknown values, got {data.size}"
            )

        total = self._calibration.space.total_size
        if indices is None:
            selected = np.arange(total, dtype=np.int64)
        else:
            selected = np.asarray(indices, dtype=np.int64).reshape(-1)
            if selected.size < 1:
                raise ValueError("jacobian(): at least one output index is required")
            if bool(np.any(selected < 0)) or bool(np.any(selected >= total)):
                raise ValueError(
                    f"jacobian(): output indices must lie in [0, {total}), got "
                    f"{selected.tolist()}"
                )

        lower, upper = self._calibration.bounds()
        reference = self._flat(data)[selected]
        out = np.empty((selected.size, data.size), dtype=np.float64)
        for column in range(data.size):
            plus = data.copy()
            minus = data.copy()
            plus[column] = min(data[column] + size, upper[column])
            minus[column] = max(data[column] - size, lower[column])
            forward = float(plus[column] - data[column])
            backward = float(data[column] - minus[column])
            if forward > _EPS and backward > _EPS:
                slope = (self._flat(plus) - self._flat(minus))[selected]
                out[:, column] = slope / (forward + backward)
            elif forward > _EPS:
                out[:, column] = (self._flat(plus)[selected] - reference) / forward
            elif backward > _EPS:
                out[:, column] = (reference - self._flat(minus)[selected]) / backward
            else:
                # Both sides clipped to the same point: the parameter is fixed.
                out[:, column] = 0.0
        return out

    def estimate_posterior(self, result: Any = None, *, ridge: float = 1e-6) -> np.ndarray:
        """Return the estimated parameter covariance from the Gauss-Newton Hessian.

        ``H = J^T J`` at the reported parameters, where *J* is the Jacobian of
        the **observations** -- not of the whole state -- because that is the
        data the parameters are constrained by.  A relative ridge is added so a
        singular *H* still yields a usable covariance, and ``pinv`` is used so a
        rank-deficient problem degrades instead of raising.

        Parameters
        ----------
        result : CalibrationResult, optional
            Parameters to linearise at.  Defaults to a fresh :meth:`run`.
        ridge : float
            Ridge as a fraction of ``max(diag(H))``.  Default ``1e-6``.

        Returns
        -------
        np.ndarray
            Covariance of shape ``(size, size)``.

        Raises
        ------
        ValueError
            If *ridge* is negative.
        """
        fraction = float(ridge)
        if not np.isfinite(fraction) or fraction < 0.0:
            raise ValueError(
                f"estimate_posterior(): ridge must be a non-negative finite "
                f"number, got {ridge!r}"
            )
        if result is None:
            result = self.run()
        if not isinstance(result, CalibrationResult):
            raise TypeError(
                "estimate_posterior(): result must be a CalibrationResult, got "
                f"{type(result).__name__}"
            )
        # The objective is ``0.5 * sum(weighted residual ** 2)``, so its
        # Gauss-Newton Hessian is ``diag(w)^T J^T J diag(w)``.  Scaling the
        # Jacobian rows by the observation weights is that product; omitting it
        # would report the same covariance for a trusted and an untrusted
        # observation.  ``offsets`` and ``weights`` are filled by the same
        # cursor in ``ObservationSet``, so row *i* carries weight *i*.
        jacobian = self.jacobian(result.vector, indices=self._observations.offsets)
        weighted = jacobian * self._observations.weights[:, None]
        hessian = weighted.T @ weighted
        scale = float(np.max(np.diag(hessian))) if hessian.size else 0.0
        hessian = hessian + (fraction * max(scale, _EPS)) * np.eye(hessian.shape[0])
        return np.linalg.pinv(hessian)

    # ------------------------------------------------------------------ #
    # uncertainty propagation
    # ------------------------------------------------------------------ #
    def propagate(
        self, result: Any = None, *, ridge: float = 1e-6
    ) -> PredictionUncertainty:
        """Propagate parameter uncertainty into prediction uncertainty.

        The estimated parameter covariance is pushed through the linearised
        sensitivity of the **whole predicted state**, giving a one-sigma spread
        per predicted element:
        ``std_i = sqrt(diag(J_i Cov J_i^T))``.

        This is a different quantity from ensemble spread.  :meth:`EnsembleSurrogate
        .predict_with_uncertainty` measures disagreement between network
        members; this measures how far the prediction moves when the unknown
        parameters move within their posterior covariance.

        Parameters
        ----------
        result : CalibrationResult, optional
            Calibration to linearise at.  Defaults to a fresh :meth:`run`.
        ridge : float
            Ridge passed to :meth:`estimate_posterior`.  Default ``1e-6``.

        Returns
        -------
        PredictionUncertainty
            Mean state, one-sigma spread, the parameter covariance and the
            spread split per variable.

        Raises
        ------
        TypeError
            If *result* is not a :class:`CalibrationResult`.
        ValueError
            If *ridge* is negative.

        Notes
        -----
        This is a **linearised** estimate: it is reliable near the calibrated
        parameters and increasingly optimistic away from them, because it
        ignores all curvature.  A negative covariance diagonal produced by an
        ill-conditioned :func:`numpy.linalg.pinv` is clamped to zero before the
        square root, so an unstable direction reports zero spread rather than
        ``nan``.

        Examples
        --------
        >>> import numpy as np
        >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
        >>> from flopy_surrogate.models.mlp import MLPHeadPredictor
        >>> space = StateSpace([
        ...     VariableSpec("head", 4, shape=(2, 2)),
        ...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
        ... ])
        >>> model = MLPHeadPredictor(8, 8, hidden_dims=(8,))
        >>> obs = ObservationSet(space, [Observation("head", [0, 3], [0.0, 1.0])])
        >>> cal = CalibrationSpace(space, [FreeParameter("conductivity", -1.0, 1.0)])
        >>> solver = Calibrator(model, obs, cal, np.zeros(8, dtype="float32"))
        >>> unc = solver.propagate(ridge=1e-3)
        >>> unc.mean.shape, unc.std.shape
        ((8,), (8,))
        >>> bool(np.all(unc.std >= 0.0))
        True
        """
        if result is None:
            result = self.run()
        if not isinstance(result, CalibrationResult):
            raise TypeError(
                f"propagate(): result must be a CalibrationResult, got "
                f"{type(result).__name__}"
            )

        covariance = self.estimate_posterior(result, ridge=ridge)
        # ``pinv`` of an ill-conditioned Hessian can leave negative diagonal
        # entries; those directions carry no resolvable information, so their
        # spread is zero rather than ``nan``.
        diagonal = np.diag(covariance)
        covariance = covariance + np.eye(covariance.shape[0]) * float(
            np.sum(np.minimum(diagonal, 0.0))
        )

        jacobian = self.jacobian(result.vector)
        variance = np.einsum("ij,jk,ik->i", jacobian, covariance, jacobian)
        std = np.sqrt(np.maximum(variance, 0.0))
        mean = self._flat(result.vector)

        space = self._calibration.space
        per_variable: dict[str, dict[str, np.ndarray]] = {}
        for name in space.names:
            sl = space.slice_of(name)
            per_variable[name] = {
                "mean": mean[sl].copy(),
                "std": std[sl].copy(),
            }

        return PredictionUncertainty(
            space=self._calibration,
            vector=result.vector.copy(),
            misfit=float(result.misfit),
            mean=mean,
            std=std,
            covariance=covariance,
            per_variable=per_variable,
        )


@dataclass(frozen=True)
class PredictionUncertainty:
    """Prediction spread propagated from parameter uncertainty.

    This is a different quantity from ensemble spread.  :meth:`EnsembleSurrogate
    .predict_with_uncertainty` measures disagreement between network members;
    this measures how far the predicted state moves when the unknown parameters
    move within their estimated posterior covariance.

    Parameters
    ----------
    space : CalibrationSpace
        Unknowns the spread was propagated from.
    vector : np.ndarray
        Parameter vector the linearisation was taken at.
    misfit : float
        Misfit at *vector*, used to scale the noise variance.
    mean : np.ndarray
        Predicted packed state at *vector*.
    std : np.ndarray
        One-sigma spread of the predicted packed state.
    covariance : np.ndarray
        Estimated parameter covariance, shape ``(size, size)``.
    per_variable : dict
        Per-variable ``{"mean": ..., "std": ...}`` arrays.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> cal = CalibrationSpace(space, [FreeParameter("conductivity", 0.0, 5.0)])
    >>> unc = PredictionUncertainty(
    ...     cal, np.ones(4), 0.5, np.arange(4, dtype=float), np.ones(4),
    ...     np.eye(4), {"head": {"mean": np.zeros(4), "std": np.ones(4)}},
    ... )
    >>> unc.mean.tolist()
    [0.0, 1.0, 2.0, 3.0]
    >>> head = unc.per_variable["head"]
    >>> head["std"].shape
    (4,)
    """

    space: CalibrationSpace
    vector: np.ndarray
    misfit: float
    mean: np.ndarray
    std: np.ndarray
    covariance: np.ndarray
    per_variable: dict[str, dict[str, np.ndarray]]

    def __post_init__(self) -> None:
        if not isinstance(self.space, CalibrationSpace):
            raise TypeError(
                "PredictionUncertainty.space must be a CalibrationSpace, got "
                f"{type(self.space).__name__}"
            )
        for name in ("vector", "mean", "std", "covariance"):
            object.__setattr__(
                self, name, np.asarray(getattr(self, name), dtype=np.float64)
            )
        if self.vector.size != self.space.size:
            raise ValueError(
                f"PredictionUncertainty.vector has {self.vector.size} values, "
                f"expected {self.space.size}"
            )
        if self.mean.shape != self.std.shape:
            raise ValueError(
                "PredictionUncertainty: mean and std have different shapes "
                f"{self.mean.shape} and {self.std.shape}"
            )
        if self.covariance.shape != (self.space.size, self.space.size):
            raise ValueError(
                f"PredictionUncertainty.covariance has shape {self.covariance.shape}, "
                f"expected {(self.space.size, self.space.size)}"
            )
        if bool(np.any(self.std < 0.0)):
            raise ValueError("PredictionUncertainty.std must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the uncertainty."""
        return {
            "space": self.space.to_dict(),
            "vector": self.vector.tolist(),
            "misfit": float(self.misfit),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "covariance": self.covariance.tolist(),
            "per_variable": {
                name: {key: array.tolist() for key, array in parts.items()}
                for name, parts in self.per_variable.items()
            },
        }

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> tuple[CalibrationSpace, "PredictionUncertainty"]:
        """Rebuild from :meth:`to_dict` output.

        Returns
        -------
        tuple
            ``(CalibrationSpace, PredictionUncertainty)``.
        """
        space = CalibrationSpace.from_dict(payload["space"])
        return space, cls(
            space=space,
            vector=payload["vector"],
            misfit=float(payload["misfit"]),
            mean=payload["mean"],
            std=payload["std"],
            covariance=payload["covariance"],
            per_variable={
                name: {
                    key: np.asarray(array, dtype=np.float64)
                    for key, array in parts.items()
                }
                for name, parts in payload.get("per_variable", {}).items()
            },
        )

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            "PredictionUncertainty(misfit="
            f"{self.misfit:.6g}, unknowns={self.space.size})"
        )


#: Convenience entry point: build a :class:`Calibrator` and run it.
def calibrate(
    model: Any,
    observations: ObservationSet,
    calibration: CalibrationSpace,
    base_state: Any,
    **kwargs: Any,
) -> CalibrationResult:
    """Calibrate parameter fields against observations in one call.

    A thin wrapper that constructs a :class:`Calibrator` and returns its
    :meth:`~Calibrator.run` result.  Use :class:`Calibrator` directly when the
    sensitivities or the propagated uncertainty are also needed.

    Parameters
    ----------
    model : Any
        Surrogate exposing a differentiable ``forward(x)``.
    observations : ObservationSet
        Measured values to fit.
    calibration : CalibrationSpace
        Unknowns to solve for.
    base_state : MultiVariableState, mapping or packed vector
        State supplying every variable that is not an unknown.
    **kwargs
        Forwarded to :class:`Calibrator`, e.g. ``learning_rate``, ``max_iter``,
        ``tol``.

    Returns
    -------
    CalibrationResult
        Calibrated vector, misfit, per-variable fit and stopping reason.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> from flopy_surrogate.models.mlp import MLPHeadPredictor
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("conductivity", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> model = MLPHeadPredictor(8, 8, hidden_dims=(8,))
    >>> obs = ObservationSet(space, [Observation("head", [0, 3], [0.0, 1.0])])
    >>> cal = CalibrationSpace(space, [FreeParameter("conductivity", -1.0, 1.0)])
    >>> result = calibrate(model, obs, cal, np.zeros(8, dtype="float32"), max_iter=5)
    >>> result.vector.shape
    (4,)
    >>> bool(result.misfit >= 0.0)
    True
    """
    return Calibrator(model, observations, calibration, base_state, **kwargs).run()


__all__ = [
    "CalibrationResult",
    "CalibrationSpace",
    "Calibrator",
    "FreeParameter",
    "Observation",
    "ObservationSet",
    "PredictionUncertainty",
    "calibrate",
]
