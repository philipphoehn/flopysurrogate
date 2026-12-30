"""Measurements spread over simulation timesteps (roadmap R8.4).

:class:`~flopy_surrogate.core.inverse.ObservationSet` describes a single
snapshot: its offsets index one packed state vector, so every measurement in
the set is compared against the same predicted field.  A MODFLOW 6 calibration
rarely looks like that.  A monitoring well is measured at every output time,
and a transient calibration is valuable precisely because a wrong parameter
shows up in the *shape* of the drawdown curve rather than in one isolated
value.

This module supplies the time axis.  An
:class:`~flopy_surrogate.core.inverse.Observation` may carry a ``step``, and a
:class:`TransientObservationSet` groups those observations into one
:class:`ObservationSet` per timestep.  The grouping is not a reimplementation:
each group is an ordinary snapshot set, so every invariant :class:`ObservationSet`
already documents -- index bounds, positive weights, precomputed offsets --
holds per step and is inherited rather than rewritten.

Examples
--------
>>> import numpy as np
>>> from flopy_surrogate.core.inverse import Observation
>>> from flopy_surrogate.core.state import StateSpace, VariableSpec
>>> from flopy_surrogate.core.transient import TransientObservationSet
>>> space = StateSpace([VariableSpec("head", 2, shape=(2,))])
>>> measurements = [
...     Observation("head", [0], [1.0], name="early", step=0),
...     Observation("head", [0], [3.0], name="late", step=1),
... ]
>>> series = TransientObservationSet(space, measurements)
>>> series.n_steps
2
>>> series.steps == (0, 1)
True
>>> len(series)
2
>>> predicted = {
...     0: {"head": np.array([1.0, 0.0])},
...     1: {"head": np.array([3.0, 0.0])},
... }
>>> round(series.misfit(predicted), 6)
0.0
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import numpy as np

from flopy_surrogate.core.inverse import Observation, ObservationSet
from flopy_surrogate.core.state import StateSpace

logger = logging.getLogger(__name__)

__all__ = ["TransientObservationSet"]


def _entry(entry: Observation) -> dict[str, Any]:
    """Return the JSON-friendly description of one temporal observation.

    Unlike the snapshot encoder in :mod:`~flopy_surrogate.core.inverse` the
    ``step`` key is always written here, because a step is what distinguishes
    this class from a plain set and a payload that omitted it could not be
    rebuilt correctly.
    """
    return {
        "variable": entry.variable,
        "indices": list(entry.indices),
        "values": [float(value) for value in entry.values],
        "weight": float(entry.weight),
        "name": entry.name,
        # ``__init__`` refuses every entry without a step, so the field is
        # always present when this encoder runs.
        "step": cast(int, entry.step),
    }


class TransientObservationSet:
    """Measured values spread over a sequence of simulation timesteps.

    Parameters
    ----------
    space : StateSpace
        Layout the observations refer to.  Every step shares it.
    observations : sequence of Observation
        At least one observation, each carrying a ``step``.

    Raises
    ------
    TypeError
        If *space* is not a :class:`StateSpace`, or an entry is not an
        :class:`Observation`.
    KeyError
        If an observation names a variable the space does not contain.
    ValueError
        If the set is empty, an entry carries no ``step``, an index lies
        outside its variable, or steps are not dense from zero.

    Notes
    -----
    Steps must be dense from zero.  A set that starts at step 3 or skips step 7
    is refused rather than renumbered, because a renumbered step would be
    indistinguishable from a mislabeled one and the caller would have no way to
    tell which they had.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.inverse import Observation
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> from flopy_surrogate.core.transient import TransientObservationSet
    >>> space = StateSpace([
    ...     VariableSpec("head", 3, shape=(3,)),
    ...     VariableSpec("conc", 3, shape=(3,)),
    ... ])
    >>> series = TransientObservationSet(space, [
    ...     Observation("head", [0], [1.0], step=0),
    ...     Observation("conc", [1], [0.5], step=0),
    ...     Observation("head", [0], [2.0], step=1),
    ...     Observation("conc", [1], [0.75], step=1),
    ... ])
    >>> series.n_steps
    2
    >>> series.variables == ('head', 'conc')
    True
    >>> series.n_observations
    4
    >>> frames = {
    ...     0: {"head": np.array([1.0, 0.0, 0.0]), "conc": np.array([0.0, 0.5, 0.0])},
    ...     1: {"head": np.array([2.0, 0.0, 0.0]), "conc": np.array([0.0, 0.75, 0.0])},
    ... }
    >>> round(series.misfit(frames), 6)
    0.0
    >>> sorted(series.per_step(frames))
    [0, 1]
    >>> series.per_step(frames)[1] == 0.0
    True
    """

    def __init__(
        self, space: StateSpace, observations: Sequence[Observation]
    ) -> None:
        if not isinstance(space, StateSpace):
            raise TypeError(
                "TransientObservationSet: space must be a StateSpace, got "
                f"{type(space).__name__}"
            )
        entries = list(observations)
        if not entries:
            raise ValueError(
                "TransientObservationSet: at least one observation is required"
            )
        for entry in entries:
            if not isinstance(entry, Observation):
                raise TypeError(
                    "TransientObservationSet: expected Observation, got "
                    f"{type(entry).__name__}"
                )

        groups: dict[int, list[Observation]] = {}
        stepless: list[str] = []
        for entry in entries:
            if entry.step is None:
                # A snapshot observation here would be indistinguishable from
                # a temporal one once grouped, so it is refused at
                # construction rather than silently given step zero.
                stepless.append(entry.label())
                continue
            groups.setdefault(int(entry.step), []).append(
                replace(entry, step=None)
            )
        if stepless:
            raise ValueError(
                "TransientObservationSet: every observation needs a step, but "
                f"{sorted(stepless)} carry none"
            )

        steps = sorted(groups)
        if steps != list(range(len(steps))):
            raise ValueError(
                "TransientObservationSet: steps must be dense from zero, got "
                f"{steps}"
            )

        self._space = space
        self._entries = tuple(entries)
        self._steps = tuple(steps)
        # Each step is an ordinary snapshot set.  Building them through
        # ObservationSet means index bounds and unknown-variable checks are
        # the ones that class already documents, not a second copy of them.
        self._sets = {
            step: ObservationSet(space, group) for step, group in groups.items()
        }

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
        return self._entries

    @property
    def steps(self) -> tuple[int, ...]:
        """Observed timestep indices, ascending."""
        return self._steps

    @property
    def n_steps(self) -> int:
        """Number of distinct timesteps carrying measurements."""
        return len(self._steps)

    @property
    def n_observations(self) -> int:
        """Total number of measured values across every step."""
        return int(sum(one.n_observations for one in self._sets.values()))

    @property
    def variables(self) -> tuple[str, ...]:
        """Observed variable names, in first-appearance order."""
        seen: list[str] = []
        for step in self._steps:
            for name in self._sets[step].variables:
                if name not in seen:
                    seen.append(name)
        return tuple(seen)

    def sets(self) -> dict[int, ObservationSet]:
        """Return one snapshot :class:`ObservationSet` per step.

        The returned mapping is a copy; mutating it does not change the set.
        """
        return dict(self._sets)

    def snapshot(self, step: int) -> ObservationSet:
        """Return the snapshot set for *step*.

        Parameters
        ----------
        step : int
            A non-negative integer step index.

        Raises
        ------
        ValueError
            If *step* is not an integer, which includes ``True`` even though
            ``bool`` subclasses ``int``.
        KeyError
            If *step* carries no measurements.
        """
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            # ``int(0.5)`` would silently return step zero, so a fractional
            # step is refused for the same reason ``Observation.step`` is.
            raise ValueError(
                f"TransientObservationSet: step must be an integer, got {step!r}"
            )
        try:
            return self._sets[int(step)]
        except KeyError as error:
            raise KeyError(
                f"TransientObservationSet: no observations at step {step}"
            ) from error

    # ------------------------------------------------------------------ #
    # objective
    # ------------------------------------------------------------------ #
    def _frames(
        self, predicted: Mapping[Any, Mapping[str, np.ndarray]]
    ) -> dict[int, Mapping[str, np.ndarray]]:
        """Return *predicted* keyed by ``int`` step, validated against steps.

        Raises
        ------
        KeyError
            If a step is missing or *predicted* holds unobserved steps.
        """
        frames: dict[int, Mapping[str, np.ndarray]] = {}
        for key in predicted:
            if isinstance(key, bool) or not isinstance(
                key, (int, np.integer)
            ):
                raise KeyError(
                    "TransientObservationSet: predicted keys must be integer "
                    f"steps, got {key!r}"
                )
            frames[int(key)] = predicted[key]
        missing = sorted(set(self._steps) - set(frames))
        if missing:
            raise KeyError(
                f"TransientObservationSet: predicted values missing for "
                f"step(s) {missing}"
            )
        unobserved = sorted(set(frames) - set(self._steps))
        if unobserved:
            raise KeyError(
                f"TransientObservationSet: predicted values contain "
                f"unobserved step(s) {unobserved}"
            )
        return frames

    def per_step(
        self, predicted: Mapping[Any, Mapping[str, np.ndarray]]
    ) -> dict[int, float]:
        """Return the misfit of every step separately.

        Reporting one number over the whole curve hides which part of a
        transient failed, so the per-step split is available directly rather
        than only derivable from the residuals.

        Raises
        ------
        KeyError
            If the prediction does not cover exactly the observed steps.
        """
        frames = self._frames(predicted)
        return {
            step: float(self._sets[step].misfit(frames[step]))
            for step in self._steps
        }

    def residual(
        self, predicted: Mapping[Any, Mapping[str, np.ndarray]]
    ) -> np.ndarray:
        """Return the weighted residual vector, steps ascending then in order.

        Raises
        ------
        KeyError
            If the prediction does not cover exactly the observed steps.
        """
        frames = self._frames(predicted)
        return np.concatenate(
            [self._sets[step].residual(frames[step]) for step in self._steps]
        )

    def misfit(
        self, predicted: Mapping[Any, Mapping[str, np.ndarray]]
    ) -> float:
        """Return ``0.5 * sum(residual ** 2)`` over every observed step.

        This is the objective a transient calibration minimises.  It is the
        same functional form the snapshot set uses, so a transient fit and a
        snapshot fit stay comparable instead of being measured in different
        units.

        Raises
        ------
        KeyError
            If the prediction does not cover exactly the observed steps.
        """
        return float(
            0.5 * float(np.sum(self.residual(predicted) ** 2))
        )

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the transient set."""
        return {
            "space": self._space.to_dict(),
            "observations": [_entry(entry) for entry in self._entries],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TransientObservationSet:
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
            f"TransientObservationSet(n_steps={self.n_steps}, "
            f"n_observations={self.n_observations}, "
            f"variables={list(self.variables)})"
        )
