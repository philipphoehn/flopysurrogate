"""Multi-objective calibration and coupled-variable uncertainty (roadmap R8.4).

Roadmap **R8.4** places its long-term tier at *"Multi-objective, coupled-variable
uncertainty propagation"*, and lists among its applications *"calibration against
multiple observation types; joint calibration using heads, groundwater flows and
concentrations"* and *"multi-objective optimisation"*.  The medium-term tier that
shipped in :mod:`flopy_surrogate.core.inverse` solves **one** scalar objective and
reports prediction spread as one independent one-sigma value per element.
This module adds the two pieces that tier left open.

**Multi-objective calibration.**  Several objectives -- heads, concentration,
flow -- are traded off by explicit weights, and a sweep over the weights yields a
Pareto front instead of a single compromise.  The reduction is exact and needs no
second optimiser: rescaling every measurement of objective *k* by
``sqrt(lambda_k)`` turns ``0.5 * sum((w r) ** 2)`` into ``lambda_k * misfit_k``,
so a single :class:`~flopy_surrogate.core.inverse.ObservationSet` minimises
``sum_k lambda_k * misfit_k``.  The verified
:class:`Calibrator <flopy_surrogate.core.inverse.Calibrator>` therefore does the
work, and cannot drift from the single-objective solver.

**Coupled-variable uncertainty.**  :meth:`Calibrator.propagate
<flopy_surrogate.core.inverse.Calibrator.propagate>` reports
``std_i = sqrt(J_i Cov J_i^T)``, which is exactly the **diagonal** of
``J Cov J^T``.  Every off-diagonal term -- the part that says whether head
uncertainty and concentration uncertainty move together -- was computed and then
discarded.  :func:`propagate_coupled` keeps the whole matrix and reports the
correlation between every pair of predicted variables.

Design constraints
------------------

* **pure NumPy and torch** -- no new dependency,
* **objectives *are* observation sets** -- weights, offsets and validation are
  not reimplemented,
* **nothing existing changes** --
  :mod:`flopy_surrogate.core.inverse` is not modified,
* **a reported misfit is a measured misfit** -- each objective's misfit is
  measured through the surrogate at the returned vector, never inferred from the
  scalar objective the optimiser happened to minimise.

Examples
--------
>>> import numpy as np
>>> from flopy_surrogate.core.inverse import Observation, ObservationSet
>>> from flopy_surrogate.core.multiobjective import (
...     MultiObjectiveProblem,
...     Objective,
... )
>>> from flopy_surrogate.core.state import StateSpace, VariableSpec
>>> space = StateSpace([
...     VariableSpec("head", 4, shape=(2, 2)),
...     VariableSpec("conc", 4, shape=(2, 2)),
...     VariableSpec("k", 4, shape=(2, 2), domain="parameter"),
... ])
>>> heads = ObservationSet(space, [Observation("head", [0, 3], [1.0, 2.0])])
>>> conc = ObservationSet(space, [Observation("conc", [1], [0.5], weight=2.0)])
>>> problem = MultiObjectiveProblem([
...     Objective("heads", heads, weight=3.0),
...     Objective("conc", conc),
... ])
>>> problem.names
('heads', 'conc')
>>> scalarised = problem.scalarised()
>>> [o.name for o in scalarised.observations]
['heads:head[0]', 'heads:head[3]', 'conc:conc[1]']
>>> [round(float(w), 6) for w in scalarised.weights]
[1.732051, 1.732051, 2.0]
>>> list(scalarised.variables)
['head', 'conc']
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from flopy_surrogate.core.inverse import (
    CalibrationResult,
    CalibrationSpace,
    Calibrator,
    Observation,
    ObservationSet,
    PredictionUncertainty,
)
from flopy_surrogate.core.state import StateSpace

logger = logging.getLogger(__name__)

_EPS = 1e-12

#: Largest number of weight vectors a simplex scan is allowed to generate.
MAX_SCAN_POINTS = 512

__all__ = [
    "CoupledUncertainty",
    "MAX_SCAN_POINTS",
    "MultiObjectiveCalibrator",
    "MultiObjectiveProblem",
    "MultiObjectiveSweep",
    "Objective",
    "ParetoPoint",
    "non_dominated",
    "propagate_coupled",
    "predict_per_variable",
    "scan_pareto",
]


def _positive(owner: str, what: str, value: Any) -> float:
    """Return *value* as a positive finite float.

    Raises
    ------
    ValueError
        If *value* is not a positive finite number.
    """
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(
            f"{owner}: {what} must be a positive finite number, got {value!r}"
        )
    return number


def _resolve_weights(
    weights: Mapping[str, float] | None,
    names: Sequence[str],
    owner: str,
) -> dict[str, float]:
    """Return a complete, validated weight mapping over *names*.

    An individual weight may be zero -- that is an endpoint of the simplex, where
    the objective is deliberately ignored -- but not every weight may be zero, or
    the scalarised objective would carry no measurement at all.

    Raises
    ------
    TypeError
        If *weights* is not a mapping.
    KeyError
        If a name is unknown or a name is missing.
    ValueError
        On a non-finite, negative or entirely zero weight vector.
    """
    if weights is None:
        return {name: 1.0 for name in names}
    if not isinstance(weights, Mapping):
        raise TypeError(
            f"{owner}: weights must be a mapping, got {type(weights).__name__}"
        )
    unknown = sorted(set(weights) - set(names))
    if unknown:
        raise KeyError(f"{owner}: unknown objective name(s) {unknown}")
    missing = sorted(set(names) - set(weights))
    if missing:
        raise KeyError(f"{owner}: missing weight for objective(s) {missing}")
    resolved: dict[str, float] = {}
    for name in names:
        value = float(weights[name])
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"{owner}: weight for '{name}' must be non-negative finite, "
                f"got {weights[name]!r}"
            )
        resolved[name] = value
    if not any(value > 0.0 for value in resolved.values()):
        raise ValueError(f"{owner}: at least one objective weight must be positive")
    return resolved


# --------------------------------------------------------------------------- #
# objectives
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Objective:
    """One named objective: an observation set and its trade-off weight.

    An objective *is* an :class:`~flopy_surrogate.core.inverse.ObservationSet`,
    so a head objective, a concentration objective and a flow objective are the
    same kind of object as the single-objective calibration already shipped.
    Only the name and the trade-off weight are new.

    Parameters
    ----------
    name : str
        Unique label used for reporting and for weight lookup.  Surrounding
        whitespace is stripped.
    observations : ObservationSet
        The measurements this objective consists of.
    weight : float
        Default trade-off weight, used when the caller does not override one.
        Default ``1.0``.

    Raises
    ------
    TypeError
        If *name* is not a non-empty string, or *observations* is not an
        :class:`~flopy_surrogate.core.inverse.ObservationSet`.
    ValueError
        If *weight* is not a positive finite number.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.inverse import Observation, ObservationSet
    >>> from flopy_surrogate.core.multiobjective import Objective
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([VariableSpec("head", 4, shape=(2, 2))])
    >>> observations = ObservationSet(space, [Observation("head", [0], [1.0])])
    >>> objective = Objective("  heads  ", observations, 3.0)
    >>> objective.name
    'heads'
    >>> (objective.weight, objective.variables, objective.n_observations)
    (3.0, ('head',), 1)
    >>> objective.observations is observations
    True
    >>> predicted = {"head": np.array([1.5, 0.0, 0.0, 0.0])}
    >>> objective.misfit(predicted)
    0.125
    """

    name: str
    observations: ObservationSet
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise TypeError("Objective.name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        if not isinstance(self.observations, ObservationSet):
            raise TypeError(
                "Objective.observations must be an ObservationSet, got "
                f"{type(self.observations).__name__}"
            )
        object.__setattr__(
            self,
            "weight",
            _positive(f"Objective '{self.name}'", "weight", self.weight),
        )

    @property
    def measurements(self) -> tuple[Observation, ...]:
        """The individual :class:`Observation` entries of this objective.

        An explicit accessor exists because :class:`ObservationSet` defines no
        ``__iter__`` and the dataclass field is itself called ``observations``,
        so ``objective.observations`` is the set while
        ``objective.measurements`` is what you iterate.
        """
        return self.observations.observations

    @property
    def space(self) -> StateSpace:
        """Layout this objective's observations refer to."""
        return self.observations.space

    @property
    def variables(self) -> tuple[str, ...]:
        """Observed variable names, in first-appearance order."""
        return self.observations.variables

    @property
    def n_observations(self) -> int:
        """Number of measured values in this objective."""
        return self.observations.n_observations

    def misfit(self, predicted: Mapping[str, np.ndarray]) -> float:
        """Return this objective's misfit for *predicted*.

        The trade-off weight is deliberately **not** part of this, so an
        objective reads identically whatever weight the run used.  A Pareto
        point therefore reports objectives that are comparable across weight
        vectors, which is the whole point of reporting them.
        """
        return self.observations.misfit(predicted)


# --------------------------------------------------------------------------- #
# problem
# --------------------------------------------------------------------------- #
class MultiObjectiveProblem:
    """Several objectives over one state space, with trade-off weights.

    Every objective must refer to the *same* state space as every other, because
    they are minimised simultaneously against one parameter vector.  Objectives
    may observe overlapping variables: two objectives may measure the same cell
    against different targets, and each contributes its own residual.

    Parameters
    ----------
    objectives : sequence of Objective
        At least one objective, with distinct names.
    weights : mapping of str to float, optional
        Default trade-off weight per objective.  Objectives left out keep their
        own :attr:`Objective.weight`.  Default ``None`` uses every objective's
        own weight.

    Raises
    ------
    TypeError
        If an entry is not an :class:`Objective`, or *weights* is not a mapping.
    ValueError
        If the problem is empty, a name repeats, the state spaces disagree, a
        weight is negative or non-finite, or every weight is zero.
    KeyError
        If *weights* names an unknown objective.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.inverse import Observation, ObservationSet
    >>> from flopy_surrogate.core.multiobjective import Objective, MultiObjectiveProblem
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("conc", 4, shape=(2, 2)),
    ... ])
    >>> heads = ObservationSet(space, [Observation("head", [0], [1.0])])
    >>> conc = ObservationSet(space, [Observation("conc", [1], [0.5])])
    >>> problem = MultiObjectiveProblem(
    ...     [Objective("heads", heads, 2.0), Objective("conc", conc)]
    ... )
    >>> problem.names
    ('heads', 'conc')
    >>> problem.n_objectives
    2
    >>> problem.space is space
    True
    >>> sorted(problem.weights_for().items())
    [('conc', 1.0), ('heads', 2.0)]
    >>> sorted(problem.weights_for(dict(heads=5.0)).items())
    [('conc', 1.0), ('heads', 5.0)]
    >>> problem.objective("conc") is problem.objectives[1]
    True
    """

    def __init__(
        self,
        objectives: Sequence[Objective],
        weights: Mapping[str, float] | None = None,
    ) -> None:
        entries = tuple(objectives)
        if not entries:
            raise ValueError(
                "MultiObjectiveProblem: at least one objective is required"
            )
        names: list[str] = []
        for index, objective in enumerate(entries):
            if not isinstance(objective, Objective):
                raise TypeError(
                    "MultiObjectiveProblem.objectives must contain Objective "
                    f"instances, got {type(objective).__name__} at position {index}"
                )
            if objective.name in names:
                raise ValueError(
                    f"MultiObjectiveProblem: duplicate objective name "
                    f"'{objective.name}'"
                )
            names.append(objective.name)
        reference = entries[0].space
        for objective in entries[1:]:
            if objective.space is not reference:
                raise ValueError(
                    "MultiObjectiveProblem: every objective must share one state "
                    f"space, but '{objective.name}' uses a different one"
                )
        self._objectives: tuple[Objective, ...] = entries
        self._names: tuple[str, ...] = tuple(names)
        self._space: StateSpace = reference
        # validate the construction-time overrides eagerly so a bad weight fails
        # here rather than at the first call to scalarised()
        self._resolve(weights)

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    @property
    def objectives(self) -> tuple[Objective, ...]:
        """Objectives in declaration order."""
        return self._objectives

    @property
    def names(self) -> tuple[str, ...]:
        """Objective names, in declaration order."""
        return self._names

    @property
    def n_objectives(self) -> int:
        """Number of objectives."""
        return len(self._objectives)

    @property
    def space(self) -> StateSpace:
        """The single state space all objectives share."""
        return self._space

    def objective(self, name: str) -> Objective:
        """Return the objective called *name*.

        Raises
        ------
        KeyError
            If no objective carries that name.
        """
        for objective in self._objectives:
            if objective.name == name:
                return objective
        raise KeyError(f"MultiObjectiveProblem: no objective named '{name}'")

    def _resolve(self, weights: Mapping[str, float] | None) -> dict[str, float]:
        """Return a complete weight mapping, merging over objective defaults.

        Raises
        ------
        TypeError
            If *weights* is not a mapping.
        KeyError
            If *weights* names an unknown objective.
        ValueError
            On a negative or non-finite weight, or an all-zero weight vector.
        """
        defaults = {objective.name: float(objective.weight) for objective in self._objectives}
        if weights is None:
            return defaults
        if not isinstance(weights, Mapping):
            raise TypeError(
                f"MultiObjectiveProblem: weights must be a mapping, got "
                f"{type(weights).__name__}"
            )
        merged = dict(defaults)
        merged.update(weights)
        return _resolve_weights(merged, self._names, "MultiObjectiveProblem")

    def weights_for(self, weights: Mapping[str, float] | None = None) -> dict[str, float]:
        """Return the validated trade-off weights for this call.

        Parameters
        ----------
        weights : mapping of str to float, optional
            Overrides for selected objectives.  Objectives left out keep their
            own :attr:`Objective.weight`.

        Returns
        -------
        dict
            One entry per objective, keyed by name, in declaration order.

        Raises
        ------
        TypeError
            If *weights* is not a mapping.
        KeyError
            If *weights* names an unknown objective.
        ValueError
            On a negative or non-finite weight, or an all-zero weight vector.
        """
        resolved = self._resolve(weights)
        return {name: resolved[name] for name in self._names}

    # ------------------------------------------------------------------ #
    # reduction
    # ------------------------------------------------------------------ #
    def scalarised(
        self,
        weights: Mapping[str, float] | None = None,
    ) -> ObservationSet:
        """Return one :class:`ObservationSet` minimising the weighted sum.

        Rescaling every measurement of objective *k* by ``sqrt(lambda_k)`` turns
        ``misfit_k`` into ``lambda_k * misfit_k``, so a single
        :class:`~flopy_surrogate.core.inverse.ObservationSet` has exactly the
        objective ``sum_k lambda_k * misfit_k``.  The reduction is **per
        measurement instance**: a cell measured by two objectives appears twice,
        once per objective with that objective's weight, because the two carry
        different targets.

        Each measurement becomes its own entry, named
        ``"<objective>:<variable>[<index>]"``.  :class:`Observation` does not
        generate a name -- ``Observation.name`` is ``None`` unless supplied -- so
        the label is derived here, and the objective prefix is what distinguishes
        two objectives measuring the same cell.  Entries are emitted grouped by
        variable, which is not cosmetic: :class:`ObservationSet` indexes each
        variable's measurements through one contiguous slice, so grouped emission
        is what keeps overlapping-objective duplicates legal instead of silently
        mis-sliced.

        Parameters
        ----------
        weights : mapping of str to float, optional
            Trade-off weights.  Default ``None`` uses each objective's own.

        Returns
        -------
        ObservationSet
            One observation per contributing measurement, over the shared space.

        """
        resolved = self.weights_for(weights)
        variables: list[str] = []
        for objective in self._objectives:
            for variable in objective.variables:
                if variable not in variables:
                    variables.append(variable)
        entries: list[Observation] = []
        for variable in variables:
            for objective in self._objectives:
                lam = resolved[objective.name]
                if lam <= 0.0:
                    continue
                scale = math.sqrt(lam)
                for observation in objective.measurements:
                    if observation.variable != variable:
                        continue
                    for index, target in zip(observation.indices, observation.values):
                        entries.append(
                            Observation(
                                variable=variable,
                                indices=[index],
                                values=[target],
                                weight=float(observation.weight) * scale,
                                name=f"{objective.name}:{variable}[{index}]",
                            )
                        )
        return ObservationSet(self._space, entries)


# --------------------------------------------------------------------------- #
# prediction reporting
# --------------------------------------------------------------------------- #
def _device_of(model: Any) -> torch.device:
    """Return the device *model* runs on, defaulting to CPU."""
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        for parameter in parameters():
            return parameter.device
    return torch.device("cpu")


class _EvalMode:
    """Evaluate a model in ``eval`` mode and restore its previous mode."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._was_training = False

    def __enter__(self) -> None:
        self._was_training = bool(getattr(self._model, "training", False))
        setter = getattr(self._model, "eval", None)
        if callable(setter):
            setter()

    def __exit__(self, *exc: Any) -> None:
        restorer = getattr(self._model, "train", None)
        if callable(restorer):
            restorer(self._was_training)


def predict_per_variable(
    model: Any,
    calibration: CalibrationSpace,
    base_state: Any,
    vector: Any,
) -> dict[str, np.ndarray]:
    """Return per-variable surrogate predictions for one unknown vector.

    This mirrors the evaluation path the optimiser itself uses -- no gradient,
    ``eval`` mode, ``float32`` input, tensor built on the surrogate's device --
    so a misfit reported here is a misfit the solver would measure.  The
    surrogate's training flag is restored afterwards.

    ``Calibrator`` exposes ``misfit(vector)`` but no public per-variable
    prediction, and :meth:`CalibrationResult.state` is model-free -- it only
    writes the fitted parameters into the base state -- so this is a deliberate
    re-derivation rather than a shortcut.

    Parameters
    ----------
    model : torch.nn.Module
        Trained surrogate mapping a packed state to a packed state.
    calibration : CalibrationSpace
        Unknown layout used to assemble the packed input.
    base_state : array-like
        Base packed state the unknowns are written into.
    vector : array-like
        Unknown vector of length :attr:`CalibrationSpace.size`.

    Returns
    -------
    dict
        Variable name to flat ``float64`` array, in state-space order.

    Raises
    ------
    TypeError
        If the surrogate does not return a tensor.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> from flopy_surrogate.core.inverse import CalibrationSpace, FreeParameter
    >>> from flopy_surrogate.core.multiobjective import predict_per_variable
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> class Twice(torch.nn.Module):
    ...     def forward(self, x):
    ...         return x * 2.0
    >>> space = StateSpace([VariableSpec("head", 2, shape=(2,)),
    ...                     VariableSpec("k", 2, shape=(2,), domain="parameter")])
    >>> calibration = CalibrationSpace(space, [FreeParameter("k", -1.0, 1.0)])
    >>> base = np.zeros(4, dtype="float32")
    >>> predicted = predict_per_variable(
    ...     Twice(), calibration, base, np.array([0.5, -0.5]))
    >>> sorted(predicted)
    ['head', 'k']
    >>> [float(predicted["k"][0]), float(predicted["head"][0])]
    [1.0, 0.0]
    """
    packed = calibration.apply(base_state, vector)
    tensor = torch.from_numpy(np.atleast_2d(packed).astype(np.float32)).to(
        _device_of(model)
    )
    with torch.no_grad(), _EvalMode(model):
        out = model.forward(tensor)
    if not torch.is_tensor(out):
        raise TypeError(
            f"{type(model).__name__}: forward must return a tensor, got "
            f"{type(out).__name__}"
        )
    flat = out.detach().cpu().numpy().reshape(-1)
    return {
        name: np.asarray(values, dtype=np.float64).reshape(-1)
        for name, values in calibration.space.unpack(flat).items()
    }


# --------------------------------------------------------------------------- #
# pareto points
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class ParetoPoint:
    """One trade-off solution: an unknown vector and every objective's misfit.

    A weighted-sum calibration *is* a Pareto point, which is why this is the
    only result type -- there is no second class for the single-run case.

    Every misfit in :attr:`misfits` was **measured through the surrogate** at
    :attr:`vector`, never read off the scalar objective the optimiser minimised.
    They are unweighted, so points produced under different weight vectors are
    directly comparable, which is what makes dominance meaningful.

    Parameters
    ----------
    weights : mapping
        Trade-off weights this point was produced under.
    vector : array-like
        Unknown vector of length :attr:`CalibrationSpace.size`.
    misfits : mapping
        Unweighted misfit per objective name.
    scalarised_misfit : float
        Misfit of the scalarised objective at *vector*.
    result : CalibrationResult
        The underlying calibration record.

    Notes
    -----
    Equality is identity comparison (``eq=False``), because a generated
    ``__eq__`` would compare the array fields and raise an ambiguous-truth
    ``ValueError``.  Use :meth:`dominates` to compare points.

    Raises
    ------
    TypeError
        If *weights* or *misfits* is not a mapping.
    KeyError
        If *misfits* does not cover every name in *weights*.
    """

    weights: Mapping[str, float]
    vector: np.ndarray
    misfits: Mapping[str, float]
    scalarised_misfit: float
    result: CalibrationResult

    def __post_init__(self) -> None:
        if not isinstance(self.weights, Mapping):
            raise TypeError(
                "ParetoPoint.weights must be a mapping, got "
                f"{type(self.weights).__name__}"
            )
        if not isinstance(self.misfits, Mapping):
            raise TypeError(
                "ParetoPoint.misfits must be a mapping, got "
                f"{type(self.misfits).__name__}"
            )
        missing = sorted(set(self.weights) - set(self.misfits))
        if missing:
            raise KeyError(f"ParetoPoint: no measured misfit for {missing}")
        object.__setattr__(self, "vector", np.asarray(self.vector, dtype=np.float64))

    @property
    def names(self) -> tuple[str, ...]:
        """Objective names, sorted, matching the measurement keys."""
        return tuple(sorted(self.misfits))

    def misfit(self, name: str) -> float:
        """Return the measured misfit of objective *name*.

        Raises
        ------
        KeyError
            If no objective carries that name.
        """
        if name not in self.misfits:
            raise KeyError(f"ParetoPoint: no objective named '{name}'")
        return float(self.misfits[name])

    def dominates(self, other: "ParetoPoint") -> bool:
        """Return True if this point is at least as good on every objective.

        Strict dominance requires being strictly better on at least one
        objective, so a point never dominates itself and equal points do not
        dominate each other.

        Parameters
        ----------
        other : ParetoPoint
            Point to compare against.

        Returns
        -------
        bool
            True when this point is weakly better on every objective and
            strictly better on at least one.

        Raises
        ------
        TypeError
            If *other* is not a :class:`ParetoPoint`, or the two points do not
            measure the same set of objectives.  Comparing points over
            different objectives yields a meaningless verdict, so it is
            refused instead of reported.

        Examples
        --------
        >>> import numpy as np
        >>> from flopy_surrogate.core.multiobjective import ParetoPoint
        >>> weights = dict(heads=1.0, conc=1.0)
        >>> low = ParetoPoint(weights, np.zeros(2),
        ...                   dict(heads=1.0, conc=1.0), 2.0, None)
        >>> high = ParetoPoint(weights, np.zeros(2),
        ...                    dict(heads=2.0, conc=2.0), 4.0, None)
        >>> (low.dominates(high), high.dominates(low))
        (True, False)
        >>> low.dominates(low)
        False
        >>> equal = ParetoPoint(weights, np.zeros(2),
        ...                     dict(heads=1.0, conc=1.0), 2.0, None)
        >>> low.dominates(equal)
        False
        """
        if not isinstance(other, ParetoPoint):
            raise TypeError(
                f"dominates(): expected a ParetoPoint, got "
                f"{type(other).__name__}"
            )
        if sorted(other.misfits) != sorted(self.misfits):
            raise TypeError(
                "dominates(): points measure different objectives "
                f"{sorted(self.misfits)} vs {sorted(other.misfits)}"
            )
        better = False
        for name in self.names:
            mine = self.misfit(name)
            theirs = other.misfit(name)
            if mine > theirs:
                return False
            if mine < theirs:
                better = True
        return better

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe description of this point.

        Every numeric value is coerced to a plain ``float`` and the vector to a
        list of floats, so the payload serialises with the same strictness the
        numeric arrays elsewhere in the package do.

        Returns
        -------
        dict
            Weights, measured misfits, the scalarised misfit and the vector.

        Examples
        --------
        >>> import json
        >>> import numpy as np
        >>> from flopy_surrogate.core.multiobjective import ParetoPoint
        >>> point = ParetoPoint(dict(heads=2.0), np.array([0.25]),
        ...                     dict(heads=1.0), 2.0, None)
        >>> payload = point.to_dict()
        >>> sorted(payload)
        ['misfits', 'scalarised_misfit', 'vector', 'weights']
        >>> payload["vector"] == [0.25]
        True
        >>> json.dumps(payload["misfits"], allow_nan=False)
        '{"heads": 1.0}'
        """
        return {
            "weights": dict(sorted((n, float(w)) for n, w in self.weights.items())),
            "misfits": dict(sorted((n, float(m)) for n, m in self.misfits.items())),
            "scalarised_misfit": float(self.scalarised_misfit),
            "vector": [float(v) for v in np.asarray(self.vector).reshape(-1)],
        }

    def __repr__(self) -> str:  # pragma: no cover - trivial
        pairs = ", ".join(
            f"{name}={self.misfit(name):.6g}" for name in self.names
        )
        return f"ParetoPoint({pairs})"


# --------------------------------------------------------------------------- #
# multi-objective calibration
# --------------------------------------------------------------------------- #
class MultiObjectiveCalibrator:
    """Trade off several objectives through the verified single-objective solver.

    A run minimises ``sum_k lambda_k * misfit_k`` by rescaling each objective's
    measurements by ``sqrt(lambda_k)`` and handing one
    :class:`~flopy_surrogate.core.inverse.ObservationSet` to
    :class:`~flopy_surrogate.core.inverse.Calibrator`.  Every objective is then
    measured again through the surrogate at the returned vector, so the reported
    misfits are **unweighted** and comparable across weight vectors.

    A fresh underlying :class:`Calibrator` is built per run, so a caller's
    calibrator is never mutated and two sweeps cannot interfere.

    Parameters
    ----------
    model : torch.nn.Module
        Trained surrogate mapping a packed state to a packed state.
    problem : MultiObjectiveProblem
        Objectives to trade off.
    calibration : CalibrationSpace
        Unknown layout.
    base_state : array-like
        Base packed state the unknowns are written into.
    learning_rate, max_iter, tol
        Forwarded verbatim to
        :class:`~flopy_surrogate.core.inverse.Calibrator`.  Defaults ``0.05``,
        ``200`` and ``1e-8``.

    Raises
    ------
    TypeError
        If *problem* is not a :class:`MultiObjectiveProblem`.
    ValueError
        If the calibration space does not describe the problem's state space.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> from flopy_surrogate.core.inverse import (CalibrationSpace, FreeParameter,
    ...                                           Observation, ObservationSet)
    >>> from flopy_surrogate.core.multiobjective import (
    ...     MultiObjectiveCalibrator, MultiObjectiveProblem, Objective)
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> class Identity(torch.nn.Module):
    ...     def forward(self, x):
    ...         return x
    >>> space = StateSpace([VariableSpec("head", 2, shape=(2,)),
    ...                     VariableSpec("k", 2, shape=(2,), domain="parameter")])
    >>> heads = ObservationSet(space, [Observation("head", [0], [1.0])])
    >>> flows = ObservationSet(space, [Observation("head", [1], [1.0])])
    >>> problem = MultiObjectiveProblem(
    ...     [Objective("heads", heads), Objective("flows", flows)])
    >>> calibration = CalibrationSpace(space, [FreeParameter("k", -1.0, 1.0)])
    >>> base = np.zeros(4, dtype="float32")
    >>> runner = MultiObjectiveCalibrator(
    ...     Identity(), problem, calibration, base, max_iter=40)
    >>> runner.problem.names
    ('heads', 'flows')
    """

    def __init__(
        self,
        model: Any,
        problem: MultiObjectiveProblem,
        calibration: CalibrationSpace,
        base_state: Any,
        *,
        learning_rate: float = 0.05,
        max_iter: int = 200,
        tol: float = 1e-8,
    ) -> None:
        if not isinstance(problem, MultiObjectiveProblem):
            raise TypeError(
                "MultiObjectiveCalibrator: problem must be a MultiObjectiveProblem, "
                f"got {type(problem).__name__}"
            )
        if not isinstance(calibration, CalibrationSpace):
            raise TypeError(
                "MultiObjectiveCalibrator: calibration must be a CalibrationSpace, "
                f"got {type(calibration).__name__}"
            )
        if calibration.space.to_dict() != problem.space.to_dict():
            raise ValueError(
                "MultiObjectiveCalibrator: the calibration space describes a "
                "different state space than the problem's objectives"
            )
        self._model = model
        self._problem = problem
        self._calibration = calibration
        self._base_state = base_state
        self._learning_rate = float(learning_rate)
        self._max_iter = int(max_iter)
        self._tol = float(tol)

    @property
    def model(self) -> Any:
        """Surrogate being calibrated."""
        return self._model

    @property
    def problem(self) -> MultiObjectiveProblem:
        """Objectives being traded off."""
        return self._problem

    @property
    def calibration(self) -> CalibrationSpace:
        """Unknown layout being fitted."""
        return self._calibration

    @property
    def size(self) -> int:
        """Number of unknowns."""
        return self._calibration.size

    @property
    def base_state(self) -> Any:
        """Base packed state the unknowns are written into."""
        return self._base_state

    def solver(self, weights: Mapping[str, float] | None = None) -> Calibrator:
        """Return a fresh single-objective :class:`Calibrator` for these weights.

        The solver minimises ``sum_k lambda_k * misfit_k`` on the same
        :class:`~flopy_surrogate.core.inverse.ObservationSet` the run minimises,
        so its posterior describes the data that actually constrained a fit.
        This is the public route to the solver
        :func:`propagate_coupled` uses; a new instance is built per call, so a
        returned solver is never shared between two fits.

        Parameters
        ----------
        weights : mapping of str to float, optional
            Trade-off weights.  Default ``None`` uses each objective's own.

        Returns
        -------
        Calibrator
            Configured solver, not yet run.

        Raises
        ------
        TypeError
            If *weights* is not a mapping.
        KeyError
            If *weights* names an unknown objective.
        ValueError
            On a negative or non-finite weight, or an all-zero weight vector.

        Examples
        --------
        >>> import numpy as np
        >>> import torch
        >>> from flopy_surrogate.core.inverse import (CalibrationSpace,
        ...                                           FreeParameter, Observation,
        ...                                           ObservationSet)
        >>> from flopy_surrogate.core.multiobjective import (
        ...     MultiObjectiveCalibrator, MultiObjectiveProblem, Objective)
        >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
        >>> class Identity(torch.nn.Module):
        ...     def forward(self, x):
        ...         return x
        >>> space = StateSpace([VariableSpec("head", 2, shape=(2,)),
        ...                     VariableSpec("k", 2, shape=(2,),
        ...                                 domain="parameter")])
        >>> heads = ObservationSet(space, [Observation("head", [0], [1.0])])
        >>> flows = ObservationSet(space, [Observation("head", [1], [2.0])])
        >>> problem = MultiObjectiveProblem(
        ...     [Objective("heads", heads), Objective("flows", flows)])
        >>> calibration = CalibrationSpace(space, [FreeParameter("k", -1.0, 1.0)])
        >>> base = np.zeros(4, dtype="float32")
        >>> runner = MultiObjectiveCalibrator(
        ...     Identity(), problem, calibration, base, max_iter=40)
        >>> first = runner.solver()
        >>> first is runner.solver()
        False
        >>> first.observations.variables
        ('head',)
        >>> first.observations.n_observations
        2
        """
        return self._solver(weights)

    def _solver(self, weights: Mapping[str, float] | None) -> Calibrator:
        """Return a fresh single-objective solver for these weights."""
        return Calibrator(
            self._model,
            self._problem.scalarised(weights),
            self._calibration,
            self._base_state,
            learning_rate=self._learning_rate,
            max_iter=self._max_iter,
            tol=self._tol,
        )

    def run(self, weights: Mapping[str, float] | None = None) -> ParetoPoint:
        """Fit one trade-off and return the resulting Pareto point.

        Parameters
        ----------
        weights : mapping of str to float, optional
            Trade-off weights.  Default ``None`` uses each objective's own.

        Returns
        -------
        ParetoPoint
            Unknown vector plus every objective's measured, unweighted misfit.

        Raises
        ------
        ValueError
            If every weight resolves to zero, so nothing would be measured.
        """
        resolved = self._problem.weights_for(weights)
        result = self._solver(resolved).run()
        predicted = predict_per_variable(
            self._model,
            self._calibration,
            self._base_state,
            result.vector,
        )
        # every objective is reported, including one weighted to zero: a point
        # that silently dropped an objective could not be ranked by dominance
        misfits = {
            objective.name: float(objective.misfit(predicted))
            for objective in self._problem.objectives
        }
        scalarised = float(
            sum(resolved[name] * misfits[name] for name in self._problem.names)
        )
        return ParetoPoint(
            weights=resolved,
            vector=result.vector,
            misfits=misfits,
            scalarised_misfit=scalarised,
            result=result,
        )


# --------------------------------------------------------------------------- #
# front selection
# --------------------------------------------------------------------------- #
def non_dominated(points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
    """Return the Pareto front: the points nothing else beats.

    A point is kept when no other point is at least as good on every objective
    and strictly better on at least one.  Equal points do not dominate each
    other, so duplicate results all survive -- reporting only one of two
    identical points would hide a real outcome of the sweep.

    Parameters
    ----------
    points : sequence of ParetoPoint
        Candidate points.

    Returns
    -------
    list
        The front, in the order the points were given.  Empty when the input is
        empty; a single point is always its own front.

    Raises
    ------
    TypeError
        If an entry is not a :class:`ParetoPoint`, or the points measure
        different sets of objectives.  Ranking points over different objectives
        would produce a verdict that looks meaningful and is not.

    Notes
    -----
    This is quadratic in the number of points, which is fine for a simplex scan
    (capped by :data:`MAX_SCAN_POINTS`) but not for a large population.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.multiobjective import ParetoPoint, non_dominated
    >>> weights = dict(heads=1.0, conc=1.0)
    >>> good_heads = ParetoPoint(weights, np.zeros(2), dict(heads=1.0,
    ...                  conc=4.0), 5.0, None)
    >>> good_conc = ParetoPoint(weights, np.zeros(2), dict(heads=4.0,
    ...                   conc=1.0), 5.0, None)
    >>> mediocre = ParetoPoint(weights, np.zeros(2), dict(heads=5.0,
    ...                    conc=5.0), 10.0, None)
    >>> front = non_dominated([good_heads, good_conc, mediocre])
    >>> [p.names for p in front] == [('conc', 'heads'), ('conc', 'heads')]
    True
    >>> mediocre in front
    False
    >>> good_heads.dominates(good_conc), good_conc.dominates(good_heads)
    (False, False)
    >>> non_dominated([])
    []
    """
    entries = list(points)
    for entry in entries:
        if not isinstance(entry, ParetoPoint):
            raise TypeError(
                "non_dominated(): expected ParetoPoint instances, got "
                f"{type(entry).__name__}"
            )
    if len(entries) > 1:
        reference = sorted(entries[0].misfits)
        for entry in entries[1:]:
            if sorted(entry.misfits) != reference:
                raise TypeError(
                    "non_dominated(): points measure different objectives "
                    f"{reference} vs {sorted(entry.misfits)}"
                )
    front: list[ParetoPoint] = []
    for index, candidate in enumerate(entries):
        dominated = False
        for other_index, other in enumerate(entries):
            if index == other_index:
                continue
            if other.dominates(candidate):
                dominated = True
                break
        if not dominated:
            front.append(candidate)
    return front


# --------------------------------------------------------------------------- #
# weight grids
# --------------------------------------------------------------------------- #
def _simplex_grid(objectives: int, steps: int) -> tuple[tuple[int, ...], ...]:
    """Return every integer weight vector summing to *steps*.

    Ordered non-negative sums of *steps* into *objectives* parts, enumerated by
    stars and bars.  Every vector sums to a positive total, so none is entirely
    zero and the all-zero weight vector -- which
    :meth:`MultiObjectiveProblem.weights_for` refuses -- cannot appear.

    Parameters
    ----------
    objectives : int
        Number of objectives, at least ``1``.
    steps : int
        Weight budget, at least ``1``.

    Returns
    -------
    tuple
        Weight vectors in bar-position order.

    Raises
    ------
    ValueError
        If either argument is below ``1``, or the grid is larger than
        :data:`MAX_SCAN_POINTS`.

    Examples
    --------
    >>> _simplex_grid(2, 2)
    ((0, 2), (1, 1), (2, 0))
    >>> len(_simplex_grid(3, 1))
    3
    >>> sum(_simplex_grid(3, 2)[0])
    2
    """
    if objectives < 1:
        raise ValueError(f"_simplex_grid: objectives must be >= 1, got {objectives!r}")
    if steps < 1:
        raise ValueError(f"_simplex_grid: steps must be >= 1, got {steps!r}")
    count = math.comb(steps + objectives - 1, objectives - 1)
    if count > MAX_SCAN_POINTS:
        raise ValueError(
            f"_simplex_grid: {count} weight vectors exceeds MAX_SCAN_POINTS "
            f"({MAX_SCAN_POINTS}); reduce steps or use fewer objectives"
        )
    grid: list[tuple[int, ...]] = []
    for bars in itertools.combinations(range(steps + objectives - 1), objectives - 1):
        vector: list[int] = []
        previous = -1
        for bar in bars:
            vector.append(bar - previous - 1)
            previous = bar
        vector.append(steps + objectives - 2 - previous)
        grid.append(tuple(vector))
    return tuple(grid)


# --------------------------------------------------------------------------- #
# sweeps
# --------------------------------------------------------------------------- #
class MultiObjectiveSweep:
    """Pareto points produced under different trade-off weights.

    The container keeps every point a run produced, including one whose
    optimiser did not converge.  Dropping a non-converged point and reporting a
    clean front would hide the fact that part of the scan did not finish, so the
    front is a computed **view** over all points and convergence stays
    inspectable.
    """

    def __init__(
        self,
        problem: MultiObjectiveProblem | None,
        points: Sequence[ParetoPoint],
    ) -> None:
        """Store *points* in production order.

        Parameters
        ----------
        problem : MultiObjectiveProblem, optional
            Objectives the points measure.  May be ``None`` when points are
            assembled by hand rather than from a sweep.
        points : sequence of ParetoPoint
            Points, in the order they were produced.

        Raises
        ------
        TypeError
            If an entry is not a :class:`ParetoPoint`.
        """
        entries = tuple(points)
        for index, entry in enumerate(entries):
            if not isinstance(entry, ParetoPoint):
                raise TypeError(
                    "MultiObjectiveSweep: points must contain ParetoPoint "
                    f"instances, got {type(entry).__name__} at position {index}"
                )
        self._problem = problem
        self._points: tuple[ParetoPoint, ...] = entries

    @property
    def problem(self) -> MultiObjectiveProblem | None:
        """Problem the points belong to, when one was supplied."""
        return self._problem

    @property
    def points(self) -> tuple[ParetoPoint, ...]:
        """Every produced point, in production order."""
        return self._points

    @property
    def front(self) -> tuple[ParetoPoint, ...]:
        """The non-dominated subset of :attr:`points`.

        A computed view over every point, not an alias: ``front is points`` is
        false even when all points lie on the front.
        """
        return tuple(non_dominated(self._points))

    @property
    def converged(self) -> tuple[bool | None, ...]:
        """Convergence flag per point, aligned with :attr:`points`.

        A point carrying no result reports ``None`` rather than being dropped,
        because a shorter tuple would silently misalign with :attr:`points`.
        """
        flags: list[bool | None] = []
        for point in self._points:
            if point.result is None:
                flags.append(None)
            else:
                flags.append(bool(point.result.converged))
        return tuple(flags)

    def __len__(self) -> int:
        """Return the number of produced points."""
        return len(self._points)

    def __iter__(self) -> Iterator[ParetoPoint]:
        """Iterate the points in production order."""
        return iter(self._points)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"MultiObjectiveSweep(points={len(self._points)}, "
            f"front={len(self.front)})"
        )


# --------------------------------------------------------------------------- #
# weight scans
# --------------------------------------------------------------------------- #
def scan_pareto(
    runner: MultiObjectiveCalibrator,
    *,
    steps: int = 2,
) -> MultiObjectiveSweep:
    """Fit every weight vector on an integer simplex and return the sweep.

    A budget of *steps* is distributed over the objectives in every possible
    way, each share normalised to sum to ``1``.  A weight of zero means the
    objective is **not minimised** for that point, but it is still measured
    through the surrogate, so the point stays comparable with the others and
    :func:`non_dominated` can rank it.

    Every objective's weight is set by the scan, so an objective's own
    :attr:`Objective.weight` is deliberately not consulted here -- the scan
    defines the trade-off, not the declaration.

    Parameters
    ----------
    runner : MultiObjectiveCalibrator
        Configured runner.  Its solver settings are reused for every fit and
        it is not mutated.
    steps : int
        Weight budget.  ``2`` gives the three-point edge for two objectives;
        the grid grows as ``comb(steps + n - 1, n - 1)``.

    Returns
    -------
    MultiObjectiveSweep
        Every fitted point, in grid order.

    Raises
    ------
    ValueError
        If *steps* is below ``1``, or the grid is larger than
        :data:`MAX_SCAN_POINTS`.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> from flopy_surrogate.core.inverse import (CalibrationSpace,
    ...                                           FreeParameter, Observation,
    ...                                           ObservationSet)
    >>> from flopy_surrogate.core.multiobjective import (
    ...     MultiObjectiveCalibrator, MultiObjectiveProblem, Objective,
    ...     scan_pareto)
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> class Identity(torch.nn.Module):
    ...     def forward(self, x):
    ...         return x
    >>> space = StateSpace([VariableSpec("head", 2, shape=(2,)),
    ...                     VariableSpec("k", 2, shape=(2,), domain="parameter")])
    >>> heads = ObservationSet(space, [Observation("head", [0], [1.0])])
    >>> flows = ObservationSet(space, [Observation("head", [1], [2.0])])
    >>> problem = MultiObjectiveProblem(
    ...     [Objective("heads", heads), Objective("flows", flows)])
    >>> calibration = CalibrationSpace(space, [FreeParameter("k", -1.0, 1.0)])
    >>> base = np.zeros(4, dtype="float32")
    >>> runner = MultiObjectiveCalibrator(
    ...     Identity(), problem, calibration, base, max_iter=40)
    >>> sweep = scan_pareto(runner, steps=2)
    >>> len(sweep)
    3
    >>> [p.weights["heads"] for p in sweep] == [0.0, 0.5, 1.0]
    True
    >>> [p.weights["flows"] for p in sweep] == [1.0, 0.5, 0.0]
    True
    """
    problem = runner.problem
    grid = _simplex_grid(problem.n_objectives, steps)
    points: list[ParetoPoint] = []
    for vector in grid:
        override: dict[str, float] = {}
        for name, share in zip(problem.names, vector, strict=True):
            override[name] = share / steps
        points.append(runner.run(override))
    return MultiObjectiveSweep(problem, points)


# --------------------------------------------------------------------------- #
# coupled uncertainty
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CoupledUncertainty:
    """Prediction spread of a multi-objective fit, split per variable.

    The spread comes from the parameter covariance estimated on the data that
    actually constrained the fit -- the scalarised observation set at these
    weights -- so parameters that trade off against each other keep their
    **off-diagonal** covariance instead of being treated as independent.  That
    is the coupled part: a diagonal-only treatment understates the spread of a
    prediction that depends on several correlated unknowns.

    ``per_variable`` re-splits the flat packed-state spread from
    :class:`~flopy_surrogate.core.inverse.PredictionUncertainty`, whose fields
    are not per-variable.  Both representations describe the same numbers.

    Parameters
    ----------
    weights : mapping
        Trade-off weights the fit was produced under.
    vector : array-like
        Fitted unknown vector.
    mean : array-like
        Predicted packed state, flat.
    std : array-like
        One-sigma spread per predicted element, flat.
    per_variable : mapping
        The same spread split per variable, in state-space order.
    covariance : array-like
        Parameter covariance over the unknowns.

    Raises
    ------
    TypeError
        If an argument is not an array or a mapping.
    ValueError
        If the per-variable spreads do not sum to the flat spread's length.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.multiobjective import CoupledUncertainty
    >>> spread = CoupledUncertainty(
    ...     dict(heads=0.5, flows=0.5), np.array([0.25]),
    ...     np.array([1.0, 2.0]), np.array([0.1, 0.2]),
    ...     dict(head=np.array([0.1]), k=np.array([0.2])),
    ...     np.array([[0.01]]))
    >>> sorted(spread.per_variable)
    ['head', 'k']
    >>> int(spread.per_variable["head"].size +
    ...     spread.per_variable["k"].size), spread.std.size
    (2, 2)
    """

    weights: Mapping[str, float]
    vector: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    per_variable: Mapping[str, np.ndarray]
    covariance: np.ndarray

    def __post_init__(self) -> None:
        for field_name in ("vector", "mean", "std", "covariance"):
            value = getattr(self, field_name)
            if not isinstance(value, np.ndarray):
                raise TypeError(
                    f"CoupledUncertainty.{field_name} must be an ndarray, got "
                    f"{type(value).__name__}"
                )
        if not isinstance(self.per_variable, Mapping):
            raise TypeError(
                "CoupledUncertainty.per_variable must be a mapping, got "
                f"{type(self.per_variable).__name__}"
            )
        object.__setattr__(self, "vector", np.asarray(self.vector, dtype=np.float64))
        object.__setattr__(self, "mean", np.asarray(self.mean, dtype=np.float64))
        object.__setattr__(self, "std", np.asarray(self.std, dtype=np.float64))
        object.__setattr__(
            self, "covariance", np.asarray(self.covariance, dtype=np.float64)
        )
        object.__setattr__(
            self,
            "per_variable",
            {
                name: np.asarray(values, dtype=np.float64).reshape(-1)
                for name, values in self.per_variable.items()
            },
        )
        total = sum(array.size for array in self.per_variable.values())
        if total != self.std.size:
            raise ValueError(
                f"CoupledUncertainty: per-variable spreads cover {total} elements "
                f"but the flat spread has {self.std.size}"
            )

    @property
    def names(self) -> tuple[str, ...]:
        """Variable names present in :attr:`per_variable`."""
        return tuple(sorted(self.per_variable))

    def spread(self, name: str) -> np.ndarray:
        """Return the one-sigma spread of variable *name*.

        Raises
        ------
        KeyError
            If no variable carries that name.
        """
        if name not in self.per_variable:
            raise KeyError(
                f"CoupledUncertainty: no variable named '{name}'"
            )
        return self.per_variable[name]

    @classmethod
    def from_uncertainty(
        cls,
        weights: Mapping[str, float],
        uncertainty: PredictionUncertainty,
    ) -> "CoupledUncertainty":
        """Build the record from a propagated single-objective uncertainty.

        This is the only route from
        :class:`~flopy_surrogate.core.inverse.PredictionUncertainty` to this
        type, so the mapping between the two per-variable representations is
        defined in exactly one place and cannot drift.

        Note the **shape difference**: that class stores
        ``per_variable[name]["mean"]`` and ``per_variable[name]["std"]``,
        while this class stores the flat spread per variable.  Only ``std`` is
        carried across; ``mean`` stays on the original record.

        Parameters
        ----------
        weights : mapping
            Trade-off weights the fit was produced under.
        uncertainty : PredictionUncertainty
            Propagated uncertainty of the fit.

        Returns
        -------
        CoupledUncertainty
            The same numbers, split per variable, tagged with the weights.

        Raises
        ------
        TypeError
            If *uncertainty* is not a
            :class:`~flopy_surrogate.core.inverse.PredictionUncertainty`.

        Examples
        --------
        >>> import numpy as np
        >>> from flopy_surrogate.core.inverse import (CalibrationSpace,
        ...                                           FreeParameter, Observation,
        ...                                           ObservationSet,
        ...                                           PredictionUncertainty)
        >>> from flopy_surrogate.core.multiobjective import CoupledUncertainty
        >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
        >>> space = StateSpace([VariableSpec("head", 2, shape=(2,)),
        ...                     VariableSpec("k", 2, shape=(2,),
        ...                                 domain="parameter")])
        >>> observations = ObservationSet(
        ...     space, [Observation("head", [0, 1], [1.0, 1.0])])
        >>> calibration = CalibrationSpace(
        ...     space, [FreeParameter("k", -1.0, 1.0)])
        >>> uncertainty = PredictionUncertainty(
        ...     space=calibration, vector=np.zeros(2), misfit=1.0,
        ...     mean=np.array([3.0, 4.0, 5.0, 6.0]),
        ...     std=np.array([0.1, 0.2, 0.5, 0.6]),
        ...     covariance=np.eye(2) * 0.25,
        ...     per_variable=dict(
        ...         head=dict(mean=np.array([3.0, 4.0]),
        ...                   std=np.array([0.1, 0.2])),
        ...         k=dict(mean=np.array([5.0, 6.0]),
        ...                std=np.array([0.5, 0.6]))))
        >>> record = CoupledUncertainty.from_uncertainty(
        ...     dict(heads=1.0), uncertainty)
        >>> record.names
        ('head', 'k')
        >>> float(record.spread("k")[0])
        0.5
        >>> int(record.std.size)
        4
        """
        if not isinstance(uncertainty, PredictionUncertainty):
            raise TypeError(
                "from_uncertainty(): expected a PredictionUncertainty, got "
                f"{type(uncertainty).__name__}"
            )
        return cls(
            weights=weights,
            vector=uncertainty.vector,
            mean=uncertainty.mean,
            std=uncertainty.std,
            per_variable={
                name: np.asarray(values["std"], dtype=np.float64)
                for name, values in uncertainty.per_variable.items()
            },
            covariance=uncertainty.covariance,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe description, using the flat spread.

        The flat ``std`` is used rather than ``per_variable`` so the payload
        keeps one numeric array per field.

        Unlike
        :meth:`~flopy_surrogate.core.inverse.PredictionUncertainty.to_dict`
        there is no ``misfit`` key: a multi-objective fit minimises a weighted
        sum rather than a single scalar, so the record stores the weights and
        leaves the misfits on the :class:`ParetoPoint` that produced it.

        Examples
        --------
        >>> import numpy as np
        >>> from flopy_surrogate.core.multiobjective import CoupledUncertainty
        >>> spread = CoupledUncertainty(
        ...     dict(heads=1.0), np.array([0.0]), np.array([3.0]),
        ...     np.array([0.5]), dict(head=np.array([0.5])),
        ...     np.array([[0.25]]))
        >>> sorted(spread.to_dict())
        ['covariance', 'mean', 'std', 'vector', 'weights']
        """
        return {
            "weights": dict(sorted((n, float(w)) for n, w in self.weights.items())),
            "vector": [float(v) for v in self.vector.reshape(-1)],
            "mean": [float(v) for v in self.mean.reshape(-1)],
            "std": [float(v) for v in self.std.reshape(-1)],
            "covariance": self.covariance.tolist(),
        }

    def __repr__(self) -> str:  # pragma: no cover - trivial
        pairs = ", ".join(
            f"{name}={float(self.spread(name).mean()):.6g}" for name in self.names
        )
        return f"CoupledUncertainty({pairs})"


# --------------------------------------------------------------------------- #
# coupled uncertainty propagation
# --------------------------------------------------------------------------- #
def propagate_coupled(
    runner: MultiObjectiveCalibrator,
    point: ParetoPoint,
    *,
    ridge: float = 1e-6,
) -> CoupledUncertainty:
    """Propagate a multi-objective fit's parameter uncertainty per variable.

    The parameter covariance is estimated on the scalarised observation set at
    *point*'s own weights, so it describes the data that actually constrained
    that fit.  Off-diagonal covariance is carried through the propagation
    rather than dropped, which is what makes the spread **coupled**: a
diagonal-only treatment understates the spread of a prediction that depends on
    several unknowns moving together.

    The propagation itself is delegated to
    :meth:`~flopy_surrogate.core.inverse.Calibrator.propagate`, the verified
    single-objective path, and :meth:`CoupledUncertainty.from_uncertainty`
    supplies the per-variable split.  Nothing here re-derives a Jacobian.

    ``point.result`` is passed explicitly, so the reported vector and the
    spread always describe the same fit -- the solver is never re-run.

    Parameters
    ----------
    runner : MultiObjectiveCalibrator
        Configured runner; it is not mutated.
    point : ParetoPoint
        Fitted point whose uncertainty is propagated.
    ridge : float
        Relative ridge added to the Gauss-Newton Hessian before inversion.

    Returns
    -------
    CoupledUncertainty
        Per-variable one-sigma spread with the trade-off weights attached.

    Raises
    ------
    TypeError
        If *runner* or *point* is of the wrong type.

    Notes
    -----
    An unknown that no objective constrains keeps only the ridge floor, so its
    spread is large by construction.  That is the honest answer, not a defect,
    and it is visible in the reported covariance.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> from flopy_surrogate.core.inverse import (CalibrationSpace,
    ...                                           FreeParameter, Observation,
    ...                                           ObservationSet)
    >>> from flopy_surrogate.core.multiobjective import (
    ...     CoupledUncertainty, MultiObjectiveCalibrator,
    ...     MultiObjectiveProblem, Objective, propagate_coupled)
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> class Head(torch.nn.Module):
    ...     def forward(self, x):
    ...         out = x.clone()
    ...         out[:, 0] = x[:, 2]
    ...         return out
    >>> space = StateSpace([VariableSpec("head", 2, shape=(2,)),
    ...                     VariableSpec("k", 2, shape=(2,),
    ...                                 domain="parameter")])
    >>> heads = ObservationSet(space, [Observation("head", [0], [1.0])])
    >>> flows = ObservationSet(space, [Observation("head", [1], [2.0])])
    >>> problem = MultiObjectiveProblem([Objective("heads", heads),
    ...                                  Objective("flows", flows)])
    >>> calibration = CalibrationSpace(
    ...     space, [FreeParameter("k", -1.0, 1.0)])
    >>> base = np.zeros(4, dtype="float32")
    >>> runner = MultiObjectiveCalibrator(Head(), problem, calibration,
    ...                                   base, max_iter=60)
    >>> point = runner.run()
    >>> record = propagate_coupled(runner, point)
    >>> isinstance(record, CoupledUncertainty)
    True
    >>> record.names
    ('head', 'k')
    >>> [int(record.spread(name).size) for name in record.names]
    [2, 2]
    >>> [round(float(v), 3) for v in record.spread("head")]
    [1.0, 0.0]
    >>> round(float(record.spread("k")[0]), 3)
    1.0
    >>> int(record.std.size)
    4
    """
    if not isinstance(runner, MultiObjectiveCalibrator):
        raise TypeError(
            "propagate_coupled(): runner must be a MultiObjectiveCalibrator, "
            f"got {type(runner).__name__}"
        )
    if not isinstance(point, ParetoPoint):
        raise TypeError(
            f"propagate_coupled(): expected a ParetoPoint, got "
            f"{type(point).__name__}"
        )
    solver = runner.solver(point.weights)
    uncertainty = solver.propagate(point.result, ridge=ridge)
    return CoupledUncertainty.from_uncertainty(point.weights, uncertainty)
