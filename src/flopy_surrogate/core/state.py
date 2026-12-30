"""Generalised multi-variable state representation (roadmap R8.1).

Roadmap item **R8.1** (general-purpose multi-physics state prediction) starts
from an audit finding: the pipeline is head-shaped end to end.  Both
environments read exactly one output field --
:meth:`~flopy_surrogate.env.flopy_env.FloPyGroundwaterEnv.get_state` and
:meth:`~flopy_surrogate.env.mf6_env.MF6FileEnv.get_state` return a single flat
``float32`` vector taken from ``*.hds`` -- every model is constructed from a
scalar ``in_dim``/``out_dim`` pair, and nothing records *which* physical
quantity a vector element stands for.

This module provides the representation the near-term R8.1 stage calls for:
a per-variable descriptor (:class:`VariableSpec`), an ordered container that
carries that metadata (:class:`StateSpace`) and a validated multi-variable
state (:class:`MultiVariableState`).

Design constraints observed:

* pure NumPy -- no MODFLOW import, no file I/O, no torch dependency,
* **backward compatible** -- a one-variable state space *is* the classic head
  field, so nothing that exists today has to change,
* **no invented physics** -- package and variable names are supplied by the
  caller.  This module deliberately hard-codes no MODFLOW 6 package names,
  because availability depends on the active models, packages and output
  configuration of a simulation (the roadmap's coverage caveat).

Examples
--------
>>> import numpy as np
>>> from flopy_surrogate.core.state import StateSpace, VariableSpec
>>> space = StateSpace(
...     [
...         VariableSpec("head", 6, shape=(2, 3), units="m"),
...         VariableSpec("concentration", 6, shape=(2, 3), units="mg/l", model="gwt0"),
...     ],
...     name="gwf0+gwt0",
... )
>>> sorted(space.names)
['concentration', 'head']
>>> vector = space.pack({"head": np.arange(6), "concentration": np.zeros(6)})
>>> vector.shape
(12,)
>>> vector[:6].tolist()
[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
>>> sorted(space.unpack(vector))
['concentration', 'head']
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Allowed values for :attr:`VariableSpec.domain`.
DOMAINS = ("state", "parameter")


def _prod(values: Sequence[int]) -> int:
    total = 1
    for value in values:
        total *= int(value)
    return total


@dataclass(frozen=True)
class VariableSpec:
    """Metadata describing one state variable of a simulation.

    Parameters
    ----------
    name : str
        Unique variable name, e.g. ``"head"``, ``"concentration"`` or
        ``"temperature"``.  Free-form: the library does not validate it
        against MODFLOW 6 package names.
    size : int
        Number of elements in the flattened variable.
    shape : tuple of int, optional
        Layout of the flattened field, e.g. ``(nlay, nrow, ncol)``.  When
        given it must multiply to *size*.
    domain : str
        ``"state"`` (a prognostic physical state) or ``"parameter"`` (an
        input such as a pumping rate).  Default ``"state"``.
    units : str, optional
        Physical units, for documentation and plotting.
    model : str, optional
        Name of the MODFLOW model the variable belongs to (e.g. ``"gwf0"``).
        Informational only.
    grid : tuple of int, optional
        ``(nlay, nrow, ncol)`` of the DIS grid; must multiply to *size*.

    Raises
    ------
    ValueError
        On an empty name, a non-positive size, or an inconsistent
        ``shape``/``grid``/``domain``.

    Examples
    --------
    >>> spec = VariableSpec("head", 4, shape=(1, 2, 2), units="m")
    >>> (spec.size, spec.shape, spec.is_state)
    (4, (1, 2, 2), True)
    >>> VariableSpec("recharge", 4, shape=(1, 2, 2), domain="parameter").is_parameter
    True
    """

    name: str
    size: int
    shape: tuple[int, ...] | None = None
    domain: str = "state"
    units: str | None = None
    model: str | None = None
    grid: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("VariableSpec.name must be a non-empty string")
        if int(self.size) < 1:
            raise ValueError(
                f"VariableSpec '{self.name}': size must be >= 1, got {self.size}"
            )
        object.__setattr__(self, "size", int(self.size))

        if self.shape is not None:
            shape = tuple(int(s) for s in self.shape)
            if any(s < 1 for s in shape):
                raise ValueError(
                    f"VariableSpec '{self.name}': shape entries must be >= 1, got {shape}"
                )
            if _prod(shape) != self.size:
                raise ValueError(
                    f"VariableSpec '{self.name}': size {self.size} does not match "
                    f"shape {shape} (product {_prod(shape)})"
                )
            object.__setattr__(self, "shape", shape)

        if self.domain not in DOMAINS:
            raise ValueError(
                f"VariableSpec '{self.name}': domain must be one of {DOMAINS}, "
                f"got {self.domain!r}"
            )

        if self.grid is not None:
            grid = tuple(int(g) for g in self.grid)
            if len(grid) != 3:
                raise ValueError(
                    f"VariableSpec '{self.name}': grid must be (nlay, nrow, ncol), "
                    f"got {grid}"
                )
            if _prod(grid) != self.size:
                raise ValueError(
                    f"VariableSpec '{self.name}': grid {grid} does not multiply "
                    f"to size {self.size}"
                )
            object.__setattr__(self, "grid", grid)

    @property
    def is_state(self) -> bool:
        """True when this variable is a predicted physical state."""
        return self.domain == "state"

    @property
    def is_parameter(self) -> bool:
        """True when this variable is an input (forcing) rather than a state."""
        return self.domain == "parameter"

    def reshape(self, values: Any) -> np.ndarray:
        """Return *values* as a ``float32`` array in this variable's shape.

        Raises
        ------
        ValueError
            If no ``shape`` was declared for this variable.
        """
        if self.shape is None:
            raise ValueError(f"VariableSpec '{self.name}' declares no shape")
        return np.asarray(values, dtype=np.float32).reshape(self.shape)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly mapping (tuples become lists)."""
        return {
            "name": self.name,
            "size": self.size,
            "shape": None if self.shape is None else list(self.shape),
            "domain": self.domain,
            "units": self.units,
            "model": self.model,
            "grid": None if self.grid is None else list(self.grid),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VariableSpec:
        """Rebuild a spec from :meth:`to_dict` output."""
        shape = payload.get("shape")
        grid = payload.get("grid")
        return cls(
            name=payload["name"],
            size=payload["size"],
            shape=None if shape is None else tuple(shape),
            domain=payload.get("domain", "state"),
            units=payload.get("units"),
            model=payload.get("model"),
            grid=None if grid is None else tuple(grid),
        )


class StateSpace:
    """An ordered, metadata-carrying collection of :class:`VariableSpec`.

    The space defines the flat vector layout: concatenating the flattened
    variables in declaration order gives one ``float32`` vector, exactly like
    the single head field used everywhere else in this package.

    Parameters
    ----------
    specs : sequence or mapping of VariableSpec
        Variable descriptors in layout order.  A mapping is accepted for
        readability; insertion order is preserved.
    name : str
        Optional label for the space (e.g. ``"gwf0+gwt0"``).

    Raises
    ------
    TypeError
        If an entry is not a :class:`VariableSpec`.
    ValueError
        If two entries share a name, or the collection is empty.

    Examples
    --------
    >>> space = StateSpace([VariableSpec("head", 4, shape=(1, 2, 2))])
    >>> space.names
    ('head',)
    >>> space.slice_of("head")
    slice(0, 4, None)
    >>> space.total_size
    4
    """

    def __init__(self, specs: Any, name: str = "state") -> None:
        if isinstance(specs, Mapping):
            items = list(specs.values())
        else:
            items = list(specs)
        if not items:
            raise ValueError("StateSpace requires at least one VariableSpec")
        for spec in items:
            if not isinstance(spec, VariableSpec):
                raise TypeError(
                    f"StateSpace expects VariableSpec instances, got {type(spec).__name__}"
                )
        seen: set[str] = set()
        for spec in items:
            if spec.name in seen:
                raise ValueError(f"duplicate variable name '{spec.name}' in StateSpace")
            seen.add(spec.name)

        self.name = str(name)
        self._specs: tuple[VariableSpec, ...] = tuple(items)
        self._index: dict[str, int] = {s.name: i for i, s in enumerate(self._specs)}
        self._spans: dict[str, tuple[int, int]] = {}
        offset = 0
        for spec in self._specs:
            self._spans[spec.name] = (offset, offset + spec.size)
            offset += spec.size

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    @property
    def specs(self) -> tuple[VariableSpec, ...]:
        """Variable descriptors in layout order."""
        return self._specs

    @property
    def names(self) -> tuple[str, ...]:
        """Variable names in layout order."""
        return tuple(s.name for s in self._specs)

    @property
    def spec_of(self) -> dict[str, VariableSpec]:
        """Mapping of variable name to descriptor."""
        return {s.name: s for s in self._specs}

    @property
    def total_size(self) -> int:
        """Length of the flattened vector over all variables."""
        return sum(s.size for s in self._specs)

    @property
    def state_specs(self) -> tuple[VariableSpec, ...]:
        """Descriptors whose domain is ``\"state\"``."""
        return tuple(s for s in self._specs if s.is_state)

    @property
    def parameter_specs(self) -> tuple[VariableSpec, ...]:
        """Descriptors whose domain is ``\"parameter\"``."""
        return tuple(s for s in self._specs if s.is_parameter)

    @property
    def state_names(self) -> tuple[str, ...]:
        """Names of the state-domain variables."""
        return tuple(s.name for s in self.state_specs)

    @property
    def state_size(self) -> int:
        """Flattened size of the state-domain variables only."""
        return sum(s.size for s in self.state_specs)

    @property
    def is_single_variable(self) -> bool:
        """True when the space holds exactly one variable."""
        return len(self._specs) == 1

    def dim_of(self, name: str) -> int:
        """Return the flattened size of variable *name*."""
        return self._require(name).size

    def slice_of(self, name: str) -> slice:
        """Return the slice *name* occupies inside the flat vector."""
        start, stop = self._spans[self._require(name).name]
        return slice(start, stop)

    def state_space(self, name: str | None = None) -> StateSpace:
        """Return a sub-space holding only the state-domain variables.

        This is the predicted quantity when parameters share the input layout.

        Raises
        ------
        ValueError
            If the space declares no state-domain variable.
        """
        specs = self.state_specs
        if not specs:
            raise ValueError(
                f"StateSpace '{self.name}' declares no state-domain variable"
            )
        return StateSpace(specs, name=name or f"{self.name}:state")

    def project(self, names: Sequence[str]) -> StateSpace:
        """Return a sub-space with the given variables, in the given order.

        Raises
        ------
        KeyError
            If a name is unknown.
        """
        return StateSpace(
            [self._require(n) for n in names], name=f"{self.name}:projected"
        )

    # ------------------------------------------------------------------ #
    # pack / unpack
    # ------------------------------------------------------------------ #
    def pack(self, values: Mapping[str, Any]) -> np.ndarray:
        """Concatenate *values* into one flat ``float32`` vector.

        Parameters
        ----------
        values : mapping
            One entry per variable.  Missing or extra names are errors rather
            than silent zeros.

        Raises
        ------
        KeyError
            On a missing or unknown variable name.
        ValueError
            If an array does not have the declared size.
        """
        missing = [n for n in self.names if n not in values]
        if missing:
            raise KeyError(f"pack(): missing variable(s) {missing}")
        extra = [n for n in values if n not in self._index]
        if extra:
            raise KeyError(f"pack(): unknown variable(s) {extra}")

        out = np.empty(self.total_size, dtype=np.float32)
        for spec in self._specs:
            start, stop = self._spans[spec.name]
            array = np.asarray(values[spec.name], dtype=np.float32)
            if array.size != spec.size:
                raise ValueError(
                    f"pack(): variable '{spec.name}' has size {array.size}, "
                    f"expected {spec.size}"
                )
            out[start:stop] = array.reshape(-1)
        return out

    def unpack(self, vector: Any) -> dict[str, np.ndarray]:
        """Split one flat vector back into per-variable ``float32`` arrays.

        Raises
        ------
        ValueError
            If the vector length does not match :attr:`total_size`.
        """
        data = np.asarray(vector, dtype=np.float32).reshape(-1)
        if data.size != self.total_size:
            raise ValueError(
                f"unpack(): vector has {data.size} elements, expected "
                f"{self.total_size} for state space '{self.name}'"
            )
        # ``_spans`` stores ``(start, stop)`` tuples, so build the slice explicitly.
        return {
            name: data[start:stop]
            for name, (start, stop) in self._spans.items()
        }

    # ------------------------------------------------------------------ #
    # serialisation and dunder helpers
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the space."""
        return {
            "name": self.name,
            "variables": [spec.to_dict() for spec in self._specs],
            "total_size": self.total_size,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> StateSpace:
        """Rebuild a space from :meth:`to_dict` output."""
        return cls(
            [VariableSpec.from_dict(v) for v in payload["variables"]],
            name=payload.get("name", "state"),
        )

    def _require(self, name: str) -> VariableSpec:
        if name not in self._index:
            available = ", ".join(self.names)
            raise KeyError(f"unknown variable '{name}'; available: {available}")
        return self._specs[self._index[name]]

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self):
        return iter(self._specs)

    def __contains__(self, name: object) -> bool:
        return name in self._index

    def __getitem__(self, name: str) -> VariableSpec:
        return self._require(name)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"StateSpace(name={self.name!r}, variables={list(self.names)}, "
            f"total_size={self.total_size})"
        )


class MultiVariableState:
    """One snapshot of every variable in a :class:`StateSpace`.

    Parameters
    ----------
    space : StateSpace
        Layout and metadata.
    values : mapping
        One array per variable.  Arrays are stored as contiguous ``float32``.

    Raises
    ------
    KeyError
        On a missing or unknown variable name.
    ValueError
        If an array does not match the declared variable size.

    Examples
    --------
    >>> space = StateSpace([VariableSpec("head", 4, shape=(1, 2, 2))])
    >>> state = MultiVariableState(space, {"head": np.arange(4, dtype=float)})
    >>> state.field("head").shape
    (1, 2, 2)
    >>> len(state)
    1
    >>> float(state.vector.sum())
    6.0
    """

    def __init__(self, space: StateSpace, values: Mapping[str, Any]) -> None:
        if not isinstance(space, StateSpace):
            raise TypeError(
                f"MultiVariableState expects a StateSpace, got {type(space).__name__}"
            )
        self._space = space
        missing = [n for n in space.names if n not in values]
        if missing:
            raise KeyError(f"MultiVariableState: missing variable(s) {missing}")
        extra = [n for n in values if n not in space]
        if extra:
            raise KeyError(f"MultiVariableState: unknown variable(s) {extra}")

        self._values: dict[str, np.ndarray] = {}
        for spec in space.specs:
            array = np.asarray(values[spec.name], dtype=np.float32)
            if array.size != spec.size:
                raise ValueError(
                    f"variable '{spec.name}' has size {array.size}, "
                    f"expected {spec.size}"
                )
            # Defensive copy: ``np.ascontiguousarray`` does *not* copy an array
            # that is already contiguous float32, so without this ``copy()`` and
            # ``with_values()`` would alias the caller's (or the original
            # state's) buffer and mutating one would corrupt the other.
            self._values[spec.name] = np.array(array.reshape(-1), dtype=np.float32, copy=True)

    @property
    def space(self) -> StateSpace:
        """The state space this snapshot conforms to."""
        return self._space

    @property
    def names(self) -> tuple[str, ...]:
        """Variable names present in this snapshot."""
        return self._space.names

    @property
    def vector(self) -> np.ndarray:
        """Flat ``float32`` view-concatenation of all variables."""
        return self._space.pack(self._values)

    @property
    def values(self) -> dict[str, np.ndarray]:
        """Mapping of variable name to stored ``float32`` array."""
        return dict(self._values)

    def __getitem__(self, name: str) -> np.ndarray:
        return self._values[self._space._require(name).name]

    def field(self, name: str) -> np.ndarray:
        """Return variable *name* in its declared shape.

        Raises
        ------
        ValueError
            If the variable declares no shape.
        """
        spec = self._space._require(name)
        if spec.shape is None:
            raise ValueError(
                f"MultiVariableState: variable '{spec.name}' declares no shape"
            )
        return np.asarray(self._values[spec.name], dtype=np.float32).reshape(spec.shape)

    def get(self, name: str, default: Any = None) -> Any:
        """Return a variable, or *default* when it is not present."""
        return self._values.get(name, default)

    def copy(self) -> MultiVariableState:
        """Return an independent copy."""
        return MultiVariableState(self._space, dict(self._values))

    def project(self, names: Sequence[str]) -> MultiVariableState:
        """Return a new state over a subset of variables, in the given order."""
        return MultiVariableState(self._space.project(names), {n: self[n] for n in names})

    def with_values(self, values: Mapping[str, Any]) -> MultiVariableState:
        """Return a copy with some variables replaced."""
        merged = dict(self._values)
        merged.update(values)
        return MultiVariableState(self._space, merged)

    def __len__(self) -> int:
        return len(self._space)

    def __contains__(self, name: object) -> bool:
        return name in self._space

    def __iter__(self):
        return iter(self.names)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"MultiVariableState(space={self._space.name!r}, variables={list(self.names)})"


__all__ = ["DOMAINS", "MultiVariableState", "StateSpace", "VariableSpec"]
