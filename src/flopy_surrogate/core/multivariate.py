"""Multi-variable datasets, models and accuracy metrics (roadmap R8.1).

:mod:`flopy_surrogate.core.state` defines *what* a multi-variable state is;
this module makes it trainable.  It provides:

* :class:`MultiVariableDataset` -- a PyTorch dataset over packed vectors, with
  validation against the declared :class:`~flopy_surrogate.core.state.StateSpace`,
* :class:`MultiVariablePredictor` -- one sub-network per variable, composed
  from the existing architecture registry,
* :func:`per_variable_metrics` -- accuracy measured **per physical variable**
  instead of as one blended number over an anonymous vector,
* :func:`head_state_space` -- the single-head special case that maps onto the
  environments that exist today.

Integration contract
--------------------
:class:`MultiVariablePredictor` is an ordinary :class:
~flopy_surrogate.models.base.BaseSurrogateModel whose ``in_dim`` and ``out_dim``
both equal :attr:`~flopy_surrogate.core.state.StateSpace.total_size`.  It
therefore drops into :class:`~flopy_surrogate.train.trainer.Trainer`,
:class:`~flopy_surrogate.core.surrogate.SurrogateSimulator`, the checkpoint
format and the CLI **without any of them changing** -- a one-variable space
reproduces exactly the head-only behaviour that exists today.

Examples
--------
>>> import numpy as np
>>> from flopy_surrogate.core.multivariate import MultiVariablePredictor
>>> from flopy_surrogate.core.state import StateSpace, VariableSpec
>>> space = StateSpace([
...     VariableSpec("head", 4, shape=(1, 2, 2), units="m"),
...     VariableSpec("concentration", 4, shape=(1, 2, 2), units="mg/l"),
... ])
>>> model = MultiVariablePredictor(space, arch="mlp", arch_kwargs={"hidden_dims": (16,)})
>>> model.in_dim, model.out_dim
(8, 8)
>>> x = np.random.RandomState(0).rand(3, 8).astype("float32")
>>> pred = model.predict(x)
>>> sorted(pred)
['concentration', 'head']
>>> pred["head"].shape
(3, 4)
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from flopy_surrogate.core.state import MultiVariableState, StateSpace, VariableSpec
from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.registry import get_arch

logger = logging.getLogger(__name__)

#: Relative tolerance used when a metric denominator is (near) zero.
_EPS = 1e-12

#: Architectures whose constructor does not follow the
#: ``(in_dim, out_dim, ...)`` contract and therefore cannot be used as a
#: per-variable sub-network of :class:`MultiVariablePredictor`.
#: ``LSTMSurrogate`` is a sequence model taking ``input_size``/``horizon``;
#: listing it explicitly turns an opaque ``TypeError`` into a clear message.
_NON_VECTOR_ARCHS = frozenset({"lstm"})


def _validate_arch(name: str) -> str:
    """Validate an architecture name and return it unchanged.

    Parameters
    ----------
    name : str
        Candidate architecture name.

    Returns
    -------
    str
        The validated name.

    Raises
    ------
    TypeError
        If *name* is not a string.  Class objects are rejected on purpose: the
        architecture registry is name-based, and overrides are part of
        :meth:`MultiVariablePredictor.architecture_config`, which must stay
        JSON-serialisable.
    ValueError
        If *name* is a known architecture that does not follow the
        ``(in_dim, out_dim, ...)`` contract.
    """
    if not isinstance(name, str):
        raise TypeError(
            "architecture must be a registered name (str) such as 'mlp', got "
            f"{type(name).__name__} instead; choose a vector architecture such "
            "as 'mlp', 'residual_mlp', 'cnn', 'unet', 'fno' or 'fno3d'"
        )
    if name in _NON_VECTOR_ARCHS:
        raise ValueError(
            f"architecture '{name}' does not implement the (in_dim, out_dim) "
            "state-vector contract and cannot be used as a MultiVariablePredictor "
            "sub-network; choose a vector architecture such as 'mlp', "
            "'residual_mlp', 'cnn', 'unet', 'fno' or 'fno3d'"
        )
    return name


def _arch_name_of(override: Any, default: str) -> Any:
    """Extract the architecture name selected by a per-variable override.

    A mapping override selects ``override["arch"]``; any other value is taken
    to be the architecture name itself.  The result is deliberately *not*
    type-checked here, so that :func:`_validate_arch` raises the single,
    consistent error for every call site.

    Parameters
    ----------
    override : mapping or object
        Per-variable architecture override.
    default : str
        Name used when a mapping override omits ``"arch"``.
    """
    if isinstance(override, Mapping):
        return override.get("arch", default)
    return override


def _validate_arch_kwargs(
    arch_name: str,
    cls_: type,
    var_name: str,
    kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Reject keyword arguments that a sub-network cannot accept.

    ``arch_kwargs`` apply to *every* variable, but the architectures do not
    share a constructor: :class:`~flopy_surrogate.models.spatial.CNNHeadPredictor`
    takes ``nrow``/``ncol`` while
    :class:`~flopy_surrogate.models.mlp.MLPHeadPredictor` takes
    ``hidden_dims``.  Combining them -- most often through a per-variable
    ``{"arch": "cnn"}`` override -- would otherwise surface as an opaque
    ``TypeError`` raised deep inside the constructor chain, with no indication
    of which variable or which key was at fault.

    Parameters
    ----------
    arch_name : str
        Registered name of *cls_*, used in the error message.
    cls_ : type
        Sub-network class about to be instantiated.
    var_name : str
        Variable that *cls_* will predict.
    kwargs : mapping
        Merged global and per-variable keyword arguments.

    Returns
    -------
    dict
        The keyword arguments, unchanged when they are all accepted.

    Raises
    ------
    TypeError
        If *kwargs* holds a key *cls_* does not accept.  Classes whose
        signature contains ``**kwargs`` accept anything and are never
        rejected, so deliberately extensible architectures keep working.
    """
    signature = inspect.signature(cls_)
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return dict(kwargs)
    rejected = sorted(key for key in kwargs if key not in signature.parameters)
    if rejected:
        raise TypeError(
            f"variable '{var_name}': architecture '{arch_name}' does not accept "
            f"the keyword argument(s) {rejected}; its signature is "
            f"{signature}. 'arch_kwargs' are merged into every variable's "
            f"overrides, so they must be valid for all architectures in use: "
            f"remove this argument from 'arch_kwargs' (letting each variable "
            f"receive only the arguments it supports) or select architectures "
            f"whose constructors accept the same arguments."
        )
    return dict(kwargs)


# --------------------------------------------------------------------------- #
# convenience space builders
# --------------------------------------------------------------------------- #
def head_state_space(
    nlay: int,
    nrow: int,
    ncol: int,
    name: str = "head",
    units: str = "m",
    model: str | None = None,
) -> StateSpace:
    """Build the single-variable state space used by the head-only workflow.

    This is the bridge to the environments that exist today: both
    :meth:`~flopy_surrogate.env.flopy_env.FloPyGroundwaterEnv.get_state` and
    :meth:`~flopy_surrogate.env.mf6_env.MF6FileEnv.get_state` return one flat
    ``float32`` head vector, so ``space.unpack(vector)[name]`` recovers it and
    ``space.pack({name: vector})`` reproduces it bit for bit.

    Parameters
    ----------
    nlay, nrow, ncol : int
        DIS grid dimensions.
    name : str
        Variable name; ``"head"`` by default.
    units : str
        Head units, recorded as metadata.
    model : str, optional
        MODFLOW model name (e.g. ``"gwf0"``) recorded as metadata.

    Examples
    --------
    >>> space = head_state_space(1, 2, 2)
    >>> space.names, space.total_size
    (('head',), 4)
    >>> h = np.arange(4, dtype="float32")
    >>> float(space.pack({"head": h}).sum())
    6.0
    """
    size = int(nlay) * int(nrow) * int(ncol)
    if size < 1:
        raise ValueError(f"grid must have at least one cell, got {(nlay, nrow, ncol)}")
    return StateSpace(
        [
            VariableSpec(
                name=name,
                size=size,
                shape=(int(nlay), int(nrow), int(ncol)),
                domain="state",
                units=units,
                model=model,
                grid=(int(nlay), int(nrow), int(ncol)),
            )
        ],
        name=f"{name}:{nlay}x{nrow}x{ncol}",
    )


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
class MultiVariableDataset(torch.utils.data.Dataset):
    """PyTorch dataset over packed multi-variable state vectors.

    Parameters
    ----------
    X, Y : np.ndarray
        Input and target vectors, shape ``(N, total_size)``.
    space : StateSpace, optional
        When given, both arrays are validated against the declared layout and
        the space is exposed on the dataset.

    Raises
    ------
    ValueError
        On inconsistent lengths, a width that does not match the state space,
        or empty inputs.

    Examples
    --------
    >>> space = head_state_space(1, 2, 2)
    >>> X = np.zeros((5, 4), dtype="float32")
    >>> Y = np.ones((5, 4), dtype="float32")
    >>> ds = MultiVariableDataset(X, Y, space=space)
    >>> len(ds)
    5
    >>> first = ds[0]
    >>> first[0].shape
    torch.Size([4])
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        space: StateSpace | None = None,
    ) -> None:
        super().__init__()
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        if X.ndim != 2 or Y.ndim != 2:
            raise ValueError(
                f"X and Y must be 2-D (N, total_size), got {X.ndim} and {Y.ndim} D"
            )
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} samples but Y has {Y.shape[0]}"
            )
        if X.shape[0] < 1:
            raise ValueError("dataset is empty: at least one sample is required")
        if X.shape[1] != Y.shape[1]:
            raise ValueError(
                f"X has width {X.shape[1]} but Y has width {Y.shape[1]}"
            )
        if space is not None and X.shape[1] != space.total_size:
            raise ValueError(
                f"array width {X.shape[1]} does not match state space "
                f"'{space.name}' of total_size {space.total_size}"
            )
        self.space = space
        self.X = torch.from_numpy(np.ascontiguousarray(X))
        self.Y = torch.from_numpy(np.ascontiguousarray(Y))

    @classmethod
    def from_states(
        cls,
        states: Sequence[MultiVariableState],
        space: StateSpace | None = None,
    ) -> MultiVariableDataset:
        """Build consecutive ``(state_t, state_t+1)`` pairs from a trajectory.

        Parameters
        ----------
        states : sequence of MultiVariableState
            Snapshots in time order.  All must share one layout; *space* may be
            omitted and then inferred from the first state.

        Raises
        ------
        ValueError
            On fewer than two states or on mismatched layouts.
        """
        if len(states) < 2:
            raise ValueError("from_states() needs at least two states")
        space = space or states[0].space
        X: list[np.ndarray] = []
        Y: list[np.ndarray] = []
        for current, following in zip(states[:-1], states[1:]):
            if current.space is not following.space:
                raise ValueError("from_states(): states come from different spaces")
            X.append(current.vector)
            Y.append(following.vector)
        return cls(np.stack(X), np.stack(Y), space=space)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]

    @property
    def names(self) -> tuple[str, ...]:
        """Variable names when a space is attached, else an empty tuple."""
        return () if self.space is None else self.space.names


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class MultiVariablePredictor(BaseSurrogateModel):
    """One sub-network per state variable, composed into a single model.

    The input and output are packed vectors over the whole
    :class:`~flopy_surrogate.core.state.StateSpace`, so the model satisfies the
    existing ``(B, in_dim) -> (B, out_dim)`` contract with
    ``in_dim == out_dim == total_size``.  Every variable gets its own head over
    the shared input, which keeps the per-variable representation explicit
    instead of hiding several physical quantities inside one anonymous slice.

    Parameters
    ----------
    space : StateSpace
        Layout defining variable names, sizes and order.
    arch : str
        Default architecture name for every variable, looked up in the
        architecture registry (``"mlp"`` by default).
    per_variable : mapping, optional
        Per-variable override: a value is either an architecture name or a
        mapping of keyword arguments for that variable, e.g.
        ``{"concentration": {"hidden_dims": (128,)}}``.
    arch_kwargs : mapping, optional
        Keyword arguments forwarded to every sub-network that does not override
        them (for example ``nrow``/``ncol`` for a spatial architecture).

    Raises
    ------
    TypeError
        If *space* is not a :class:`StateSpace`.
    KeyError
        If an architecture name is unknown or *per_variable* names a variable
        that the space does not contain.

    Notes
    -----
    Sub-networks are held in an :class:`torch.nn.ModuleDict`, so checkpoint
    keys carry the variable name (``head.net.0.weight``) and a checkpoint
    cannot silently swap the meaning of two variables.

    Examples
    --------
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(1, 2, 2)),
    ...     VariableSpec("temperature", 4, shape=(1, 2, 2), units="degC"),
    ... ])
    >>> model = MultiVariablePredictor(
    ...     space, arch="mlp", arch_kwargs={"hidden_dims": (8,)}
    ... )
    >>> sorted(model.vars)
    ['head', 'temperature']
    >>> model.state_size()
    (8, 8)
    >>> y = model(torch.zeros(2, 8))
    >>> tuple(y.shape)
    (2, 8)
    """

    def __init__(
        self,
        space: StateSpace,
        arch: str = "mlp",
        *,
        per_variable: Mapping[str, Any] | None = None,
        arch_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(space, StateSpace):
            raise TypeError(
                f"MultiVariablePredictor expects a StateSpace, got {type(space).__name__}"
            )
        super().__init__(space.total_size, space.total_size)
        overrides = dict(per_variable or {})
        unknown = [n for n in overrides if n not in space]
        if unknown:
            raise KeyError(
                f"per_variable names unknown variable(s) {unknown}; "
                f"available: {list(space.names)}"
            )
        arch = _validate_arch(arch)
        for var_name, override in overrides.items():
            _validate_arch(_arch_name_of(override, arch))
        self.space = space
        self.arch = arch
        self._arch_kwargs: dict[str, Any] = dict(arch_kwargs or {})
        self._overrides: dict[str, Any] = overrides

        self.vars: nn.ModuleDict = nn.ModuleDict()
        for spec in space.specs:
            name = spec.name
            if name in overrides:
                override = overrides[name]
                if isinstance(override, Mapping):
                    arch_name = override.get("arch", self.arch)
                    kwargs = {**self._arch_kwargs, **override}
                    kwargs.pop("arch", None)
                else:
                    arch_name = str(override)
                    kwargs = dict(self._arch_kwargs)
            else:
                arch_name = self.arch
                kwargs = dict(self._arch_kwargs)
            cls_ = get_arch(arch_name)
            kwargs = _validate_arch_kwargs(arch_name, cls_, name, kwargs)
            self.vars[name] = cls_(
                in_dim=self.in_dim, out_dim=spec.size, **kwargs
            )
        logger.info(
            "MultiVariablePredictor: %d variable(s) %s over total_size %d",
            len(self.vars), list(self.vars), self.in_dim,
        )

    # ------------------------------------------------------------------ #
    # introspection
    # ------------------------------------------------------------------ #
    @property
    def variable_dims(self) -> dict[str, int]:
        """Flattened size of every variable, in layout order."""
        return {spec.name: spec.size for spec in self.space.specs}

    @property
    def slices(self) -> dict[str, slice]:
        """Slice each variable occupies inside the packed vector."""
        return {spec.name: self.space.slice_of(spec.name) for spec in self.space.specs}

    def arch_of(self, name: str) -> type:
        """Return the sub-network class used for variable *name*.

        Parameters
        ----------
        name : str
            Variable name present in the state space.

        Returns
        -------
        type
            The registered architecture class built for that variable.
        """
        override = self._overrides.get(name)
        arch_name = self.arch if override is None else _arch_name_of(override, self.arch)
        return get_arch(arch_name)

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a packed input vector to a packed output vector.

        Parameters
        ----------
        x : torch.Tensor
            Batch of packed states, shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            Concatenated per-variable predictions, shape ``(B, out_dim)``.

        Raises
        ------
        ValueError
            If the last axis is not ``in_dim``.
        """
        if x.shape[-1] != self.in_dim:
            raise ValueError(
                f"expected input of width {self.in_dim}, got {tuple(x.shape)}"
            )
        return torch.cat(
            [self.vars[spec.name](x) for spec in self.space.specs], dim=-1
        )

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Run one forward pass and return per-variable ``float32`` arrays.

        Parameters
        ----------
        x : np.ndarray
            Single packed vector ``(in_dim,)`` or batch ``(B, in_dim)``.

        Returns
        -------
        dict
            Variable name to array of shape ``(B, size)``.
        """
        self.eval()
        data = np.atleast_2d(np.ascontiguousarray(np.asarray(x, dtype=np.float32)))
        if data.shape[-1] != self.in_dim:
            raise ValueError(
                f"expected width {self.in_dim}, got {tuple(data.shape)}"
            )
        t = torch.from_numpy(data).to(next(self.vars.parameters()).device)
        out = self.forward(t).cpu().numpy()
        # ``out`` is ``(B, total_size)``: slice the feature axis, not the batch.
        return {name: out[:, sl] for name, sl in self.slices.items()}

    @torch.no_grad()
    def predict_state(
        self, x: np.ndarray, space: StateSpace | None = None
    ) -> MultiVariableState:
        """Return the prediction as a validated :class:`MultiVariableState`.

        Parameters
        ----------
        x : np.ndarray
            Single packed vector or batch ``(B, in_dim)``.  A batch returns a
            state per batch element in ``space`` order.
        space : StateSpace, optional
            Target layout; defaults to the model's own space.
        """
        space = space or self.space
        parts = self.predict(x)
        return MultiVariableState(
            space, {name: parts[name][0] for name in space.names}
        )

    # ------------------------------------------------------------------ #
    # serialisation
    # ------------------------------------------------------------------ #
    def architecture_config(self) -> dict:
        """Return constructor kwargs that rebuild this model exactly.

        Returns
        -------
        dict
            Includes the full state-space description, so the rebuilt model
            reproduces the same layout.
        """
        return {
            "space": self.space.to_dict(),
            "arch": self.arch,
            "per_variable": dict(self._overrides),
            "arch_kwargs": dict(self._arch_kwargs),
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> MultiVariablePredictor:
        """Rebuild a predictor from :meth:`architecture_config` output."""
        payload = dict(config)
        space_payload = payload.pop("space")
        if isinstance(space_payload, StateSpace):
            space = space_payload
        else:
            space = StateSpace.from_dict(space_payload)
        return cls(space, **payload)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"MultiVariablePredictor(space={self.space.name!r}, "
            f"arch={self.arch!r}, total_size={self.in_dim})"
        )


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def per_variable_metrics(
    predictions: Mapping[str, Any],
    targets: Mapping[str, Any],
    space: StateSpace | None = None,
) -> dict[str, dict[str, float]]:
    """Measure accuracy separately for every physical variable.

    A single RMSE over the packed vector is dominated by whichever variable has
    the largest magnitude, so it cannot answer *how good is the head
    prediction*.  This returns MAE, RMSE, maximum absolute error and Nash
    Sutcliffe efficiency per variable -- measured, never an invented threshold.

    Parameters
    ----------
    predictions, targets : mapping
        Variable name to array.  Packed vectors are accepted when *space* is
        given, in which case they are unpacked first.
    space : StateSpace, optional
        Layout used to unpack flat ``predictions``/``targets``.

    Raises
    ------
    KeyError
        If a variable is missing from either mapping.
    ValueError
        On a shape mismatch or a mismatched variable set.

    Returns
    -------
    dict
        ``{name: {"mae": ..., "rmse": ..., "max_abs": ..., "nse": ...}}``.
        ``nse`` is ``float("nan")`` when the target has (near) zero variance,
        because the efficiency score is undefined there.

    Examples
    --------
    >>> target = {"head": np.array([1.0, 2.0, 3.0], dtype="float32")}
    >>> metrics = per_variable_metrics(target, target)
    >>> head = metrics["head"]
    >>> head["mae"]
    0.0
    >>> head["nse"]
    1.0
    """
    if space is not None and all(
        isinstance(v, np.ndarray) and v.ndim == 1 and v.size == space.total_size
        for v in list(predictions.values()) + list(targets.values())
    ):
        predictions = {**space.unpack(list(predictions.values())[0]), **predictions}
        targets = {**space.unpack(list(targets.values())[0]), **targets}

    missing = [n for n in predictions if n not in targets]
    extra = [n for n in targets if n not in predictions]
    if missing or extra:
        raise ValueError(
            f"variable mismatch between predictions {sorted(predictions)} and "
            f"targets {sorted(targets)}"
        )

    out: dict[str, dict[str, float]] = {}
    for name, raw_pred in predictions.items():
        pred = np.asarray(raw_pred, dtype=np.float64).reshape(-1)
        true = np.asarray(targets[name], dtype=np.float64).reshape(-1)
        if pred.size != true.size:
            raise ValueError(
                f"variable '{name}': prediction has {pred.size} elements but "
                f"target has {true.size}"
            )
        err = pred - true
        denom = float(np.sum((true - true.mean()) ** 2))
        nse = 1.0 - float(np.sum(err**2)) / denom if denom > _EPS else float("nan")
        out[name] = {
            "mae": float(np.mean(np.abs(err))) if err.size else float("nan"),
            "rmse": float(np.sqrt(np.mean(err**2))) if err.size else float("nan"),
            "max_abs": float(np.max(np.abs(err))) if err.size else float("nan"),
            "nse": nse,
        }
    return out


__all__ = [
    "MultiVariableDataset",
    "MultiVariablePredictor",
    "head_state_space",
    "per_variable_metrics",
]
