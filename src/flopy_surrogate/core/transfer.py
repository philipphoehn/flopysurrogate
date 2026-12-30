"""Cross-discretisation transfer for surrogate inference (roadmap R8.2).

A trained surrogate is tied to the MODFLOW 6 discretisation it was fitted
against.  This module moves a state *field* between grids so that a surrogate
can be queried on a different spatial discretisation of the same physical
domain.

Three capability classes exist and they are **not** equivalent:

``exact``
    The spectral models (:class:`~flopy_surrogate.models.fno.FNOHeadPredictor`
    and :class:`~flopy_surrogate.models.fno3d.FNO3DHeadPredictor`) allocate
    their spectral-convolution output from the *input* shape and use 1x1
    lifting and projection, so none of their learned weights depend on the
    construction grid.  Their ``forward_at_grid`` evaluates the operator
    directly on the target grid.
``resample``
    A model that emits a field but cannot re-evaluate its operator elsewhere
    (currently ``UNetHeadPredictor`` with ``out_dim == nrow * ncol``) is
    evaluated on its native grid: the field is resampled there, the model
    runs, and the result is resampled back.  The model never sees the target
    discretisation, so this is an approximation.
``unsupported``
    Anything that does not emit a spatial field.  That covers the dense
    models (:class:`~flopy_surrogate.models.mlp.MLPHeadPredictor`,
    :class:`~flopy_surrogate.models.lstm.LSTMSurrogate`) and
    :class:`~flopy_surrogate.models.spatial.CNNHeadPredictor`, whose
    ``AdaptiveAvgPool2d((1, 1))`` head collapses the grid even when
    ``out_dim`` happens to equal the cell count.

Capability comes from what a model declares about its own output through
``BaseSurrogateModel.field_grid``; nothing here inspects module internals,
so a custom architecture is classified by its declaration.

Interpolation defaults to bilinear (2-D grids) or trilinear (3-D grids) with
``align_corners=False``.  Pass ``mode="nearest"`` or ``mode="area"`` for
piecewise-constant fields, where smoothing would be physically wrong.

Fields are flat vectors on both sides, matching the packed-state contract
used elsewhere in the library.

Examples
--------
>>> import numpy as np
>>> coarse = resample_state(np.arange(16, dtype=np.float32), (4, 4), (2, 2))
>>> coarse.shape
(4,)
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as Fn

CAPABILITY_EXACT = "exact"
CAPABILITY_RESAMPLE = "resample"
CAPABILITY_UNSUPPORTED = "unsupported"

# torch mode names per number of spatial dimensions, after alias resolution.
_TORCH_MODES = {
    2: {"bilinear", "bicubic", "nearest", "area"},
    3: {"trilinear", "nearest", "area"},
}

# User-facing modes whose torch name depends on the tensor dimensionality.
_ALIAS = {
    "linear": {2: "bilinear", 3: "trilinear"},
    "cubic": {2: "bicubic", 3: "trilinear"},
}

# torch rejects align_corners for nearest and area.
_ALIGN_CORNER_MODES = {"bilinear", "bicubic", "trilinear"}

_REQUESTABLE_MODES = "linear, cubic, nearest, area"


def _grid_tuple(grid: object, name: str) -> tuple[int, ...]:
    """Normalise and validate a grid as ``(nrow, ncol)`` or ``(nlay, nrow, ncol)``."""
    # Narrowed before iterating: ``object`` carries no ``__iter__``, and a
    # non-iterable argument must report the same ``ValueError`` the generator
    # used to raise through ``TypeError``.  A ``ValueError`` from ``int(v)``
    # still propagates untouched.
    if not isinstance(grid, Iterable):
        raise ValueError(f"{name} grid {grid!r} must be a sequence of ints")
    try:
        values = tuple(int(v) for v in grid)
    except TypeError as exc:
        raise ValueError(f"{name} grid {grid!r} must be a sequence of ints") from exc
    if len(values) not in (2, 3):
        raise ValueError(
            f"{name} grid {grid!r} must be (nrow, ncol) or (nlay, nrow, ncol)"
        )
    if any(v <= 0 for v in values):
        raise ValueError(f"{name} grid dimensions must be positive, got {values}")
    return values


def _resolve_mode(mode: str, spatial: int) -> str:
    """Map a user-facing mode onto the torch name valid for *spatial* dims."""
    if mode in _ALIAS:
        mode = _ALIAS[mode][spatial]
    if mode not in _TORCH_MODES[spatial]:
        raise ValueError(
            f"mode {mode!r} is not valid for {spatial}-D grids; "
            f"use one of: {_REQUESTABLE_MODES}"
        )
    return mode


def _resample(
    field: object, source: object, target: object, mode: str
) -> torch.Tensor:
    """Interpolate a flat field between grids and return a flat tensor."""
    src = _grid_tuple(source, "source")
    tgt = _grid_tuple(target, "target")
    if len(src) != len(tgt):
        raise ValueError(
            f"source grid {src} and target grid {tgt} must have the same "
            "dimensionality"
        )
    spatial = len(src)
    torch_mode = _resolve_mode(mode, spatial)

    if isinstance(field, np.ndarray):
        tensor = torch.as_tensor(field)
    elif isinstance(field, torch.Tensor):
        tensor = field
    else:
        tensor = torch.as_tensor(np.asarray(field))

    n_src = int(np.prod(src))
    if tensor.ndim != 1 or tensor.shape[0] != n_src:
        raise ValueError(
            f"field has shape {tuple(tensor.shape)} but source grid {src} "
            f"describes a flat vector of length {n_src}"
        )

    tensor = tensor.reshape((1, 1) + src)
    if torch_mode in _ALIGN_CORNER_MODES:
        out = Fn.interpolate(tensor, tgt, mode=torch_mode, align_corners=False)
    else:
        out = Fn.interpolate(tensor, tgt, mode=torch_mode)
    return out.reshape(-1)


def resample_state(
    field: np.ndarray | torch.Tensor,
    source: tuple[int, ...],
    target: tuple[int, ...],
    mode: str = "linear",
) -> np.ndarray | torch.Tensor:
    """Move a flattened state field between grids.

    This is pure geometric resampling; no model is involved.  It is what makes
    cross-grid inference possible, because the spectral models require their
    input to already be expressed on the grid they are asked to evaluate.

    Parameters
    ----------
    field :
        Flattened field of length ``prod(source)``.
    source, target :
        Grid dimensions as ``(nrow, ncol)`` or ``(nlay, nrow, ncol)``, matching
        the ``VariableSpec.grid`` convention.
    mode : str
        ``linear`` (bilinear/trilinear), ``cubic``, ``nearest`` or ``area``.
        ``linear`` and ``cubic`` resolve per dimensionality; interpolating
        modes use ``align_corners=False``.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Same type as *field*, flattened, of length ``prod(target)``.

    Raises
    ------
    ValueError
        If a grid is malformed or mixed-dimensionality, the field length does
        not match *source*, or *mode* is invalid for the dimensionality.

    Examples
    --------
    >>> import numpy as np
    >>> coarse = resample_state(np.arange(16, dtype=np.float32), (4, 4), (2, 2))
    >>> coarse.shape
    (4,)
    >>> fine = resample_state(np.zeros(16, dtype=np.float32), (2, 2, 4), (1, 4, 4))
    >>> fine.shape
    (16,)
    """
    out = _resample(field, source, target, mode)
    if isinstance(field, torch.Tensor):
        return out
    return out.numpy()


def _field_grid(model: object) -> tuple[int, ...] | None:
    """Return the grid *model*'s output is a field on, or ``None``.

    Models declare this through ``BaseSurrogateModel.field_grid``.  The
    declaration is honoured only when its cell count equals ``out_dim``, so a
    model cannot claim a grid it does not actually emit.
    """
    getter = getattr(model, "field_grid", None)
    if not callable(getter):
        return None
    grid = getter()
    if grid is None:
        return None
    values = _grid_tuple(grid, "field")
    out_dim = getattr(model, "out_dim", None)
    if out_dim is not None and int(out_dim) != int(np.prod(values)):
        return None
    return values


def grid_capability(model: object) -> str:
    """Classify how *model* can be queried on a grid other than its own.

    Returns one of :data:`CAPABILITY_EXACT`, :data:`CAPABILITY_RESAMPLE` or
    :data:`CAPABILITY_UNSUPPORTED`.  The decision comes from what the model
    declares about its own output, not from its class name or attributes, so
    a custom architecture is classified by its declaration.

    Examples
    --------
    >>> from flopy_surrogate import CNNHeadPredictor, MLPHeadPredictor
    >>> from flopy_surrogate import FNOHeadPredictor, UNetHeadPredictor
    >>> grid_capability(FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8))
    'exact'
    >>> grid_capability(UNetHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8))
    'resample'
    >>> # The CNN pools spatially, so a field-sized out_dim is still dense.
    >>> grid_capability(CNNHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8))
    'unsupported'
    >>> grid_capability(MLPHeadPredictor(in_dim=64, out_dim=64, hidden_dims=(16,)))
    'unsupported'
    """
    if _field_grid(model) is None:
        return CAPABILITY_UNSUPPORTED
    if hasattr(model, "forward_at_grid"):
        return CAPABILITY_EXACT
    return CAPABILITY_RESAMPLE


@contextmanager
def _inference(model: object) -> Iterator[None]:
    """Evaluate *model* under ``no_grad``, restoring its training mode after.

    Freshly constructed modules default to ``train=True``, and the
    convolutional models contain :class:`torch.nn.BatchNorm2d`, which rejects
    a batch of one in that mode.  Running in ``eval`` matches the convention
    used by ``SurrogateSimulator`` without leaving the caller's model mutated.
    """
    was_training = bool(getattr(model, "training", False))
    setter = getattr(model, "eval", None)
    if callable(setter):
        setter()
    try:
        with torch.no_grad():
            yield
    finally:
        restorer = getattr(model, "train", None)
        if callable(restorer):
            restorer(was_training)


def predict_on_grid(
    model: object,
    field: np.ndarray | torch.Tensor,
    source: tuple[int, ...],
    target: tuple[int, ...],
    mode: str = "linear",
) -> np.ndarray | torch.Tensor:
    """Run *model* on *field* interpreted on the *target* grid.

    Spectral models take the exact path: the field is resampled onto *target*
    and ``forward_at_grid`` evaluates the learned operator there, so the model
    genuinely sees the target discretisation.  Convolutional models take the
    resampled path: the field is moved to their native grid, evaluated there,
    and the output is moved back, which is an approximation.

    Parameters
    ----------
    model :
        A surrogate model whose ``field_grid`` declares a grid.
    field :
        Flattened field of length ``prod(source)``.
    source, target :
        Grid dimensions as ``(nrow, ncol)`` or ``(nlay, nrow, ncol)``.
    mode : str
        Resampling mode, see :func:`resample_state`.

    Returns
    -------
    numpy.ndarray or torch.Tensor
        Same type as *field*, flattened, of length ``prod(target)``.

    Raises
    ------
    ValueError
        If the model declares no field grid, the grids have different
        dimensionality, or the model output is not a field on its native grid.

    Notes
    -----
    The model is evaluated in ``eval`` mode under ``no_grad``, and its
    training mode is restored afterwards.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate import FNOHeadPredictor
    >>> _ = torch.manual_seed(0)
    >>> model = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8,
    ...                          modes=2, layers=1, width=8)
    >>> field = np.sin(np.linspace(0.0, 3.14, 64)).astype(np.float32)
    >>> out = predict_on_grid(model, field, (8, 8), (16, 16))
    >>> out.shape
    (256,)
    """
    tgt = _grid_tuple(target, "target")
    native = _field_grid(model)
    if native is None:
        raise ValueError(
            f"{type(model).__name__} does not emit a spatial field, so it "
            "cannot be resampled onto another discretisation. "
            "FNOHeadPredictor supports exact cross-grid inference; "
            "UNetHeadPredictor supports the resampled path when out_dim "
            "equals nrow * ncol."
        )
    capability = grid_capability(model)
    if len(native) != len(tgt):
        raise ValueError(
            f"{type(model).__name__} operates on a {len(native)}-D grid {native}, "
            f"but the target grid is {len(tgt)}-D {tgt}"
        )

    native_cells = int(np.prod(native))
    on_target = _resample(field, source, tgt, mode)

    with _inference(model):
        if capability == CAPABILITY_EXACT:
            out = model.forward_at_grid(on_target.unsqueeze(0), *tgt)  # type: ignore[attr-defined]
        else:
            on_native = _resample(on_target, tgt, native, mode)
            out = model(on_native.unsqueeze(0))  # type: ignore[operator]
            if out.shape[-1] != native_cells:
                raise ValueError(
                    f"{type(model).__name__} returned {out.shape[-1]} values, "
                    f"which is not a field on its native {native_cells}-cell "
                    f"grid {native}, so the result cannot be resampled back"
                )
            out = _resample(out.reshape(-1), native, tgt, mode)

    out = out.reshape(-1)
    if isinstance(field, torch.Tensor):
        return out
    return out.detach().numpy()
