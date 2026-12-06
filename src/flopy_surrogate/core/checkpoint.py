"""Canonical checkpoint format.

``Trainer.fit`` and ``SurrogateSimulator`` used to write two incompatible
files: the trainer saved a bare ``state_dict`` while
:meth:`SurrogateSimulator.load` expected a wrapped ``{"model_state_dict": ...}``
dict.  Both now go through the helpers below so that every ``.pt`` file has
one documented layout, one version marker and one reader.

Layout (``torch.save`` payload)
--------------------------------
- ``format_version`` : int – layout version, see
  :data:`CHECKPOINT_FORMAT_VERSION`.
- ``model_state_dict`` : dict – weights of the surrogate network.
- ``in_dim`` / ``out_dim`` : int | None – dimensions recorded at save time
  so a mismatch can be reported instead of silently broadcasting.
- ``epoch`` : int | None – epoch the weights came from.
- ``metric`` : float | None – validation loss (``None`` when there was no
  validation split).
- arbitrary user keys may be added through *extra*.

Legacy files written before 0.2.0 (a bare ``state_dict``) are still readable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

#: Layout version of the payload written by :func:`save_checkpoint`.
CHECKPOINT_FORMAT_VERSION = 1

#: Key holding the network weights.
STATE_DICT_KEY = "model_state_dict"


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    extra: dict[str, Any] | None = None,
    epoch: int | None = None,
    metric: float | None = None,
) -> Path:
    """Write *model* weights plus metadata to *path*.

    Parameters
    ----------
    path : str or Path
        Destination file; parent directories are created as needed.
    model : torch.nn.Module
        The network to persist.
    extra : dict, optional
        Additional payload entries (e.g. ``rebase_every``, normaliser stats).
    epoch : int, optional
        Epoch index the weights come from.
    metric : float, optional
        Validation metric recorded alongside the weights.

    Returns
    -------
    Path
        The written file.
    """
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        STATE_DICT_KEY: model.state_dict(),
        "in_dim": getattr(model, "in_dim", None),
        "out_dim": getattr(model, "out_dim", None),
        "epoch": epoch,
        "metric": metric,
    }
    if extra:
        payload.update(extra)

    dest = Path(path)
    if dest.parent != Path("."):
        dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dest)
    logger.info("checkpoint written to %s", dest)
    return dest


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    device: torch.device | str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load weights from *path* into *model* and return the full payload.

    Parameters
    ----------
    path : str or Path
        Checkpoint file, either in the current layout or a legacy bare
        ``state_dict``.
    model : torch.nn.Module
        Network receiving the weights.
    device : torch.device or str, optional
        Where the tensors are mapped.
    strict : bool
        Passed to :meth:`torch.nn.Module.load_state_dict`.

    Returns
    -------
    dict
        The checkpoint payload, so callers can inspect metadata.

    Raises
    ------
    ValueError
        If the file holds something other than a checkpoint mapping, or was
        written by a newer, unreadable layout version.
    """
    ckpt = torch.load(path, map_location=device or "cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(
            f"{path} does not contain a checkpoint mapping (got {type(ckpt).__name__})"
        )

    if STATE_DICT_KEY not in ckpt:
        # Legacy layout: a bare state_dict saved straight by Trainer.fit.
        logger.warning(
            "%s uses the legacy bare state_dict layout; loading it anyway",
            path,
        )
        ckpt = {"format_version": 0, STATE_DICT_KEY: ckpt}

    version = int(ckpt.get("format_version", 0))
    if version > CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"{path} was written with checkpoint format {version}, but this "
            f"version of flopy-surrogate reads up to {CHECKPOINT_FORMAT_VERSION}. "
            "Upgrade flopy-surrogate."
        )

    state = ckpt[STATE_DICT_KEY]
    if not isinstance(state, dict):
        raise ValueError(f"{path}: '{STATE_DICT_KEY}' is not a state dict")

    saved_in = ckpt.get("in_dim")
    model_in = getattr(model, "in_dim", None)
    if saved_in is not None and model_in is not None and saved_in != model_in:
        raise ValueError(
            f"checkpoint declares in_dim={saved_in} but the model expects "
            f"in_dim={model_in}"
        )

    model.load_state_dict(state, strict=strict)
    logger.info(
        "checkpoint loaded from %s (format %s, epoch %s)",
        path, version, ckpt.get("epoch"),
    )
    return ckpt


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "STATE_DICT_KEY",
    "load_checkpoint",
    "save_checkpoint",
]
