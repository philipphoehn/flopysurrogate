"""Deterministic seeding for reproducible training and data generation.

PyTorch, NumPy and Python's ``random`` module keep independent RNG streams, and
the ``DataLoader`` shuffler has its own generator, so a surrogate's result is
only reproducible when every one of them is seeded.  This module owns that
bookkeeping in one place instead of scattering ``manual_seed`` calls.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)

__all__ = ["set_global_seed"]


def set_global_seed(seed: int | None) -> None:
    """Seed every RNG stream the library uses.

    Parameters
    ----------
    seed : int or None
        Seed for ``random``, NumPy and PyTorch.  ``None`` (the default) leaves
        the current, unseeded state untouched so callers that want stochastic
        behaviour keep it.

    Notes
    -----
    Seeding makes weight initialisation, batch order and any :mod:`numpy.random`
    sampling inside the data pipeline reproducible on a single device and torch
    build.  Exact bit-for-bit reproducibility across GPU models additionally
    requires ``torch.backends.cudnn.deterministic``, which is deliberately not
    forced here because it would slow down every user.
    """
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.debug("seeded global RNGs with %d", seed)
    if os.environ.get("FLOPY_SURROGATE_CUDA_DETERMINISTIC"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
