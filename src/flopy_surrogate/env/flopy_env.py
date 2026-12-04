"""Wrapper around a flopy MODFLOW model for data generation and rebase."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class FloPyGroundwaterEnv:
    """Thin wrapper that exposes a flopy model's state as a flat numpy vector.

    Parameters
    ----------
    model : flopy.modflow.Modflow
        A configured and (optionally) solved flopy model.
    nsteps_per_rebase : int
        Number of MODFLOW time steps to advance on each rebase call.
    """

    def __init__(self, model: Any, nsteps_per_rebase: int = 1) -> None:
        self.model = model
        self.nsteps_per_rebase = nsteps_per_rebase

    # ------------------------------------------------------------------ #
    # state extraction
    # ------------------------------------------------------------------ #
    def get_state(self) -> np.ndarray:
        """Return the current head field as a flat float32 vector."""
        heads = self.model.head.copy()
        return np.asarray(heads, dtype=np.float32).flatten()

    def set_state(self, state: np.ndarray) -> None:
        """Overwrite the model's head array with *state*."""
        arr = np.asarray(state, dtype=np.float32).reshape(self.model.head.shape)
        self.model.head.array = arr

    # ------------------------------------------------------------------ #
    # stepping
    # ------------------------------------------------------------------ #
    def step(self, n: int | None = None) -> np.ndarray:
        """Advance the MODFLOW model by *n* time steps and return the new state.

        Parameters
        ----------
        n : int, optional
            Number of steps.  Defaults to :attr:`nsteps_per_rebase`.
        """
        n = n or self.nsteps_per_rebase
        for _ in range(n):
            self.model.solve(silent=True)
        return self.get_state()

    def reset(self) -> np.ndarray:
        """Reset the model to its initial condition and return the state."""
        self.model.reset()
        self.model.solve(silent=True)
        return self.get_state()

    # ------------------------------------------------------------------ #
    # data generation
    # ------------------------------------------------------------------ #
    def generate_dataset(
        self,
        param_ranges: dict[str, tuple[float, float]],
        n_samples: int = 1000,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sweep parameter ranges and collect (input, head) pairs.

        Parameters
        ----------
        param_ranges : dict
            Mapping of model-parameter names to ``(min, max)`` ranges.
            Example: ``{"Q_well": (-50, -5), "K": (1e-4, 1e-2)}``.
        n_samples : int
            Number of random draws.
        seed : int, optional
            RNG seed for reproducibility.

        Returns
        -------
        X, Y : np.ndarray
            Shape ``(n_samples, n_params)`` and ``(n_samples, n_cells)``.
        """
        rng = np.random.default_rng(seed)
        keys = list(param_ranges.keys())
        n_cells = self.model.nlay * self.model.nrow * self.model.ncol
        X = np.empty((n_samples, len(keys)), dtype=np.float32)
        Y = np.empty((n_samples, n_cells), dtype=np.float32)

        for i in range(n_samples):
            params = {}
            for j, key in enumerate(keys):
                lo, hi = param_ranges[key]
                val = rng.uniform(lo, hi)
                params[key] = val
                X[i, j] = val
            self._apply_params(params)
            self.model.reset()
            self.model.solve(silent=True)
            Y[i] = self.get_state()
            logger.debug("sample %d/%d done", i + 1, n_samples)

        return X, Y

    def _apply_params(self, params: dict[str, float]) -> None:
        """Apply parameter values to the flopy model.

        Override or extend for model-specific logic.
        By default, tries to set ``model.wel[0].q`` for keys containing 'q'
        and ``model.dis.horizontalhydraulicconductivity`` for keys containing 'k'.
        """
        for key, val in params.items():
            kl = key.lower()
            if "q" in kl:
                try:
                    self.model.wel[0].q.array[0, 0, 0] = val
                except (AttributeError, IndexError):
                    logger.warning("Could not set pumping rate for key '%s'", key)
            elif "k" in kl:
                try:
                    self.model.dis.horizontalhydraulicconductivity[0] = val
                except (AttributeError, IndexError, TypeError):
                    logger.warning("Could not set K for key '%s'", key)
