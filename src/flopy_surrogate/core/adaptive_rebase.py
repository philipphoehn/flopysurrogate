"""Uncertainty-aware adaptive rebase simulator.

Provides :class:`AdaptiveRebaseSimulator`, a drop-in alternative to
:class:`~flopy_surrogate.core.surrogate.SurrogateSimulator` that decides
*when* to rebase against the real MODFLOW environment based on predicted
output variance instead of a fixed interval.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch

from flopy_surrogate.models.base import BaseSurrogateModel

try:
    from flopy_surrogate.core.ensemble import EnsembleSurrogate
except ImportError:
    EnsembleSurrogate = None  # type: ignore[assignment, misc]

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# helper
# ------------------------------------------------------------------ #

def _to_tensor(result: Any) -> torch.Tensor:
    """Convert an environment result to a 1-D ``torch.Tensor``."""
    if isinstance(result, (list, tuple)):
        result = result[0]
    if isinstance(result, np.ndarray):
        result = torch.from_numpy(result.astype(np.float32))
    elif not isinstance(result, torch.Tensor):
        result = torch.as_tensor(result, dtype=torch.float32)
    return result.reshape(-1)


# ------------------------------------------------------------------ #
# main class
# ------------------------------------------------------------------ #

class AdaptiveRebaseSimulator:
    """Simulator that adaptively rebases based on predicted uncertainty.

    At every step the surrogate model predicts the next head field.  The
    simulator then estimates the prediction's variance by running the model
    several times with slightly perturbed inputs.  When the variance exceeds
    a threshold **or** a maximum interval has elapsed since the last rebase,
    the real MODFLOW environment is stepped to obtain ground-truth heads and
    the internal state is reset.

    Parameters
    ----------
    model : BaseSurrogateModel
        A trained (or untrained) surrogate with ``forward()`` accepting
        ``(B, in_dim)`` tensors.
    env : Any
        MODFLOW environment object.  Must expose one of
        ``.step(params)`` / ``.step(n=1)`` / ``.run()`` / ``.predict()``
        that returns the true head field.
    threshold : float
        Variance threshold (std of model outputs across perturbed runs).
        When ``std.mean() > threshold`` a rebase is triggered.
    max_rebase_interval : int
        Hard upper bound on steps between consecutive rebases.
    n_samples_for_uncertainty : int
        Number of perturbed forward passes used to estimate variance.

    Examples
    --------
    >>> from flopy_surrogate.models.mlp import MLPHeadPredictor
    >>> model = MLPHeadPredictor(in_dim=10, out_dim=10, hidden_dims=(16,))
    """

    def __init__(
        self,
        model: BaseSurrogateModel,
        env: Any,
        threshold: float = 0.5,
        max_rebase_interval: int = 50,
        n_samples_for_uncertainty: int = 3,
    ) -> None:
        self.model = model
        self.env = env
        self.threshold = threshold
        self.max_rebase_interval = max_rebase_interval
        self.n_samples_for_uncertainty = n_samples_for_uncertainty
        self.rebase_log: list[tuple[int, float, bool]] = []
        self._last_rebase_step: int = -1

    # ------------------------------------------------------------------ #
    # public properties
    # ------------------------------------------------------------------ #

    @property
    def total_rebases(self) -> int:
        """Number of steps where a rebase was actually triggered."""
        return sum(1 for entry in self.rebase_log if entry[2])

    # ------------------------------------------------------------------ #
    # internal helpers
    # ------------------------------------------------------------------ #

    def _estimate_uncertainty(self, x: torch.Tensor) -> float:
        """Estimate prediction uncertainty.

        If the model exposes ``predict_with_uncertainty`` (e.g.
        :class:`EnsembleSurrogate`), the ensemble variance is used directly.
        Otherwise, perturbed-input sampling (MC-noise) is applied.
        """
        # Fast path: ensemble model with native uncertainty
        if hasattr(self.model, "predict_with_uncertainty"):
            self.model.eval()
            with torch.no_grad():
                _, std = self.model.predict_with_uncertainty(x)  # type: ignore[operator]
            return float(std.mean().item())

        # Fallback: perturbed-input sampling
        self.model.eval()
        sigma = 0.01
        outputs: list[torch.Tensor] = []
        for _ in range(self.n_samples_for_uncertainty):
            noise = torch.randn_like(x) * sigma
            with torch.no_grad():
                out = self.model(x + noise)
            outputs.append(out)
        stacked = torch.stack(outputs, dim=0)  # (n_samples, B, out_dim)
        std = stacked.std(dim=0)  # (B, out_dim)
        return float(std.mean().item())

    def _call_env_step(self, params: dict | None) -> torch.Tensor:
        """Call the environment step, supporting multiple interface styles.

        Tries, in order:
        1. ``env.step(params)`` / ``env.step()``  (new interface)
        2. ``env.step(n=1)``  (legacy interface used by SurrogateSimulator)
        3. ``env.run()`` / ``env.predict()``  (alternative interfaces)
        """
        result: Any = None

        # Strategy 1: new interface – step(params) or step()
        try:
            if params is not None:
                result = self.env.step(params)
            else:
                result = self.env.step()
        except TypeError:
            result = None

        # Strategy 2: legacy interface – step(n=1)
        if result is None:
            try:
                result = self.env.step(n=1)
            except (TypeError, AttributeError):
                result = None

        # Strategy 3: alternative methods
        if result is None:
            if hasattr(self.env, "run"):
                result = self.env.run(params) if params is not None else self.env.run()
            elif hasattr(self.env, "predict"):
                result = self.env.predict(params) if params is not None else self.env.predict()
            else:
                raise RuntimeError(
                    "env must expose one of: .step(), .step(n=1), .run(), or .predict()"
                )

        return _to_tensor(result)

    # ------------------------------------------------------------------ #
    # main entry point
    # ------------------------------------------------------------------ #

    def run(
        self,
        x_init: torch.Tensor,
        total_steps: int,
        param_schedule: dict | None = None,
    ) -> list[torch.Tensor]:
        """Run the adaptive-rebase simulation for *total_steps* time steps.

        Parameters
        ----------
        x_init : torch.Tensor
            Initial state vector, shape ``(in_dim,)`` or ``(1, in_dim)``.
        total_steps : int
            Number of time steps to simulate.
        param_schedule : dict | None
            Optional parameter dict passed to ``env.step()`` on rebase.

        Returns
        -------
        list[torch.Tensor]
            State after each step (length ``total_steps``), each element
            shape ``(out_dim,)``.
        """
        # Normalise input to 1-D
        x = x_init.reshape(-1).float()

        # Reset per-run state
        self.rebase_log = []
        self._last_rebase_step = -1

        trajectory: list[torch.Tensor] = []

        for t in range(total_steps):
            # 1. Prepare model input (unsqueeze batch dim)
            x_batch = x.unsqueeze(0)  # (1, in_dim)

            # 2. Estimate uncertainty
            uncertainty = self._estimate_uncertainty(x_batch)

            # 3. Decide whether to rebase
            interval_elapsed = (t - self._last_rebase_step) >= self.max_rebase_interval
            should_rebase = (uncertainty > self.threshold) or interval_elapsed

            if should_rebase:
                # Call the real environment to get ground truth
                true_head = self._call_env_step(param_schedule)
                x = true_head
                was_rebased = True
                logger.debug(
                    "rebase at step %d (uncertainty=%.4f, interval=%d)",
                    t, uncertainty, t - self._last_rebase_step,
                )
            else:
                # Use surrogate prediction
                self.model.eval()
                with torch.no_grad():
                    x = self.model(x_batch).squeeze(0)
                was_rebased = False

            # 4. Update bookkeeping
            if was_rebased:
                self._last_rebase_step = t
            self.rebase_log.append((t, uncertainty, was_rebased))

            # 5. Append to trajectory
            trajectory.append(x.detach().clone())

        return trajectory
