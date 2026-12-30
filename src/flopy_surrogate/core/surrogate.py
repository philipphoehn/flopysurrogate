"""SurrogateSimulator – the main user-facing class."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flopy_surrogate.core.checkpoint import load_checkpoint, save_checkpoint
from flopy_surrogate.core.dataset import SurrogateDataset
from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.train.trainer import Trainer

logger = logging.getLogger(__name__)


class SurrogateSimulator:
    """Train and run a surrogate for a MODFLOW-based groundwater model.

    Parameters
    ----------
    model : BaseSurrogateModel
        A user-defined (or built-in) PyTorch surrogate model.
    env : FloPyGroundwaterEnv, optional
        The real MODFLOW environment used for **rebase** during inference.
        If ``None``, the surrogate runs without rebasing (pure prediction).
    rebase_every : int
        Number of surrogate steps between rebases.  Default ``10``.
    device : str
        ``"cpu"``, ``"cuda"``, or let PyTorch decide (``None``).

    Examples
    --------
    >>> from flopy_surrogate.models.mlp import MLPHeadPredictor
    >>> model = MLPHeadPredictor(in_dim=10, out_dim=10, hidden_dims=(16,))
    >>> sim = SurrogateSimulator(model)
    """

    def __init__(
        self,
        model: BaseSurrogateModel,
        env: Any | None = None,
        rebase_every: int = 10,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.env = env
        self.rebase_every = rebase_every
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        self._trained = False

    # ------------------------------------------------------------------ #
    # training
    # ------------------------------------------------------------------ #
    def train(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        Y_val: np.ndarray | None = None,
        epochs: int = 100,
        batch_size: int = 128,
        lr: float = 3e-4,
        patience: int = 15,
        save_path: str | Path | None = None,
        seed: int | None = None,
    ) -> dict[str, list[float]]:
        """Train the surrogate model.

        Parameters
        ----------
        X_train, Y_train : np.ndarray
            Training arrays.
        X_val, Y_val : np.ndarray, optional
            Validation arrays (for early stopping).
        epochs : int
            Maximum training epochs.
        batch_size : int
        lr : float
            Learning rate for Adam.
        patience : int
            Early-stopping patience (epochs without val improvement).
        save_path : str or Path, optional
            If given, the best model is saved here (``.pt``).
        seed : int, optional
            Seed for every RNG stream, so a run can be repeated exactly.

        Returns
        -------
        dict
            History with ``"train_loss"`` and (if valid) ``"val_loss"`` lists.
        """
        ds_train = SurrogateDataset(X_train, Y_train)
        ds_val: SurrogateDataset | None = None
        if X_val is not None and Y_val is not None:
            ds_val = SurrogateDataset(X_val, Y_val)

        trainer = Trainer(
            model=self.model,
            train_ds=ds_train,
            val_ds=ds_val,
            device=self.device,
            lr=lr,
            patience=patience,
            seed=seed,
        )
        history = trainer.fit(epochs=epochs, batch_size=batch_size, save_path=save_path)
        self._trained = True
        return history

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Single forward pass (no rebasing).

        Parameters
        ----------
        x : np.ndarray
            Input state, shape ``(in_dim,)`` or ``(1, in_dim)``.

        Returns
        -------
        np.ndarray
            Predicted state, shape ``(out_dim,)``.
        """
        self.model.eval()
        with torch.no_grad():
            t = torch.from_numpy(
                np.ascontiguousarray(x, dtype=np.float32).flatten()
            ).float().unsqueeze(0).to(self.device)
            out = self.model(t)
        return out.squeeze(0).cpu().numpy()

    def run(
        self,
        x_init: np.ndarray,
        total_steps: int,
        param_schedule: list[np.ndarray] | None = None,
        periods: list[int] | None = None,
    ) -> list[np.ndarray]:
        """Run the surrogate for *total_steps* time steps with periodic rebasing.

        At every :attr:`rebase_every`-th step the simulator calls the real
        MODFLOW model (via :attr:`env`) to obtain ground-truth heads and
        resets the internal state, limiting error drift.

        Parameters
        ----------
        x_init : np.ndarray
            Initial state vector.
        total_steps : int
            Total number of time steps to simulate.
        param_schedule : list[np.ndarray], optional
            Per-step parameter vectors (e.g. time-varying pumping rates).
            If ``None``, the surrogate is applied to the current state only.
        periods : list[int], optional
            Stress-period indices to cycle through (for multi-period
            transient simulation).  When provided, each step calls
            ``env.step(n=period_idx)`` instead of the default single-step
            rebase.  If the environment does not support period-aware
            stepping, a warning is logged and standard behaviour is used.

        Returns
        -------
        list[np.ndarray]
            State at every step (length ``total_steps + 1`` including initial).
        """
        # When param_schedule is provided, the state is only the non-param portion
        if param_schedule is not None and len(param_schedule) > 0:
            expected_state_dim = self.model.in_dim - len(param_schedule[0])
        else:
            expected_state_dim = self.model.in_dim
        if x_init.ndim != 1 or len(x_init) != expected_state_dim:
            raise ValueError(
                f"x_init must be 1D with length {expected_state_dim} "
                f"(state dim; model in_dim={self.model.in_dim}), got shape {x_init.shape}"
            )
        self.model.eval()
        state = np.asarray(x_init, dtype=np.float32).flatten()
        trajectory = [state.copy()]

        with torch.no_grad():
            for step in range(total_steps):
                if param_schedule is not None:
                    x_input = np.concatenate([state, param_schedule[step]])
                else:
                    x_input = state

                t = torch.from_numpy(
                    np.ascontiguousarray(x_input, dtype=np.float32)
                ).float().unsqueeze(0).to(self.device)
                state = self.model(t).squeeze(0).cpu().numpy()
                trajectory.append(state.copy())

                # ---- rebase: 1 MODFLOW step to reground ----
                if self.env is not None and (step + 1) % self.rebase_every == 0:
                    if periods is not None:
                        period_idx = periods[step % len(periods)]
                        try:
                            gt_state = self.env.step(n=period_idx)
                            # envs may return numpy or torch state; normalise to the
                            # documented np.ndarray contract before storing it
                            state = np.asarray(gt_state, dtype=np.float32).flatten()
                            trajectory[-1] = state.copy()
                            logger.debug(
                                "rebase at step %d (period %d)", step + 1, period_idx
                            )
                        except (TypeError, AttributeError):
                            logger.warning(
                                "env does not support period-aware step; "
                                "falling back to single-step rebase"
                            )
                            gt_state = self.env.step(n=1)
                            state = np.asarray(gt_state, dtype=np.float32).flatten()
                            trajectory[-1] = state.copy()
                    else:
                        gt_state = self.env.step(n=1)
                        state = np.asarray(gt_state, dtype=np.float32).flatten()
                        trajectory[-1] = state.copy()
                        logger.debug("rebase at step %d (1 MODFLOW step)", step + 1)

        return trajectory

    # ------------------------------------------------------------------ #
    # persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        """Save model weights and metadata to *path* (``.pt``).

        The payload uses the single documented layout from
        :mod:`flopy_surrogate.core.checkpoint`, so files written here and files
        written by :meth:`~flopy_surrogate.train.trainer.Trainer.fit` are
        interchangeable.
        """
        save_checkpoint(path, self.model, extra={"rebase_every": self.rebase_every})

    def load(self, path: str | Path) -> None:
        """Load weights from *path* (current or legacy layout).

        Raises
        ------
        ValueError
            If the checkpoint declares a different ``in_dim`` than the model,
            instead of letting PyTorch silently broadcast a wrong-shaped weight.
        """
        ckpt = load_checkpoint(path, self.model, device=self.device)
        if "rebase_every" in ckpt:
            self.rebase_every = ckpt["rebase_every"]
        self._trained = True
        logger.info("model loaded from %s", path)
