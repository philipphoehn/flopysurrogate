"""Time-series dataset and simulator for LSTM surrogate."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from flopy_surrogate.models.lstm import LSTMSurrogate

logger = logging.getLogger(__name__)


class TimeSeriesDataset(Dataset):
    """Creates (input_sequence, target_sequence) pairs from trajectories.

    Parameters
    ----------
    trajectories : list of np.ndarray
        Each trajectory has shape ``(T, state_dim)``.
    seq_len : int
        Window length for the input sequence. Default 10.
    horizon : int
        Number of future steps to predict. Default 5.
    """

    def __init__(
        self,
        trajectories: list[np.ndarray],
        seq_len: int = 10,
        horizon: int = 5,
    ) -> None:
        self.samples_x: list[np.ndarray] = []
        self.samples_y: list[np.ndarray] = []
        for traj in trajectories:
            T = len(traj)
            for i in range(0, T - seq_len - horizon + 1):
                x = traj[i : i + seq_len]
                y = traj[i + seq_len : i + seq_len + horizon]
                self.samples_x.append(x)
                self.samples_y.append(y)

    def __len__(self) -> int:
        return len(self.samples_x)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.samples_x[idx], dtype=torch.float32)
        y = torch.tensor(self.samples_y[idx], dtype=torch.float32)
        return x, y


class TimeSeriesSimulator:
    """Run LSTM surrogate with optional rebase after each prediction horizon.

    Parameters
    ----------
    model : LSTMSurrogate
        The trained (or untrained) LSTM model.
    env : Any, optional
        MODFLOW environment for rebasing.  Must expose a ``step(n)`` method
        that advances *n* timesteps and returns the true state.
    seq_len : int
        How many past states to feed as context. Default 10.
    device : str, optional
        Torch device.  Auto-selects CUDA when available.
    """

    def __init__(
        self,
        model: LSTMSurrogate,
        env: Any | None = None,
        seq_len: int = 10,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.env = env
        self.seq_len = seq_len
        self.horizon = model.horizon
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.rebase_log: list[dict[str, Any]] = []
        self.total_rebases: int = 0

    def run(
        self,
        initial_trajectory: np.ndarray,
        total_steps: int,
    ) -> list[np.ndarray]:
        """Run the simulation.

        Parameters
        ----------
        initial_trajectory : np.ndarray
            Shape ``(seq_len, state_dim)`` – the initial context window.
        total_steps : int
            Total number of future steps to predict.

        Returns
        -------
        list[np.ndarray]
            Full trajectory including the initial states.
        """
        self.model.eval()
        trajectory: list[np.ndarray] = list(initial_trajectory)
        steps_done = 0

        with torch.no_grad():
            while steps_done < total_steps:
                context = np.stack(trajectory[-self.seq_len :])
                t = (
                    torch.from_numpy(context.astype(np.float32))
                    .unsqueeze(0)
                    .to(self.device)
                )

                pred = self.model(t)
                pred_np = pred.squeeze(0).cpu().numpy()

                n_take = min(self.horizon, total_steps - steps_done)
                for i in range(n_take):
                    trajectory.append(pred_np[i])
                steps_done += n_take

                if self.env is not None:
                    gt = self.env.step(n=n_take)
                    if isinstance(gt, tuple):
                        gt = gt[0]
                    gt_arr = np.asarray(gt, dtype=np.float64).ravel()
                    trajectory[-1] = gt_arr
                    self.total_rebases += 1
                    self.rebase_log.append({"step": steps_done, "rebased": True})

        return trajectory

    def train(
        self,
        trajectories: list[np.ndarray],
        epochs: int = 100,
        batch_size: int = 8,
        lr: float = 1e-3,
        patience: int = 10,
        save_path: str | None = None,
    ) -> dict[str, list[float]]:
        """Train the LSTM on trajectory data.

        Parameters
        ----------
        trajectories : list of np.ndarray
            Each of shape ``(T, state_dim)``.
        epochs : int
            Maximum number of training epochs. Default 100.
        batch_size : int
            Mini-batch size. Default 8.
        lr : float
            Adam learning rate. Default 1e-3.
        patience : int
            Early-stopping patience (epochs without validation loss
            improvement).  Set to a large value to disable. Default 10.
        save_path : str, optional
            If given, the best model state-dict is saved here.

        Returns
        -------
        dict with ``train_loss`` and ``val_loss`` lists.
        """
        ds = TimeSeriesDataset(trajectories, seq_len=self.seq_len, horizon=self.horizon)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        train_losses: list[float] = []
        best_loss = float("inf")
        epochs_no_improve = 0

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            n_batches = 0
            for xb, yb in dl:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                opt.zero_grad()
                pred = self.model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                opt.step()
                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            train_losses.append(avg_loss)
            logger.info("epoch %3d  loss=%.6f", epoch + 1, avg_loss)

            if avg_loss < best_loss:
                best_loss = avg_loss
                epochs_no_improve = 0
                if save_path:
                    torch.save(self.model.state_dict(), save_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    logger.info("early stopping at epoch %d", epoch + 1)
                    break

        return {"train_loss": train_losses}
