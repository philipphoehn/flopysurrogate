"""PyTorch training loop with early stopping and checkpointing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from flopy_surrogate.core.checkpoint import save_checkpoint
from flopy_surrogate.utils.seeding import set_global_seed

logger = logging.getLogger(__name__)


class Trainer:
    """Standard training loop.

    Parameters
    ----------
    model : nn.Module
        The model to train.
    train_ds : torch.utils.data.Dataset
        Training dataset.
    val_ds : torch.utils.data.Dataset, optional
        Validation dataset.
    device : torch.device
    lr : float
        Adam learning rate.
    patience : int
        Early-stopping patience.
    loss_fn : nn.Module, optional
        Loss function.  Default ``MSELoss``.
    """

    def __init__(
        self,
        model: nn.Module,
        train_ds: torch.utils.data.Dataset,
        val_ds: torch.utils.data.Dataset | None = None,
        device: torch.device | None = None,
        lr: float = 3e-4,
        patience: int = 15,
        loss_fn: nn.Module | None = None,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.device = device or torch.device("cpu")
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.patience = patience
        self.loss_fn = loss_fn or nn.MSELoss()
        self.seed = seed
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5
        )

    def fit(
        self,
        epochs: int = 100,
        batch_size: int = 128,
        save_path: str | Path | None = None,
        seed: int | None = None,
        use_amp: bool = False,
    ) -> dict[str, list[float]]:
        """Run the training loop.

        ``seed`` (default: the value given to :meth:`__init__`) seeds every RNG
        stream at the start of the run, making batch order and any NumPy
        sampling reproducible.  Weight initialisation happens when the model is
        constructed, so seed the global RNGs before building the model to fix
        the weights as well.

        Returns
        -------
        dict with ``"train_loss"`` and ``"val_loss"`` lists.
        """
        set_global_seed(self.seed if seed is None else seed)
        dl_train = DataLoader(self.train_ds, batch_size=batch_size, shuffle=True)
        dl_val = DataLoader(self.val_ds, batch_size=batch_size * 2) if self.val_ds else None

        history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        epochs_no_improve = 0
        wrote_checkpoint = False

        # --- AMP setup ---
        if use_amp:
            if torch.cuda.is_available():
                scaler = torch.cuda.amp.GradScaler()
                autocast_ctx: Any = lambda: torch.cuda.amp.autocast()  # noqa: E731
            else:
                scaler = None
                autocast_ctx = lambda: torch.amp.autocast("cpu", dtype=torch.bfloat16)  # noqa: E731
            logger.info("AMP enabled (device=%s)", self.device.type)
        else:
            scaler = None
            autocast_ctx = None  # type: ignore[assignment]


        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            n_batches = 0
            for xb, yb in dl_train:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                self.optimizer.zero_grad()
                if use_amp:
                    with autocast_ctx():
                        pred = self.model(xb)
                        loss = self.loss_fn(pred, yb)
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.step(self.optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        self.optimizer.step()
                else:
                    pred = self.model(xb)
                    loss = self.loss_fn(pred, yb)
                    loss.backward()
                    self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            train_loss = total_loss / max(n_batches, 1)
            history["train_loss"].append(train_loss)

            val_loss = float("nan")
            if dl_val is not None:
                self.model.eval()
                v_total = 0.0
                v_n = 0
                with torch.no_grad():
                    for xb, yb in dl_val:
                        xb = xb.to(self.device)
                        yb = yb.to(self.device)
                        pred = self.model(xb)
                        v_total += self.loss_fn(pred, yb).item()
                        v_n += 1
                val_loss = v_total / max(v_n, 1)
                history["val_loss"].append(val_loss)
                self.scheduler.step(val_loss)

            logger.info(
                "epoch %3d  train %.6f  val %s",
                epoch + 1, train_loss,
                f"{val_loss:.6f}" if val_loss == val_loss else "n/a",
            )

            if val_loss == val_loss:
                if val_loss < best_val - 1e-8:
                    best_val = val_loss
                    epochs_no_improve = 0
                    if save_path is not None:
                        save_checkpoint(save_path, self.model, epoch=epoch, metric=val_loss)
                        wrote_checkpoint = True
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.patience:
                        logger.info("early stopping at epoch %d", epoch + 1)
                        break

        if save_path is not None and not wrote_checkpoint:
            # save_path must never be a silent no-op: without a validation split
            # there is no early-stopping signal, so the final weights are written
            # instead of nothing at all.
            save_checkpoint(save_path, self.model, epoch=epochs - 1)

        return history
