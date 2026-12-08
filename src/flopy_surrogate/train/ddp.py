"""Distributed Data Parallel (DDP) training scaffolding."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

try:
    import torch.distributed as dist
    _HAS_DIST = True
except ImportError:
    _HAS_DIST = False

logger = logging.getLogger(__name__)


class DDPTrainer:
    """Wrapper around the standard Trainer for multi-GPU / multi-process training.

    Parameters
    ----------
    model : nn.Module
        The model to distribute.
    n_workers : int
        Expected number of processes (world size).

    Notes
    -----
    Call :meth:`setup` before :meth:`fit` and :meth:`cleanup` after.
    On CPU the ``gloo`` backend is used; on GPU ``nccl``.
    """

    def __init__(self, model: nn.Module, n_workers: int = 2) -> None:
        if not _HAS_DIST:
            raise RuntimeError(
                "torch.distributed is not available in this PyTorch build."
            )
        self.model = model
        self.n_workers = n_workers
        self._ddp_model: nn.Module | None = None
        self._rank: int = 0
        self._world_size: int = 1

    def setup(self, rank: int = 0, world_size: int = 1) -> None:
        """Initialise the process group and wrap the model in DDP.

        Parameters
        ----------
        rank : int
            This process rank.
        world_size : int
            Total number of processes.
        """
        self._rank = rank
        self._world_size = world_size

        if not dist.is_initialized():
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(
                backend=backend,
                rank=rank,
                world_size=world_size,
                init_method="file:///tmp/ddp_init",
            )

        if world_size > 1:
            self._ddp_model = nn.parallel.DistributedDataParallel(self.model)
            logger.info(
                "DDP initialised: rank=%d world_size=%d", rank, world_size
            )
        else:
            self._ddp_model = self.model
            logger.info("DDP setup with world_size=1 (no actual distribution)")

    def fit(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        epochs: int = 100,
        batch_size: int = 128,
        lr: float = 3e-4,
    ) -> dict[str, list[float]]:
        """Standard DDP training loop.

        Parameters
        ----------
        X : torch.Tensor
            Training inputs, shape ``(N, in_dim)``.
        Y : torch.Tensor
            Training targets, shape ``(N, out_dim)``.
        epochs : int
        batch_size : int
        lr : float

        Returns
        -------
        dict with ``"train_loss"`` list.
        """
        model = self._ddp_model or self.model
        if model is None:
            raise RuntimeError("Call setup() before fit().")

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        history: dict[str, list[float]] = {"train_loss": []}

        n = X.shape[0]
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(n)
            total_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                xb, yb = X[idx], Y[idx]
                opt.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                opt.step()
                total_loss += loss.item()
                n_batches += 1
            train_loss = total_loss / max(n_batches, 1)
            history["train_loss"].append(train_loss)
            logger.info("epoch %3d  train %.6f", epoch + 1, train_loss)

        return history

    def cleanup(self) -> None:
        """Destroy the process group and release resources."""
        if dist.is_initialized():
            dist.destroy_process_group()
            logger.info("DDP process group destroyed")
        self._ddp_model = None
