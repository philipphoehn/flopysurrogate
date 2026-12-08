"""Tests for mixed-precision (AMP) training."""

from __future__ import annotations

import numpy as np
import torch

from flopy_surrogate.core.dataset import SurrogateDataset
from flopy_surrogate.models import MLPHeadPredictor
from flopy_surrogate.train.trainer import Trainer


def test_amp_cpu_training_runs_and_loss_decreases() -> None:
    """Train a tiny MLP with AMP on CPU; assert it runs and loss decreases."""
    torch.manual_seed(0)
    n, dim = 64, 10
    X = np.random.randn(n, dim).astype(np.float32)
    Y = (X * 2.0 + 1.0).astype(np.float32)

    model = MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=[32])
    ds = SurrogateDataset(X, Y)

    trainer = Trainer(model=model, train_ds=ds, lr=1e-3, seed=42)
    history = trainer.fit(epochs=5, batch_size=16, use_amp=True)

    assert len(history["train_loss"]) == 5
    tl = history["train_loss"]
    assert tl[-1] < tl[0], "loss did not decrease: " + str(tl)


def test_non_amp_path_still_works() -> None:
    """Verify the default (non-AMP) path is unaffected."""
    torch.manual_seed(0)
    n, dim = 32, 8
    X = np.random.randn(n, dim).astype(np.float32)
    Y = (X * 1.5).astype(np.float32)

    model = MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=[16])
    ds = SurrogateDataset(X, Y)

    trainer = Trainer(model=model, train_ds=ds, lr=1e-3, seed=42)
    history = trainer.fit(epochs=3, batch_size=8, use_amp=False)

    assert len(history["train_loss"]) == 3
