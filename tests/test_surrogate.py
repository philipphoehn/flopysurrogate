"""Smoke tests for the flopy_surrogate package."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flopy_surrogate import (
    BaseSurrogateModel,
    MLPHeadPredictor,
    SurrogateDataset,
    SurrogateSimulator,
)
from flopy_surrogate.train.trainer import Trainer


# ------------------------------------------------------------------ #
# model
# ------------------------------------------------------------------ #
class TestMLPHeadPredictor:
    def test_forward_shape(self):
        m = MLPHeadPredictor(in_dim=4, out_dim=100, hidden_dims=(32, 64))
        x = torch.randn(8, 4)
        y = m(x)
        assert y.shape == (8, 100)

    def test_is_base(self):
        m = MLPHeadPredictor(in_dim=2, out_dim=5)
        assert isinstance(m, BaseSurrogateModel)
        assert m.state_size() == (2, 5)


# ------------------------------------------------------------------ #
# dataset
# ------------------------------------------------------------------ #
class TestSurrogateDataset:
    def test_len_and_getitem(self):
        X = np.random.randn(20, 3).astype(np.float32)
        Y = np.random.randn(20, 50).astype(np.float32)
        ds = SurrogateDataset(X, Y)
        assert len(ds) == 20
        xi, yi = ds[0]
        assert xi.shape == (3,)
        assert yi.shape == (50,)


# ------------------------------------------------------------------ #
# trainer (tiny, 1 epoch)
# ------------------------------------------------------------------ #
class TestTrainer:
    def test_single_epoch(self):
        m = MLPHeadPredictor(in_dim=3, out_dim=10, hidden_dims=(16,))
        X = np.random.randn(32, 3).astype(np.float32)
        Y = np.random.randn(32, 10).astype(np.float32)
        ds = SurrogateDataset(X, Y)
        tr = Trainer(model=m, train_ds=ds, device=torch.device("cpu"), patience=2)
        hist = tr.fit(epochs=1, batch_size=8)
        assert len(hist["train_loss"]) == 1
        assert hist["train_loss"][0] > 0


# ------------------------------------------------------------------ #
# simulator (train + predict, no env / no rebase)
# ------------------------------------------------------------------ #
class TestSurrogateSimulator:
    def test_train_and_predict(self):
        m = MLPHeadPredictor(in_dim=2, out_dim=20, hidden_dims=(32, 64))
        X = np.random.randn(64, 2).astype(np.float32)
        Y = np.random.randn(64, 20).astype(np.float32)
        sim = SurrogateSimulator(model=m, env=None, rebase_every=5,
                                 device="cpu")
        sim.train(X, Y, epochs=3, batch_size=16, patience=2)
        pred = sim.predict(X[0])
        assert pred.shape == (20,)

    def test_run_no_rebase(self):
        m = MLPHeadPredictor(in_dim=20, out_dim=20, hidden_dims=(32,))
        sim = SurrogateSimulator(model=m, env=None, device="cpu")
        x0 = np.random.randn(20).astype(np.float32)
        traj = sim.run(x0, total_steps=5)
        assert len(traj) == 6  # initial + 5

    def test_save_load(self, tmp_path):
        m = MLPHeadPredictor(in_dim=2, out_dim=10, hidden_dims=(16,))
        sim = SurrogateSimulator(model=m, device="cpu")
        p = tmp_path / "model.pt"
        sim.save(p)

        m2 = MLPHeadPredictor(in_dim=2, out_dim=10, hidden_dims=(16,))
        sim2 = SurrogateSimulator(model=m2, device="cpu")
        sim2.load(p)
        assert sim2.rebase_every == sim.rebase_every
