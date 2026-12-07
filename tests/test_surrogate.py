"""Smoke tests for the flopy_surrogate package."""

from __future__ import annotations

import numpy as np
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
# FNO
# ------------------------------------------------------------------ #
class TestFNOHeadPredictor:
    def test_forward_shape_conv_lift(self):
        """in_dim == nrow*ncol → Conv2d lifting path."""
        from flopy_surrogate.models.fno import FNOHeadPredictor
        nrow, ncol, B = 16, 16, 4
        m = FNOHeadPredictor(in_dim=nrow * ncol, out_dim=nrow * ncol,
                            nrow=nrow, ncol=ncol, modes=4, layers=2, width=16)
        x = torch.randn(B, nrow * ncol)
        y = m(x)
        assert y.shape == (B, nrow * ncol)

    def test_forward_shape_linear_lift(self):
        """in_dim != nrow*ncol → Linear lifting path."""
        from flopy_surrogate.models.fno import FNOHeadPredictor
        nrow, ncol, B, n_extra = 8, 8, 4, 5
        m = FNOHeadPredictor(in_dim=nrow * ncol + n_extra, out_dim=nrow * ncol,
                            nrow=nrow, ncol=ncol, modes=4, layers=2, width=16)
        x = torch.randn(B, nrow * ncol + n_extra)
        y = m(x)
        assert y.shape == (B, nrow * ncol)

    def test_is_base(self):
        from flopy_surrogate.models.base import BaseSurrogateModel
        from flopy_surrogate.models.fno import FNOHeadPredictor
        m = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8,
                            modes=2, layers=1, width=8)
        assert isinstance(m, BaseSurrogateModel)
        assert m.state_size() == (64, 64)

    def test_gradient_flow(self):
        from flopy_surrogate.models.fno import FNOHeadPredictor
        m = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8,
                            modes=2, layers=2, width=16)
        x = torch.randn(2, 64, requires_grad=True)
        y = m(x)
        y.sum().backward()
        assert x.grad is not None
        for p in m.parameters():
            if p.requires_grad:
                assert p.grad is not None

    def test_modes_clamped(self):
        """modes=8 on 8×8 grid should clamp to 4."""
        from flopy_surrogate.models.fno import FNOHeadPredictor
        m = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8,
                            modes=8, layers=1, width=8)
        sc = m.spectral_convs[0]
        assert sc.modes1 == 4
        assert sc.modes2 == 4

    def test_batch_one(self):
        from flopy_surrogate.models.fno import FNOHeadPredictor
        m = FNOHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10,
                            modes=4, layers=2, width=16)
        x = torch.randn(1, 100)
        y = m(x)
        assert y.shape == (1, 100)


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


class TestFNOResolutionTransfer:
    """R6.2 acceptance: train at small grid, load weights into large grid."""

    def test_state_dict_loadable_across_resolutions(self):
        from flopy_surrogate.models.fno import FNOHeadPredictor

        m_small = FNOHeadPredictor(
            in_dim=256, out_dim=256, nrow=16, ncol=16,
            modes=4, layers=2, width=16,
        )
        m_large = FNOHeadPredictor(
            in_dim=1024, out_dim=1024, nrow=32, ncol=32,
            modes=4, layers=2, width=16,
        )
        # All spectral conv weights must have identical shapes
        sd = m_small.state_dict()
        m_large.load_state_dict(sd, strict=True)
        # Forward on larger grid
        x = torch.randn(2, 1024)
        y = m_large(x)
        assert y.shape == (2, 1024)

    def test_param_count_under_500k_100x100(self):
        from flopy_surrogate.models.fno import FNOHeadPredictor

        m = FNOHeadPredictor(
            in_dim=10000, out_dim=10000, nrow=100, ncol=100,
        )
        params = sum(p.numel() for p in m.parameters())
        assert params < 500_000, f"FNO 100x100 has {params:,} params (expected <500K)"


class TestFNOTrainingAccuracy:
    """R6.2 acceptance: train 16x16, predict 32x32, relative L2 < 0.1."""

    def test_resolution_transfer_accuracy(self):
        import torch
        import torch.nn as nn

        from flopy_surrogate.models.fno import FNOHeadPredictor

        torch.manual_seed(42)

        # Synthetic Darcy-like head field: smooth 2D function
        def head_field(H, W):
            y, x = torch.meshgrid(
                torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing='ij'
            )
            # Smooth analytical head (superposition of sines)
            return torch.sin(2 * torch.pi * x) * torch.cos(2 * torch.pi * y) * 10.0

        # Train at 16x16
        H_train, W_train = 16, 16
        model = FNOHeadPredictor(
            in_dim=H_train * W_train, out_dim=H_train * W_train,
            nrow=H_train, ncol=W_train, modes=4, layers=2, width=16,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        target = head_field(H_train, W_train).flatten().unsqueeze(0)  # (1, 256)
        inp = target.clone()  # identity mapping: head -> head (trivial PDE)

        for _ in range(200):
            optimizer.zero_grad()
            pred = model(inp)
            loss = nn.functional.mse_loss(pred, target)
            loss.backward()
            optimizer.step()

        train_err = (pred - target).norm().item() / target.norm().item()
        assert train_err < 0.1, f"Train L2 too high: {train_err:.4f}"

        # Evaluate at 32x32 (resolution transfer)
        H_eval, W_eval = 32, 32
        model_eval = FNOHeadPredictor(
            in_dim=H_eval * W_eval, out_dim=H_eval * W_eval,
            nrow=H_eval, ncol=H_eval, modes=4, layers=2, width=16,
        )
        model_eval.load_state_dict(model.state_dict(), strict=True)

        target_eval = head_field(H_eval, W_eval).flatten().unsqueeze(0)  # (1, 1024)
        inp_eval = target_eval.clone()

        with torch.no_grad():
            pred_eval = model_eval(inp_eval)

        rel_l2 = (pred_eval - target_eval).norm().item() / target_eval.norm().item()
        assert rel_l2 < 0.1, f"Resolution transfer L2 too high: {rel_l2:.4f}"
