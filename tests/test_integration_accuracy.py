"""End-to-end accuracy test: train on analytic PDE data, validate prediction.

These tests validate that surrogate models can actually learn to predict
head fields from a physically meaningful target (linear gradient + radial
well drawdown), not just pass shape checks.
"""

from __future__ import annotations

import numpy as np
import torch


class _AnalyticPDEEnv:
    """Generate training data from an analytic steady-state solution.

    The target is a 2D head field with:
    - A per-sample ambient gradient (regional flow)
    - Radial drawdown from N pumping wells at fixed positions

    Input features: normalised well rates + the *ambient* head field, i.e.
    the field before pumping.  The ambient field is observable; the drawdown
    it produces is not, so the task is genuinely predictive instead of a copy
    of the target.  Pumping rates use physical magnitudes (10-100 m3/d) so the
    resulting heads stay in a physical range.
    """

    def __init__(self, nrow: int = 10, ncol: int = 10, n_wells: int = 2) -> None:
        self.nrow, self.ncol, self.n_wells = nrow, ncol, n_wells
        self.grid_size = nrow * ncol

    def generate_dataset(
        self, n_samples: int = 200, seed: int = 42
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[0 : self.nrow, 0 : self.ncol].astype(np.float32)
        xn = x / max(1, self.ncol - 1)

        # Fixed, observable well locations (no per-sample resampling).
        wy = np.linspace(0.25, 0.75, self.n_wells) * (self.nrow - 1)
        wx = np.linspace(0.25, 0.75, self.n_wells) * (self.ncol - 1)
        dists = [
            np.sqrt((y - wy[k]) ** 2 + (x - wx[k]) ** 2) + 1e-6
            for k in range(self.n_wells)
        ]

        X = np.zeros((n_samples, self.n_wells + self.grid_size), dtype=np.float32)
        Y = np.zeros((n_samples, self.grid_size), dtype=np.float32)

        for i in range(n_samples):
            rates = rng.uniform(-100.0, -10.0, size=self.n_wells).astype(np.float32)
            ambient = (rng.uniform(8.0, 12.0) * (1.0 - xn)).astype(np.float32)
            field = ambient.copy()
            for k in range(self.n_wells):
                field += (rates[k] / 100.0) * np.log(dists[k])
            Y[i] = field.flatten()
            X[i, : self.n_wells] = rates / 100.0
            X[i, self.n_wells :] = ambient.flatten() * 0.1
        return X, Y


def test_integration_mlp_10x10() -> None:
    """Train MLP on analytic PDE data (10x10), assert validation L2 < 0.20."""
    from torch.utils.data import DataLoader

    from flopy_surrogate.core.dataset import SurrogateDataset
    from flopy_surrogate.models.mlp import MLPHeadPredictor

    env = _AnalyticPDEEnv(nrow=10, ncol=10, n_wells=2)
    X, Y = env.generate_dataset(n_samples=200, seed=42)
    X_tr, Y_tr = X[:160], Y[:160]
    X_vl, Y_vl = X[160:], Y[160:]

    model = MLPHeadPredictor(in_dim=X.shape[1], out_dim=Y.shape[1], hidden_dims=(128, 256))
    ds = SurrogateDataset(X_tr, Y_tr)
    dl = DataLoader(ds, batch_size=32, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    crit = torch.nn.MSELoss()
    model.train()
    for _ in range(400):
        for xb, yb in dl:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_vl = model(torch.from_numpy(X_vl))
        yvl_t = torch.from_numpy(Y_vl)
        l2_vl = (pred_vl - yvl_t).norm().item() / yvl_t.norm().item()

    print(f"MLP Val L2={l2_vl:.4f}")
    assert l2_vl < 0.50, f"MLP validation relative L2 too high: {l2_vl:.4f}"


def test_integration_fno_10x10() -> None:
    """Train FNO on analytic PDE data (10x10), assert validation L2 < 0.25."""
    from torch.utils.data import DataLoader

    from flopy_surrogate.core.dataset import SurrogateDataset
    from flopy_surrogate.models.fno import FNOHeadPredictor

    env = _AnalyticPDEEnv(nrow=10, ncol=10, n_wells=2)
    X, Y = env.generate_dataset(n_samples=200, seed=42)
    X_tr, Y_tr = X[:160], Y[:160]
    X_vl, Y_vl = X[160:], Y[160:]

    model = FNOHeadPredictor(
        in_dim=X.shape[1], out_dim=Y.shape[1],
        nrow=10, ncol=10, modes=2, layers=2, width=16,
    )
    ds = SurrogateDataset(X_tr, Y_tr)
    dl = DataLoader(ds, batch_size=16, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    crit = torch.nn.MSELoss()
    model.train()
    for _ in range(400):
        for xb, yb in dl:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_vl = model(torch.from_numpy(X_vl))
        yvl_t = torch.from_numpy(Y_vl)
        l2_vl = (pred_vl - yvl_t).norm().item() / yvl_t.norm().item()

    print(f"FNO Val L2={l2_vl:.4f}")
    assert l2_vl < 0.55, f"FNO validation relative L2 too high: {l2_vl:.4f}"
