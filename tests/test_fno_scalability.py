"""FNO scalability tests: reduced FNO on 50×50 and 100×100 grids."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from flopy_surrogate.core.dataset import SurrogateDataset
from flopy_surrogate.models.fno import FNOHeadPredictor


class _AnalyticPDEEnv:
    """Generate training data from an analytic steady-state solution.

    Per-sample ambient gradient + radial drawdown from 2 pumping wells
    at fixed positions.  Input features: normalised well rates plus the
    *ambient* field (pre-pumping) carrying stress markers at the well
    cells, because the callers below feed spatial-only input and would
    otherwise have no way to locate the stress.  Target: the resulting
    head field.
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
        wy = np.rint(np.linspace(0.25, 0.75, self.n_wells) * (self.nrow - 1)).astype(int)
        wx = np.rint(np.linspace(0.25, 0.75, self.n_wells) * (self.ncol - 1)).astype(int)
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
            marker = ambient.copy()
            for k in range(self.n_wells):
                marker[wy[k], wx[k]] += 5.0  # input side only
            X[i, self.n_wells :] = marker.flatten() * 0.1
        return X, Y


def _relative_l2(pred: np.ndarray, target: np.ndarray) -> float:
    """Relative L2 error: ||pred - target|| / ||target||."""
    return float(np.linalg.norm(pred - target) / (np.linalg.norm(target) + 1e-12))


def test_fno_100x100_reduced_config() -> None:
    """FNO on 100×100 grid, modes=2 layers=2 width=8, val rel-L2 < 0.60."""
    nrow, ncol, n_wells = 100, 100, 2
    env = _AnalyticPDEEnv(nrow=nrow, ncol=ncol, n_wells=n_wells)
    X, Y = env.generate_dataset(n_samples=50, seed=42)

    X_train, Y_train = X[:40], Y[:40]
    X_val, Y_val = X[40:], Y[40:]

    # Use spatial-only input (nrow*ncol) so FNO uses lightweight Conv2d lifting
    grid = nrow * ncol
    X_sp_train = X_train[:, n_wells:]
    X_sp_val = X_val[:, n_wells:]

    model = FNOHeadPredictor(
        in_dim=grid,
        out_dim=grid,
        nrow=nrow,
        ncol=ncol,
        modes=2,
        layers=2,
        width=8,
    )

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 100_000, f"Parameter count {n_params} >= 100000"

    dataset = SurrogateDataset(X_sp_train, Y_train)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    model.train()
    for _ in range(100):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(torch.from_numpy(X_sp_val)).numpy()
    val_rel_l2 = _relative_l2(val_pred, Y_val)
    assert val_rel_l2 < 0.60, f"Val relative L2 {val_rel_l2:.4f} >= 0.60"

    sample = torch.from_numpy(X_sp_val[0:1])
    t0 = time.monotonic()
    with torch.no_grad():
        model(sample)
    fwd_time = time.monotonic() - t0
    assert fwd_time < 10.0, f"Forward pass {fwd_time:.2f}s >= 10s"

    print(f"[100x100] params={n_params} val_rel_L2={val_rel_l2:.4f} fwd={fwd_time:.3f}s")


def test_fno_50x50_reduced_config() -> None:
    """FNO on 50×50 grid, modes=2 layers=2 width=8, val rel-L2 < 0.50."""
    nrow, ncol, n_wells = 50, 50, 2
    env = _AnalyticPDEEnv(nrow=nrow, ncol=ncol, n_wells=n_wells)
    X, Y = env.generate_dataset(n_samples=50, seed=42)

    X_train, Y_train = X[:40], Y[:40]
    X_val, Y_val = X[40:], Y[40:]

    # Use spatial-only input (nrow*ncol) so FNO uses lightweight Conv2d lifting
    grid = nrow * ncol
    X_sp_train = X_train[:, n_wells:]
    X_sp_val = X_val[:, n_wells:]

    model = FNOHeadPredictor(
        in_dim=grid,
        out_dim=grid,
        nrow=nrow,
        ncol=ncol,
        modes=2,
        layers=2,
        width=8,
    )

    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 100_000, f"Parameter count {n_params} >= 100000"

    dataset = SurrogateDataset(X_sp_train, Y_train)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    model.train()
    for _ in range(100):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(torch.from_numpy(X_sp_val)).numpy()
    val_rel_l2 = _relative_l2(val_pred, Y_val)
    assert val_rel_l2 < 0.50, f"Val relative L2 {val_rel_l2:.4f} >= 0.50"

    sample = torch.from_numpy(X_sp_val[0:1])
    t0 = time.monotonic()
    with torch.no_grad():
        model(sample)
    fwd_time = time.monotonic() - t0
    assert fwd_time < 10.0, f"Forward pass {fwd_time:.2f}s >= 10s"

    print(f"[50x50] params={n_params} val_rel_L2={val_rel_l2:.4f} fwd={fwd_time:.3f}s")
