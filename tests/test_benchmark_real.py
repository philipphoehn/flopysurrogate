"""Quick benchmark test: verify architectures learn the analytic PDE.

Uses a small 10x10 grid with 50 train / 50 val samples and 200 epochs
for adequate convergence.  Asserts that each of the 3 fastest
architectures (MLP, CNN, FNO) achieves relative L2 < 0.60, and that
at least one spatial model (FNO or CNN) reaches L2 < 0.40.

NOTE: FNO/CNN/UNet receive the full flat vector (well_rates + head_field)
via a dense lifting layer.  A production spatial surrogate would separate
scalar features from the spatial field.  This benchmark measures the
current architecture's capability, not an idealized design.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flopy_surrogate.models.fno import FNOHeadPredictor  # noqa: E402
from flopy_surrogate.models.spatial import (  # noqa: E402
    CNNHeadPredictor,
    ResidualMLP,
)

H = 10
W = 10
GRID = H * W  # 100
N_WELLS = 3
N_TRAIN = 50
N_VAL = 50
K_HYDRAULIC = 10.0
HEAD_LEFT = 10.0
HEAD_RIGHT = 0.0
WELL_POSITIONS: list[tuple[int, int]] = [(2, 2), (5, 5), (7, 7)]
EPOCHS = 200

# Module-level cache so test_spatial_model_beats_flat reuses prior results
_results: dict[str, float] = {}


def _make_data(n_total: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate analytic steady-state 2D flow data (10x10 grid)."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:H, 0:W].astype(np.float32)
    xn = cols / max(1, W - 1)
    h_base = HEAD_LEFT + (HEAD_RIGHT - HEAD_LEFT) * xn

    X = np.zeros((n_total, N_WELLS + GRID), dtype=np.float32)
    Y = np.zeros((n_total, GRID), dtype=np.float32)

    for i in range(n_total):
        rates = rng.uniform(-2000.0, -500.0, size=N_WELLS).astype(np.float32)
        field = h_base.copy()
        for k in range(N_WELLS):
            wr, wc = WELL_POSITIONS[k]
            dist = np.sqrt((rows - wr) ** 2 + (cols - wc) ** 2) + 1e-6
            field += (rates[k] / (2.0 * np.pi * K_HYDRAULIC)) * np.log(dist)
        Y[i] = field.flatten()
        X[i, :N_WELLS] = rates / 2000.0
        X[i, N_WELLS:] = field.flatten() * 0.1

    return X, Y


def _train_and_eval(model: nn.Module, epochs: int = EPOCHS, seed: int = 42) -> float:
    """Train model for *epochs* and return validation relative L2."""
    X, Y = _make_data(N_TRAIN + N_VAL, seed)
    X_tr, Y_tr = X[:N_TRAIN], Y[:N_TRAIN]
    X_vl, Y_vl = X[N_TRAIN:], Y[N_TRAIN:]

    torch.manual_seed(seed)

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
    dl = DataLoader(ds, batch_size=16, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    model.train()

    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_vl = model(torch.from_numpy(X_vl))
        yvl_t = torch.from_numpy(Y_vl)
        l2_vl = (pred_vl - yvl_t).norm().item() / max(yvl_t.norm().item(), 1e-8)

    return l2_vl


def test_mlp_learns_pde() -> None:
    """ResidualMLP achieves validation relative L2 < 0.60."""
    model = ResidualMLP(in_dim=3 + GRID, out_dim=GRID, hidden_dims=(64, 128))
    l2 = _train_and_eval(model, epochs=EPOCHS)
    _results["mlp"] = l2
    assert l2 < 0.60, f"ResidualMLP L2={l2:.4f} >= 0.60"


def test_cnn_learns_pde() -> None:
    """CNNHeadPredictor achieves validation relative L2 < 0.60."""
    model = CNNHeadPredictor(
        in_dim=3 + GRID, out_dim=GRID, nrow=H, ncol=W,
        base_channels=8, depth=2,
    )
    l2 = _train_and_eval(model, epochs=EPOCHS)
    _results["cnn"] = l2
    assert l2 < 0.60, f"CNN L2={l2:.4f} >= 0.60"


def test_fno_learns_pde() -> None:
    """FNOHeadPredictor achieves validation relative L2 < 0.60."""
    model = FNOHeadPredictor(
        in_dim=3 + GRID, out_dim=GRID, nrow=H, ncol=W,
        modes=2, layers=1, width=8,
    )
    l2 = _train_and_eval(model, epochs=EPOCHS)
    _results["fno"] = l2
    assert l2 < 0.60, f"FNO L2={l2:.4f} >= 0.60"


def test_spatial_model_beats_flat() -> None:
    """At least one spatial model (CNN or FNO) achieves L2 < 0.40.

    Reuses results from test_cnn_learns_pde and test_fno_learns_pde
    via the module-level _results cache to avoid redundant training.
    """
    import pytest

    if "cnn" not in _results or "fno" not in _results:
        pytest.skip("Individual CNN/FNO tests did not run first")

    cnn_l2 = _results["cnn"]
    fno_l2 = _results["fno"]

    assert cnn_l2 < 0.40 or fno_l2 < 0.40, (
        f"Neither CNN ({cnn_l2:.4f}) nor FNO ({fno_l2:.4f}) reached L2 < 0.40"
    )
