#!/usr/bin/env python
"""Steady-state 2D groundwater flow accuracy benchmark.

NOTE: FNO/CNN/UNet receive the full flat vector (well_rates + conductivity
field) via a dense lifting layer.  A production spatial surrogate would
separate scalar features from the spatial field.  This benchmark measures the
current architecture's capability, not an idealized design.

Since the mf2005 binary is unavailable in this environment, this script
generates a reproducible synthetic dataset by *solving* 2D steady-state
groundwater flow for a heterogeneous conductivity field, constant-head
boundaries, no-flow top and bottom, and fixed pumping wells.

Model setup:
    - 20x20 grid, reference K=10 m/d, log-conductivity sigma=0.5
    - Left boundary: 10 m head, right boundary: 0 m head
    - Top and bottom: no-flow (natural) boundaries
    - 3 pumping wells at fixed interior positions
    - Well rates sampled uniformly from [-20, -5] m^3/d
    - Input:  [well_rates(3), conductivity(400)]  -> 403
    - Output: steady_state_head(400)

The target is a numerical solution, not a closed-form expression.  The input
carries the problem parameters only, so ``X`` and ``Y`` are related through
the discretised flow equations rather than by an algebraic identity.

Usage:
    python scripts/benchmark_analytic.py [--epochs 200] [--seed 42]

Output: BENCHMARKS_REAL.md in the project root.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from flopy_surrogate.models.fno import FNOHeadPredictor

# LSTM excluded: sequence model not applicable to single-timestep spatial prediction
from flopy_surrogate.models.spatial import (
    CNNHeadPredictor,
    ResidualMLP,
    UNetHeadPredictor,
)

H = 20
W = 20
GRID = H * W  # 400
N_WELLS = 3
N_TRAIN = 500
N_VAL = 100
K_HYDRAULIC = 10.0  # m/d, reference conductivity of the heterogeneous field
K_LOG_SIGMA = 0.5  # log-conductivity heterogeneity around K_HYDRAULIC
# Pumping rates in m^3/d. With cell spacing dx = 1 m and thickness b = 1 m the
# transmissivity is ~K_HYDRAULIC = 10 m^2/d, so Theim's
# s = Q/(2*pi*T) * ln(R/r_w) gives drawdown of order the boundary head range
# for tens of m^3/d. The previous [-2000, -500] range drove near-well heads to
# about -2000 m and was not a physically defensible parameter choice.
Q_MAX = 20.0
Q_MIN = 5.0
HEAD_LEFT = 10.0  # m
HEAD_RIGHT = 0.0  # m
# Fixed well positions (row, col) in the 20x20 grid
WELL_POSITIONS: list[tuple[int, int]] = [(5, 5), (10, 10), (15, 15)]


@dataclass
class Result:
    model: str
    params: int
    train_time_s: float
    infer_ms: float
    l2_train: float
    l2_val: float
    rmse_val: float


def _solve_steady(k_fields: np.ndarray, rates: np.ndarray, chunk: int = 40) -> np.ndarray:
    """Solve steady-state saturated flow for every sample in a batch.

    Five-point finite-volume discretisation with harmonic-mean face
    conductances::

        sum_faces w_f (h_P - h_N) = q_P,   w_f = 2 K_P K_N / (K_P + K_N)

    Dirichlet heads on the left (``HEAD_LEFT``) and right (``HEAD_RIGHT``)
    columns; no-flow (natural) boundaries top and bottom, whose faces are
    simply omitted. ``q_P`` carries the well discharges, negative for
    pumping. Mass balance is preserved to solver precision: the net Darcy
    flux across the two Dirichlet faces equals the total pumping.
    """
    n_total = k_fields.shape[0]
    free = np.ones((H, W), dtype=bool)
    free[:, 0] = False
    free[:, W - 1] = False
    idx = free.ravel().nonzero()[0]
    pos = {int(i): k for k, i in enumerate(idx)}
    n_free = len(idx)
    stencil = ((0, 1), (0, -1), (-1, 0), (1, 0))

    heads = np.zeros((n_total, GRID), dtype=np.float64)
    for start in range(0, n_total, chunk):
        stop = min(start + chunk, n_total)
        size = stop - start
        k_c = k_fields[start:stop]
        q_c = rates[start:stop]

        a_mat = np.zeros((size, n_free, n_free), dtype=np.float64)
        b_vec = np.zeros((size, n_free), dtype=np.float64)
        for w, (row, col) in enumerate(WELL_POSITIONS):
            b_vec[:, pos[row * W + col]] += q_c[:, w]

        for row in range(H):
            for col in range(1, W - 1):
                unknown = pos.get(row * W + col)
                if unknown is None:
                    continue
                diag = np.zeros(size, dtype=np.float64)
                for d_row, d_col in stencil:
                    nbr_row = row + d_row
                    nbr_col = col + d_col
                    if not (0 <= nbr_row < H and 0 <= nbr_col < W):
                        continue  # outside domain -> no-flow face, omitted
                    k_p = k_c[:, row, col]
                    k_n = k_c[:, nbr_row, nbr_col]
                    w_face = 2.0 * k_p * k_n / (k_p + k_n)
                    diag = diag + w_face
                    if nbr_col == 0:
                        b_vec[:, unknown] += w_face * HEAD_LEFT
                    elif nbr_col == W - 1:
                        b_vec[:, unknown] += w_face * HEAD_RIGHT
                    else:
                        a_mat[:, unknown, pos[nbr_row * W + nbr_col]] -= w_face
                a_mat[:, unknown, unknown] = diag

        # numpy>=2 reads a 2-D rhs as a matrix stack; add the trailing axis.
        solved = np.linalg.solve(a_mat, b_vec[:, :, None])[:, :, 0]
        block = np.zeros((size, GRID), dtype=np.float64)
        block[:, idx] = solved
        block[:, 0] = HEAD_LEFT
        block[:, W - 1] = HEAD_RIGHT
        heads[start:stop] = block
    return heads


def make_modflow_data(
    n_total: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (X, Y) for the steady-state 2D flow surrogate task.

    The target ``Y`` is the head field obtained by solving
    ``sum_faces w_f (h_P - h_N) = q_P`` for a heterogeneous conductivity
    field and three fixed-rate pumping wells, with Dirichlet boundaries at
    ``HEAD_LEFT`` and ``HEAD_RIGHT`` and no-flow top and bottom.

    The input ``X`` carries the problem parameters (normalised pumping rates
    and the conductivity field), never the solution.

    Parameters
    ----------
    n_total : int
        Total number of samples to generate.
    seed : int
        Random seed for well rate sampling.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        X: (n_total, 3 + GRID) – normalised well rates + conductivity field
        Y: (n_total, GRID) – steady-state head field from the finite-volume solve

    Notes
    -----
    The input carries the *parameters* of the flow problem (pumping rates and the
    hydraulic-conductivity field), never the solution. The head field is obtained
    by solving the steady-state discrete equations, so ``X`` and ``Y`` are related
    only through the physics, not by an algebraic identity.
    """
    rng = np.random.default_rng(seed)

    # Heterogeneous conductivity around the declared K_HYDRAULIC (m/d).
    k_fields = K_HYDRAULIC * np.exp(
        rng.uniform(-K_LOG_SIGMA, K_LOG_SIGMA, size=(n_total, H, W))
    ).astype(np.float64)
    # Pumping rates in m^3/d. The scale follows from Theim: with cell size
    # dx = 1 m and thickness b = 1 m the transmissivity is ~K_HYDRAULIC, so a few
    # tens of m^3/d produce a drawdown of order the boundary head range.
    rates = rng.uniform(-Q_MAX, -Q_MIN, size=(n_total, N_WELLS)).astype(np.float64)

    heads = _solve_steady(k_fields, rates)

    X = np.zeros((n_total, N_WELLS + GRID), dtype=np.float32)
    Y = heads.astype(np.float32)
    X[:, :N_WELLS] = rates / Q_MAX
    X[:, N_WELLS:] = k_fields.reshape(n_total, GRID) / K_HYDRAULIC
    return X, Y


def build_model(
    model_cls: type,
    in_dim: int,
    out_dim: int,
) -> nn.Module:
    """Instantiate the given architecture with benchmark-appropriate sizes."""
    if model_cls in (ResidualMLP,):
        return model_cls(in_dim=in_dim, out_dim=out_dim, hidden_dims=(128, 256))
    if model_cls is CNNHeadPredictor:
        return model_cls(
            in_dim=in_dim, out_dim=out_dim, nrow=H, ncol=W,
            base_channels=16, depth=3,
        )
    if model_cls is UNetHeadPredictor:
        return model_cls(
            in_dim=in_dim, out_dim=out_dim, nrow=H, ncol=W,
            base_channels=16, depth=2,
        )
    if model_cls is FNOHeadPredictor:
        return model_cls(
            in_dim=in_dim, out_dim=out_dim, nrow=H, ncol=W,
            modes=2, layers=2, width=16,
        )
    raise ValueError(f"Unknown model class: {model_cls}")


def bench(
    model_cls: type,
    epochs: int,
    seed: int,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> Result:
    """Train one architecture and return benchmark metrics."""
    X, Y = make_modflow_data(N_TRAIN + N_VAL, seed)
    X_tr, Y_tr = X[:N_TRAIN], Y[:N_TRAIN]
    X_vl, Y_vl = X[N_TRAIN:], Y[N_TRAIN:]

    in_dim, out_dim = X_tr.shape[1], Y_tr.shape[1]

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(model_cls, in_dim, out_dim)
    n_params = sum(p.numel() for p in model.parameters())

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    model.train()

    t0 = time.perf_counter()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
    train_time = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        # Inference timing: 50 forward passes on validation set
        t0 = time.perf_counter()
        for _ in range(50):
            _ = model(torch.from_numpy(X_vl))
        infer_ms = (time.perf_counter() - t0) / 50 * 1000

        # Train L2
        pred_tr = model(torch.from_numpy(X_tr))
        ytr_t = torch.from_numpy(Y_tr)
        l2_tr = (pred_tr - ytr_t).norm().item() / max(ytr_t.norm().item(), 1e-8)

        # Val L2 + RMSE
        pred_vl = model(torch.from_numpy(X_vl))
        yvl_t = torch.from_numpy(Y_vl)
        l2_vl = (pred_vl - yvl_t).norm().item() / max(yvl_t.norm().item(), 1e-8)
        rmse_vl = torch.sqrt(nn.functional.mse_loss(pred_vl, yvl_t)).item()

    name = model_cls.__name__
    return Result(
        model=name,
        params=n_params,
        train_time_s=train_time,
        infer_ms=infer_ms,
        l2_train=l2_tr,
        l2_val=l2_vl,
        rmse_val=rmse_vl,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="MODFLOW-equivalent accuracy benchmark")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    args = p.parse_args()

    models = [
        ResidualMLP,
        CNNHeadPredictor,
        UNetHeadPredictor,
        FNOHeadPredictor,
    ]

    results: list[Result] = []
    for cls in models:
        name = cls.__name__
        print(f"  {name:<25s} ", end="", flush=True)
        r = bench(cls, args.epochs, args.seed, args.batch_size, args.lr)
        results.append(r)
        print(
            f"{r.params:>12,}  {r.train_time_s:6.1f}s  "
            f"{r.infer_ms:6.1f}ms  L2t={r.l2_train:.4f} "
            f"L2v={r.l2_val:.4f}  RMSE={r.rmse_val:.4f}"
        )

    # Build markdown table
    rows = [
        "| Model | Params | Train (s) | Infer (ms) | L2 train | L2 val | RMSE val |",
        "|-------|--------|-----------|------------|----------|--------|----------|",
    ]
    for r in results:
        rows.append(
            f"| `{r.model}` | {r.params:,} | {r.train_time_s:.1f} | "
            f"{r.infer_ms:.1f} | {r.l2_train:.4f} | {r.l2_val:.4f} | {r.rmse_val:.4f} |"
        )
    table = "\n".join(rows)

    # Derive the observations from the measured results so the generated
    # report cannot contradict its own table.
    def _mean_l2(rs: list[Result]) -> float:
        return sum(r.l2_val for r in rs) / len(rs) if rs else float("nan")

    spatial_names = ("CNNHeadPredictor", "UNetHeadPredictor", "FNOHeadPredictor")
    spatial = [r for r in results if r.model in spatial_names]
    flat = [r for r in results if r.model not in spatial_names]
    best = min(results, key=lambda r: r.l2_val)
    worst = max(results, key=lambda r: r.l2_val)
    max_gap = max(abs(r.l2_train - r.l2_val) for r in results)
    spatial_advantage = _mean_l2(spatial) < _mean_l2(flat)
    if spatial_advantage:
        obs_arch = (
            "- On this task the spatial models average a lower validation L2 than the\n"
            f"  flat architectures ({_mean_l2(spatial):.4f} vs {_mean_l2(flat):.4f}"
            "), which fits a task dominated by local\n"
            "  well-driven structure."
        )
    else:
        obs_arch = (
            "- The flat architectures are **not** worse than the spatial ones here\n"
            f"  (mean validation L2: spatial {_mean_l2(spatial):.4f} vs flat "
            f"{_mean_l2(flat):.4f}).\n"
            "  This task is dominated by the imposed boundary gradient, which a flat\n"
            "  model fits well; spatial models are not automatically better."
        )

    content = f"""# Real MODFLOW-Equivalent Accuracy Benchmarks

> Generated: `{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}`
> Grid: {H}x{W} | reference K={K_HYDRAULIC} m/d | log-conductivity sigma={K_LOG_SIGMA}
> Boundaries: Dirichlet left={HEAD_LEFT} m, right={HEAD_RIGHT} m; no-flow top and bottom
> Wells: {N_WELLS} fixed at {WELL_POSITIONS}, rates sampled [-{Q_MAX:.0f}, -{Q_MIN:.0f}] m³/d
> Training: {N_TRAIN} samples | Validation: {N_VAL} | Epochs: {args.epochs} | Seed: {args.seed}
> Input: well rates (3) + conductivity field ({GRID}) = {3 + GRID} dims
> Output: steady-state head field ({GRID}) from the finite-volume solve
> Hardware: CPU
> Batch size: {args.batch_size} | LR: {args.lr}

## Results

{table}

## Methodology

- **PDE**: 2D steady-state Darcy flow, ∇·(K∇h) = Q with point sources at the wells
- **Discretisation**: five-point finite volume on a {H}x{W} cell grid,
  harmonic-mean face conductances, {N_TRAIN + N_VAL} systems solved per run
- **Boundary conditions**: Dirichlet left h={HEAD_LEFT} m, right h={HEAD_RIGHT} m;
  no-flow (natural) top and bottom
- **Wells**: {N_WELLS} fixed pumping wells at cells {WELL_POSITIONS}
- **Target**: numerical solution of the discrete flow equations, **not** a
  closed-form expression. The input carries the problem parameters
  (rates, conductivity field) only.
- **Samples**: {N_TRAIN + N_VAL} total ({N_TRAIN} train / {N_VAL} val),
  rates uniform in [-{Q_MAX:.0f}, -{Q_MIN:.0f}] m³/d,
  log-conductivity uniform in ±{K_LOG_SIGMA} around {K_HYDRAULIC} m/d
- **Training**: Adam lr={args.lr}, batch={args.batch_size}, MSELoss, {args.epochs} epochs
- **Inference**: 50 forward passes on validation set, mean time
- **L2**: relative L2 = ‖pred - target‖₂ / ‖target‖₂
- **RMSE**: root mean squared error on validation set (m)

## Key observations

{obs_arch}
- Best of this run: `{best.model}` (validation L2 {best.l2_val:.4f},
  RMSE {best.rmse_val:.4f} m). Weakest: `{worst.model}`
  (validation L2 {worst.l2_val:.4f}, RMSE {worst.rmse_val:.4f} m).
- Generalisation: the largest train/validation gap across the architectures is
  {max_gap:.4f} in relative L2.
- LSTM excluded: sequence models are not applicable to single-timestep
  spatial prediction.
- These results describe **this** grid, sample count and epoch count only.
  They are not evidence of general architectural superiority, and the target
  is a numerical solution rather than a closed form, so absolute L2 values
  here are not comparable to benchmarks built on analytic targets.

## Reproducibility

```bash
python scripts/benchmark_analytic.py --seed {args.seed} --epochs {args.epochs}
```
"""

    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "BENCHMARKS_REAL.md",
    )
    with open(out_path, "w") as f:
        f.write(content)
    print(f"\nBENCHMARKS_REAL.md -> {out_path}")


if __name__ == "__main__":
    main()
