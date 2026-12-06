#!/usr/bin/env python3
"""Complex 2-D MODFLOW 6 model – 100×100 with log-normal K heterogeneity.

Geometry
--------
- 100 × 100 cell grid (10 m × 8 m cells → 1 km × 800 m domain)
- Left edge:  Constant Head (CHD) at 50 m – high-head river
- Right edge: Constant Head (CHD) at 30 m – low-head river
- Log-normal K: median 1e-3 m/s, σ(ln K) = 0.8
- Clay lens: rows 45–55, K reduced by 100×
- Two pumping wells: (30,65) at -0.5 m³/s, (70,35) at -0.3 m³/s
- Steady-state, single layer

Surrogate workflow
------------------
1. Generate training data by sweeping well rates
2. Train an MLP surrogate: (Q1, Q2) → head field (10 000 values)
3. Run: surrogate predicts k steps → MODFLOW solves 1 step to reground → repeat

Usage
-----
    python examples/example_complex_2d.py

Outputs
-------
- Prints head statistics, training loss, rebase timing
- Saves complex2d_surrogate.pt and two PNG plots
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# ─── project imports ─────────────────────────────────────────────── #
from flopy_surrogate.env.mf6_env import MF6FileEnv, find_mf6_binary
from flopy_surrogate.models.mlp import MLPHeadPredictor
from flopy_surrogate.train.trainer import Trainer

# ─── paths ───────────────────────────────────────────────────────── #
PROJECT = Path(__file__).resolve().parent.parent

MF6_BIN = os.environ.get("MF6_BIN", find_mf6_binary("linux"))
WORKDIR = tempfile.mkdtemp(prefix="flopy_surrogate_complex2d_")
OUT = Path(__file__).resolve().parent


def main() -> None:
    print("=" * 60)
    print("  FloPySurrogate – Complex 2-D (100×100) Example")
    print("=" * 60)

    # ─── 1. Build the environment ───────────────────────────────────
    print("\n[1] Building 100×100 MF6 model…")
    t0 = time.perf_counter()

    env = MF6FileEnv(
        mf6_binary=MF6_BIN,
        workdir=WORKDIR,
        nrow=100,
        ncol=100,
        delr=10.0,
        delc=8.0,
        top=50.0,
        botm=[0.0],
        chd_left_head=50.0,
        chd_right_head=30.0,
        wells={"30,65": -0.15, "70,35": -0.1},
        hk_median=5e-3,
        hk_sigma=0.8,
        clay_lens_rows=(45, 55),
        seed=42,
        strt=40.0,
    )
    env.build()
    env.solve()
    head0 = env.get_state().reshape(100, 100)

    print(f"  Build + solve: {time.perf_counter()-t0:.2f}s")
    print(f"  Head range: [{head0.min():.2f}, {head0.max():.2f}] m")
    print(f"  Well 1 (30,65): {head0[29,64]:.2f} m")
    print(f"  Well 2 (70,35): {head0[69,34]:.2f} m")

    # ─── 2. Generate training data ──────────────────────────────────
    print("\n[2] Generating training data (sweeping well rates)…")
    t0 = time.perf_counter()

    param_ranges = {
        "well_30,65": (-0.3, -0.05),
        "well_70,35": (-0.25, -0.03),
    }
    X, Y = env.generate_dataset(
        param_ranges=param_ranges,
        n_samples=200,
        seed=123,
    )
    # Filter out samples with dry cells
    valid = np.all(Y > -1e20, axis=1)
    X, Y = X[valid], Y[valid]
    print(
        f"  Generated {len(X)} valid samples "
        f"({valid.sum()}/{valid.size} no dry cells) in {time.perf_counter()-t0:.1f}s"
    )
    print(f"  X shape: {X.shape}, Y shape: {Y.shape}")
    print(f"  Head range across samples: [{Y.min():.2f}, {Y.max():.2f}] m")

    # ─── 3. Train surrogate ─────────────────────────────────────────
    print("\n[3] Training MLP surrogate (2 → 10000)…")
    t0 = time.perf_counter()

    model = MLPHeadPredictor(
        in_dim=2,
        hidden_dims=(128, 256, 128),
        out_dim=10000,
        activation="relu",
    )

    # 90/10 split
    idx = np.random.permutation(len(X))
    n_train = int(0.9 * len(X))
    X_tr, Y_tr = X[idx[:n_train]].astype(np.float32), Y[idx[:n_train]].astype(np.float32)
    X_va, Y_va = X[idx[n_train:]].astype(np.float32), Y[idx[n_train:]].astype(np.float32)

    from torch.utils.data import TensorDataset
    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr))
    val_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(Y_va))

    trainer = Trainer(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        lr=1e-3,
        patience=10,
    )
    history = trainer.fit(epochs=80, batch_size=16)
    print(f"  Training: {time.perf_counter()-t0:.1f}s")
    print(f"  Final val loss: {history['val_loss'][-1]:.4f}")

    # ─── 4. Run with rebase ─────────────────────────────────────────
    print("\n[4] Running 20 steps (rebase every 5)…")
    t0 = time.perf_counter()

    model.eval()
    rebase_every = 5
    n_steps = 20

    # Simulate: well rates drift over time
    well1_rates = np.linspace(-0.1, -0.3, n_steps)
    well2_rates = np.linspace(-0.05, -0.25, n_steps)

    mf_calls = 0
    surrogate_calls = 0
    max_errs = []

    current_head = head0.copy()

    for step in range(1, n_steps + 1):
        x_t = np.array([well1_rates[step - 1], well2_rates[step - 1]], dtype=np.float32)

        # Surrogate prediction
        with torch.no_grad():
            x_torch = torch.from_numpy(x_t).unsqueeze(0).to(next(model.parameters()).device)
            pred_flat = model(x_torch).numpy().flatten()

        surrogate_calls += 1
        pred = pred_flat.reshape(100, 100)

        # Rebase check
        if step % rebase_every == 0:
            # Update wells and solve MODFLOW for 1 step
            env.set_wells({"30,65": well1_rates[step - 1], "70,35": well2_rates[step - 1]})
            gt_flat = env.get_state()
            gt = gt_flat.reshape(100, 100)
            mf_calls += 1
            current_head = gt  # reground
        else:
            gt = current_head  # no MODFLOW call
            current_head = pred  # use surrogate output

        max_errs.append(np.abs(pred - gt).max())

    elapsed = time.perf_counter() - t0
    print(f"  Steps: {n_steps}, Surrogate calls: {surrogate_calls}, MODFLOW calls: {mf_calls}")
    print(f"  Time: {elapsed:.2f}s")
    print(
        f"  Max error per step: min={min(max_errs):.3f}, "
        f"max={max(max_errs):.3f}, mean={np.mean(max_errs):.3f}"
    )

    # ─── 5. Save & plot ─────────────────────────────────────────────
    print("\n[5] Saving artefacts…")
    torch.save(model.state_dict(), str(OUT / "complex2d_surrogate.pt"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Head field
    im0 = axes[0].imshow(head0, cmap="viridis", aspect="auto", origin="lower")
    axes[0].set_title("MODFLOW head field (steady-state)")
    axes[0].set_xlabel("Column (m / 8)")
    axes[0].set_ylabel("Row (m / 10)")
    axes[0].annotate("W1", (65, 30), color="w", fontsize=12, weight="bold")
    axes[0].annotate("W2", (35, 70), color="w", fontsize=12, weight="bold")
    plt.colorbar(im0, ax=axes[0], label="Head (m)")

    # Loss curve
    axes[1].plot(history["train_loss"], label="Train")
    axes[1].plot(history["val_loss"], label="Val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE Loss")
    axes[1].set_title("Training loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(OUT / "complex2d_results.png"), dpi=150)
    plt.close()
    print(f"  Saved: {OUT / 'complex2d_surrogate.pt'}")
    print(f"  Saved: {OUT / 'complex2d_results.png'}")

    print("\n" + "=" * 60)
    print("  Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
