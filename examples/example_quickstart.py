#!/usr/bin/env python3
"""Quick-start example: train and run a surrogate on a small MODFLOW model.

This example builds a minimal 2-D MODFLOW model with one pumping well,
generates training data by sweeping the pumping rate, trains an MLP
surrogate, and runs a 50-step simulation with rebasing every 10 steps.

Usage
-----
    python examples/example_quickstart.py
"""

from __future__ import annotations

import logging
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from flopy import Modflow, discharge, output
from flopy.discretization import structured_grid
from flopy_surrogate import MLPHeadPredictor, SurrogateSimulator
from flopy_surrogate.env import FloPyGroundwaterEnv

# ------------------------------------------------------------------ #
# 1. Build a small MODFLOW model
# ------------------------------------------------------------------ #
NROW, NCOL, NLAY, NPER = 10, 10, 1, 1

dis = structured_grid(1, NROW, NCOL, delr=10.0, delc=10.0)

mf = Modflow(modelname="demo", exeName="mf2d")
mf.add-dis(**dis)
mf.add-lpf(hf=1e-3, vf=1e-3, ss=1e-5)
mf.add-ich(h=1.0)
mf.add-pcgmf(iterpack=50)

# one pumping well in the centre
wel = discharge.Wel(mf, stress_period_data={0: {0: (-2.0,)}})
mf.addpackage(wel)

mf.write_input()
mf.run_model()
print(f"MODFLOW solved.  Heads range: {mf.head.array.min():.3f} – {mf.head.array.max():.3f}")

# ------------------------------------------------------------------ #
# 2. Wrap in FloPyGroundwaterEnv
# ------------------------------------------------------------------ #
env = FloPyGroundwaterEnv(model=mf, nsteps_per_rebase=1)

# ------------------------------------------------------------------ #
# 3. Generate training data by sweeping pumping rate
# ------------------------------------------------------------------ #
print("\nGenerating 200 training samples …")
X, Y = env.generate_dataset(
    param_ranges={"Q_well": (-5.0, -0.5)},
    n_samples=200,
    seed=42,
)
print(f"X shape {X.shape},  Y shape {Y.shape}")

# ------------------------------------------------------------------ #
# 4. Create & train surrogate
# ------------------------------------------------------------------ #
model = MLPHeadPredictor(
    in_dim=X.shape[1],
    out_dim=Y.shape[1],
    hidden_dims=(128, 256, 512),
)

sim = SurrogateSimulator(model=model, env=env, rebase_every=10)
hist = sim.train(X, Y, epochs=80, batch_size=32, lr=1e-3, patience=10)
print(f"Final train loss: {hist['train_loss'][-1]:.6f}")

# ------------------------------------------------------------------ #
# 5. Run 50-step simulation with rebasing every 10 steps
# ------------------------------------------------------------------ #
x_init = Y[0]  # use first sample as initial condition
trajectory = sim.run(x_init, total_steps=50)
print(f"\nTrajectory length: {len(trajectory)}  (50 steps + initial)")

# ------------------------------------------------------------------ #
# 6. Quick visual check
# ------------------------------------------------------------------ #
from flopy_surrogate.utils import plot_head_comparison

plot_head_comparison(
    heads_surrogate=trajectory[-1],
    heads_truth=Y[0],
    nrow=NROW,
    ncol=NCOL,
    title="Step 50: Surrogate vs initial MODFLOW",
    save_path="example_result.png",
)
print("\n✅ Quick-start example complete.")
