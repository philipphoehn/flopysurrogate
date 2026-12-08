# Quickstart

Train a 10×10 groundwater surrogate and run a multi-step prediction in under a minute.

## Prerequisites

```bash
pip install flopy-surrogate
```

You need a working **MODFLOW 6** binary. Set the `MF6_BIN` environment variable or let `find_mf6_binary("linux")` locate it automatically.

## Full working example

```python
import os
import tempfile

import numpy as np

from flopy_surrogate import MLPHeadPredictor, SurrogateSimulator
from flopy_surrogate.env.mf6_env import MF6FileEnv, find_mf6_binary
from flopy_surrogate.utils import set_global_seed

# ─── 0. Reproducibility ───────────────────────────────────────────────
set_global_seed(42)

# ─── 1. Build a 10×10 MODFLOW 6 model ────────────────────────────────
env = MF6FileEnv(
    nrow=10,
    ncol=10,
    delr=100.0,
    delc=100.0,
    top=10.0,
    botm=[0.0],
    hk_median=1.0,
    hk_sigma=0.0,        # homogeneous media
    strt=5.0,
    chd_left_head=5.0,
    chd_right_head=3.0,
    wells={"1,1": -0.1},
    mf6_binary=os.environ.get("MF6_BIN", find_mf6_binary("linux")),
    workdir=tempfile.mkdtemp(prefix="quickstart_"),
)
env.build(force=True)
env.solve()

# ─── 2. Generate training data ────────────────────────────────────────
# Sweep the pumping rate to create input→output pairs
X, Y = env.generate_dataset(
    param_ranges={"well_1,1": (-0.3, -0.05)},
    n_samples=200,
    seed=42,
)
print(f"Dataset shape: X={X.shape}, Y={Y.shape}")
# X: (200, 1)   – one pumping-rate parameter
# Y: (200, 100) – 10×10 head field

# ─── 3. Train the surrogate ───────────────────────────────────────────
# param → head mapping (for data generation)
param_model = MLPHeadPredictor(in_dim=X.shape[1], out_dim=Y.shape[1], hidden_dims=(100, 100))
sim_param = SurrogateSimulator(model=param_model, env=env, rebase_every=10)
hist = sim_param.train(X, Y, epochs=50, batch_size=32, lr=1e-3, patience=10)
print(f"Final train loss: {hist['train_loss'][-1]:.6f}")

# state → state model (for sequential simulation)
state_model = MLPHeadPredictor(in_dim=Y.shape[1], out_dim=Y.shape[1], hidden_dims=(100, 100))
sim_state = SurrogateSimulator(model=state_model, env=env, rebase_every=10)

# ─── 4. Run a surrogate trajectory ───────────────────────────────────
# Use a head field from the dataset as initial state
x_init = Y[0]  # shape (100,)
trajectory = sim_state.run(x_init, total_steps=10)
print(f"Trajectory length: {len(trajectory)}")  # 11 (initial + 10 steps)

# ─── 5. Compare with one real MODFLOW solve ──────────────────────────
env.step(n=1)
gt_heads = env.get_state()
print(f"Surrogate mean head: {np.mean(trajectory[-1]):.4f}")
print(f"MODFLOW   mean head: {np.mean(gt_heads):.4f}")
```

## What just happened?

| Step | Action | Time |
|---|---|---|
| 1 | Build & solve a 10×10 MODFLOW 6 model | ~1 s |
| 2 | Generate 200 parameter→head pairs | ~5 s |
| 3 | Train MLP surrogate (50 epochs) | ~10 s |
| 4 | Run 10-step surrogate trajectory | < 1 s |
| 5 | One MODFLOW rebase for comparison | ~1 s |

The surrogate replaces every *k*-th step with a real MODFLOW solve, keeping the trajectory grounded while saving compute on the remaining steps.

## Next steps

- Choose the right architecture → [Architectures](architectures.md)
- Use uncertainty-based rebasing → [Adaptive Rebase](adaptive_rebase.md)
- Browse the full API → [API Reference](../api.md)
