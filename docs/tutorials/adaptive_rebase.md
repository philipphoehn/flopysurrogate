# Adaptive Rebase

Instead of rebasing every *k* steps, the **AdaptiveRebaseSimulator** decides *when* to rebase based on predicted uncertainty. This saves MODFLOW calls when the surrogate is confident and triggers a rebase when predictions start to drift.

## Concept

```
Step 1..N:
  ┌────────────────────────────────────────────────────────┐
  │  1. Surrogate predicts next head field                  │
  │  2. Estimate uncertainty (ensemble variance or MC noise)│
  │  3. If uncertainty > threshold OR max_interval reached: │
  │       → call MODFLOW, reset state to ground truth       │
  │     Else:                                               │
  │       → continue with surrogate prediction              │
  └────────────────────────────────────────────────────────┘
```

Two uncertainty estimation strategies are supported:

| Strategy | When used | Cost |
|---|---|---|
| **Ensemble variance** | Model exposes `predict_with_uncertainty()` (e.g. `EnsembleSurrogate`) | Free – uses existing ensemble outputs |
| **Perturbed-input sampling (MC)** | Any `BaseSurrogateModel` | *n_samples_for_uncertainty* extra forward passes per step |

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `0.5` | Variance threshold (mean std of outputs). Rebase when exceeded. |
| `max_rebase_interval` | `50` | Hard upper bound on steps between consecutive rebases. |
| `n_samples_for_uncertainty` | `3` | Number of perturbed forward passes for MC uncertainty (fallback). |

## Full working example

```python
import os
import tempfile

import numpy as np
import torch

from flopy_surrogate import MLPHeadPredictor, SurrogateSimulator, AdaptiveRebaseSimulator
from flopy_surrogate.env.mf6_env import MF6FileEnv, find_mf6_binary
from flopy_surrogate.utils import set_global_seed

set_global_seed(42)

# ─── 1. Build environment (same as quickstart) ──────────────────────
env = MF6FileEnv(
    nrow=10, ncol=10, delr=100.0, delc=100.0,
    top=10.0, botm=[0.0],
    hk_median=1.0, hk_sigma=0.0, strt=5.0,
    chd_left_head=5.0, chd_right_head=3.0,
    wells={"1,1": -0.1},
    mf6_binary=os.environ.get("MF6_BIN", find_mf6_binary("linux")),
    workdir=tempfile.mkdtemp(prefix="adaptive_"),
)
env.build(force=True)
env.solve()

# ─── 2. Generate & train ────────────────────────────────────────────
X, Y = env.generate_dataset(
    param_ranges={"well_1,1": (-0.3, -0.05)},
    n_samples=200, seed=42,
)

model = MLPHeadPredictor(in_dim=Y.shape[1], out_dim=Y.shape[1], hidden_dims=(100, 100))
sim = SurrogateSimulator(model=model, env=env, rebase_every=10)
sim.train(X, Y, epochs=50, batch_size=32, lr=1e-3)

# ─── 3. Run with adaptive rebase ────────────────────────────────────
adaptive_sim = AdaptiveRebaseSimulator(
    model=model,
    env=env,
    threshold=0.3,            # rebase when mean std > 0.3
    max_rebase_interval=20,   # but no more than 20 steps between rebases
    n_samples_for_uncertainty=3,
)

x_init = torch.from_numpy(Y[0]).float()  # (100,)
trajectory = adaptive_sim.run(x_init, total_steps=50)

# ─── 4. Inspect rebase history ─────────────────────────────────────
print(f"Total steps:       {len(trajectory)}")
print(f"Total rebases:     {adaptive_sim.total_rebases}")
print(f"Rebase log:        {adaptive_sim.rebase_log[:5]}...")
# Each entry: (step, uncertainty_estimate, was_rebased)
```

## Tuning the threshold

- **Lower threshold** (e.g. `0.1`): more conservative, more MODFLOW calls, tighter accuracy.
- **Higher threshold** (e.g. `1.0`): fewer MODFLOW calls, faster but riskier drift.

A good starting point is to run the simulator with a low threshold on a validation case, inspect the uncertainty trajectory, and set the threshold to the 75th–90th percentile of observed values.

## Using with an ensemble

For the cheapest uncertainty estimates, wrap your model in `EnsembleSurrogate`:

```python
from flopy_surrogate import EnsembleSurrogate

ensemble = EnsembleSurrogate(
    model_cls=MLPHeadPredictor,
    in_dim=100,
    out_dim=100,
    n_models=5,
    hidden_dims=(128, 128),
)

adaptive_sim = AdaptiveRebaseSimulator(
    model=ensemble,
    env=env,
    threshold=0.2,
    max_rebase_interval=30,
)
```

The ensemble's native `predict_with_uncertainty()` is used directly, so no extra forward passes are needed for the uncertainty estimate.

## Comparison: fixed vs adaptive

| Metric | Fixed rebase (k=10) | Adaptive (threshold=0.3, max=20) |
|---|---|---|
| MODFLOW calls in 50 steps | 5 | Typically 2–4 |
| Max gap between rebases | 10 steps | 20 steps (hard cap) |
| Behaviour | Uniform | Responds to model confidence |

## Relationship to state injection

Rebasing and state injection are **different operations acting in opposite
directions**, and conflating them produces the wrong design.

| | Rebase (this page) | State injection |
|---|---|---|
| Direction | surrogate ← truth | solver ← external state |
| Object moved | the PyTorch state tensor | the MODFLOW initial condition |
| Purpose | correct accumulated drift | seed the solver from a chosen state |
| Touches MODFLOW state? | no | yes, via `IC6` |

`AdaptiveRebaseSimulator` replaces its state tensor with what the environment
returned. MODFLOW is never told anything about that tensor; it keeps solving its
own trajectory from period 1 on every call.

Injection only has physical meaning for a **genuinely transient model** — one
that writes a MODFLOW 6 `STO` package. The measured evidence, the absence of any
restart mechanism in MODFLOW 6 6.8.2, and the prerequisites this imposes on
`MF6FileEnv` are documented in
[Transient Models and State Injection](../transient_state_injection.md).
