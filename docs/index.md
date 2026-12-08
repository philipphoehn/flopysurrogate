# FloPySurrogate

**Fast surrogate simulators for MODFLOW-based groundwater models with error-rebasing.**

Train a lightweight neural-network surrogate that predicts hydraulic-head fields over *N* time steps, then **rebase** against the real MODFLOW solution every *k* steps (or adaptively) to prevent error drift.

---

## Key Features

| Feature | Description |
|---|---|
| **6 built-in architectures** | MLP, Residual MLP, CNN, U-Net, FNO, FNO-3D |
| **Auto-selection** | `select_surrogate()` picks the best model for your grid size |
| **Adaptive rebase** | Uncertainty-triggered rebasing via `AdaptiveRebaseSimulator` |
| **Ensemble support** | Quantify prediction uncertainty with `EnsembleSurrogate` |
| **Time-series models** | `LSTMSurrogate` for sequential head prediction |
| **PyTorch 2 native** | Clean `nn.Module` interface, GPU-ready |

---

## Quick Start

```python
import numpy as np
from flopy_surrogate import SurrogateSimulator, select_surrogate
from flopy_surrogate.env import FloPyGroundwaterEnv

# 1. Build your flopy model (see examples/example_quickstart.py)
# 2. Wrap it
env = FloPyGroundwaterEnv(model=mf, nsteps_per_rebase=1)

# 3. Generate training data by sweeping pumping rates
X, Y = env.generate_dataset(
    {"Q_well": (-5.0, -0.5)},
    n_samples=500,
    seed=42,
)

# 4. Auto-select the best architecture for your grid
model = select_surrogate(nrow=10, ncol=10, n_params=1)

# 5. Train
sim = SurrogateSimulator(model=model, env=env, rebase_every=10)
sim.train(X, Y, epochs=100, batch_size=128)

# 6. Run a trajectory with periodic rebasing
trajectory = sim.run(x_init=X[0], total_steps=200)
```

---

## Installation

```bash
pip install flopy-surrogate
```

Requires **Python >= 3.10**, **PyTorch >= 2.0**, **flopy >= 3.3.6**.

For development:

```bash
pip install -e ".[dev]"
```

For documentation building:

```bash
pip install -e ".[docs]"
```

---

## Concept

```
┌──────────────┐   rebase_every=k steps    ┌──────────────┐
│  Surrogate   │ ─────────────────────────► │  MODFLOW     │
│  (PyTorch)   │  fast, approximate heads  │  ground truth │
└──────┬───────┘                           └──────┬───────┘
       │  reset state ◄────────────────────────────┘
       ▼
   continue →
```

1. **Train** a surrogate `f(state) → next_state` on pairs of input parameters and MODFLOW-solved head fields.
2. **Run** the surrogate for *k* steps, then call MODFLOW and **reset** the surrogate state to ground-truth heads.
3. Repeat until the simulation horizon is reached.

---

## Project Structure

```
flopy_surrogate/
├── core/          # SurrogateSimulator, AdaptiveRebaseSimulator, select_surrogate
├── models/        # MLP, ResidualMLP, CNN, UNet, FNO, FNO3D, LSTM
├── env/           # FloPyGroundwaterEnv, MF6FileEnv
├── train/         # Trainer (Adam, early stopping, checkpointing)
├── utils/         # Seeding, plotting helpers
└── cli.py         # flopy-surrogate command-line entry point
```
