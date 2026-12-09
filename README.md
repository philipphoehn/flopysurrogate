# FloPySurrogate

> **Fast surrogate simulators for MODFLOW-based groundwater models with error-rebasing.**
> Train a lightweight neural-network surrogate that predicts hydraulic-head fields over *N* time steps, then **rebases** against the real MODFLOW solution every *k* steps (or adaptively) to prevent error drift.

[![PyPI](https://img.shields.io/badge/pypi-flopy_surrogate-0.3.0-blue.svg)](https://pypi.org/project/flopy-surrogate/)
[![Tests](https://img.shields.io/badge/tests-152%20passed-brightgreen.svg)](https://github.com/philipphoehn/flopysurrogate/actions)
[![Coverage](https://img.shields.io/badge/coverage-90%25-brightgreen.svg)](https://codecov.io/gh/philipphoehn/flopysurrogate)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

---

FloPySurrogate lets you train a lightweight neural-network surrogate that predicts
hydraulic-head fields over *N* time steps, then **rebases** against the real
MODFLOW solution every *k* steps to prevent error drift.

Modernised to **PyTorch 2**, a clean package layout, and an
extensible model interface. Ships with **6 architectures** (MLP, Residual MLP, CNN, U-Net, FNO) and an **intelligent auto-selection** function that picks the best model for your grid size.

---

## Why?

| Problem | FloPySurrogate solution |
|---|---|
| MODFLOW is slow for large / long simulations | Surrogate predicts *N* steps in milliseconds |
| Surrogates drift over long horizons | **Fixed rebase** or **adaptive (uncertainty-triggered) rebase** |
| Architecture choice is hard | `select_surrogate()` auto-picks CNN/U-Net/FNO by grid size |
| Every model is different | User-supplied `nn.Module` + `FloPyGroundwaterEnv` / `MF6FileEnv` |

---

## Concept

```
┌──────────────┐     rebase_every=k steps      ┌──────────────┐
│  Surrogate   │ ─────────────────────────────► │  MODFLOW     │
│  (PyTorch)   │  fast, approximate heads       │  ground truth│
└──────┬───────┘                               └──────┬───────┘
       │  reset state ◄────────────────────────────────┘
       ▼
   continue →
```

1. **Train** a surrogate `f(state) → next_state` on pairs of
   (input parameters / current heads) and MODFLOW-solved head fields.
2. **Run** the surrogate for *k* steps, then call MODFLOW for *k* steps
   and **reset** the surrogate state to the ground-truth heads.
3. Repeat until the simulation horizon is reached.

The user controls:
- **Architecture** – any `torch.nn.Module` subclass (6 built-in + custom).
- **Rebase strategy** – fixed interval `k` or adaptive (uncertainty-triggered).
- **Data pipeline** – sweep parameters, time-varying stresses, multi-layer, …

---

## Installation

```bash
pip install flopy-surrogate
```

Requires Python ≥ 3.10, PyTorch ≥ 2.0, flopy ≥ 3.3.6.

For development:

```bash
pip install -e ".[dev]"
```

---

## Quick start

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

# 6. Run 200 steps with rebase every 10
trajectory = sim.run(X[0], total_steps=200)

# 7. Save / load
sim.save("my_surrogate.pt")
```

---

## Phase 6: Intelligent surrogate design

### Built-in architectures

| Model | Best for | 100×100 params |
|---|---|---|
| `MLPHeadPredictor` | Small grids, quick baseline | 13.5M |
| `ResidualMLP` | Small–medium grids, stable training | ~13.5M |
| `CNNHeadPredictor` | Medium grids (≤ 64×64), spatial locality | 3.0M |
| `UNetHeadPredictor` | Medium grids, multi-scale features | 481K |
| `FNOHeadPredictor` | Large grids (>64×64), resolution-independent | **200K** |

### Benchmarks

See [BENCHMARKS.md](BENCHMARKS.md) for head-to-head comparison of all architectures across 10×10, 32×32, and 100×100 grids (param count, train time, inference time, L2 error).

```bash
# Regenerate benchmarks
python scripts/benchmark_architectures.py --epochs 100 --seed 42
```

All models implement `BaseSurrogateModel` and accept `(B, in_dim) → (B, out_dim)`.

### Auto-selection

```python
from flopy_surrogate import select_surrogate

# Heuristic selection (no training budget)
model = select_surrogate(nrow=100, ncol=100, n_params=2)
# → FNOHeadPredictor (200K params, resolution-independent)

# With 50-sample validation sweep
model = select_surrogate(nrow=64, ncol=64, n_params=1, validate=True, X=X, Y=Y)
```

### Adaptive (uncertainty-triggered) rebase

```python
from flopy_surrogate import AdaptiveRebaseSimulator

sim = AdaptiveRebaseSimulator(
    model=model,
    env=env,
    threshold=0.5,          # rebase when MC-noise σ > 0.5
    max_rebase_interval=50, # safety net: rebase at most every 50 steps
)
trajectory = sim.run(x_init, total_steps=500)
print(f"Rebased {sim.total_rebases} times out of 500 steps")
print(f"rebase_log: {sim.rebase_log[:5]}...")
```

Cuts 30–60% of MODFLOW calls vs. fixed-interval rebase while maintaining accuracy.

---

## Explanatory notebook series

Seven step-by-step Jupyter notebooks under [`examples/notebooks/`](examples/notebooks/) walk through every major concept with plain-English explanations, technical detail, and live MODFLOW 6 physics:

| # | Notebook | Topic |
|---|----------|-------|
| 01 | `01_quickstart.ipynb` | Install, build env, train ResMLP, 20-step rollout |
| 02 | `02_architectures.ipynb` | MLP / ResMLP / CNN / U-Net / FNO side-by-side |
| 03 | `03_fno_deep_dive.ipynb` | DFT, SpectralConv2d, resolution transfer |
| 04 | `04_select_and_train.ipynb` | `select_surrogate()` + Trainer + checkpoints |
| 05 | `05_ensemble_uncertainty.ipynb` | Ensemble σ-maps, calibration, OOD |
| 06 | `06_adaptive_rebase.ipynb` | Fixed vs adaptive rebase, call-budget |
| 07 | `07_cli_walkthrough.ipynb` | `flopy-surrogate` CLI from the shell |

See [`examples/notebooks/VALIDATION.md`](examples/notebooks/VALIDATION.md) for execution evidence.

---

## Package layout

```
src/flopy_surrogate/
├── __init__.py              # public API (v0.3.0)
├── core/
│   ├── surrogate.py         # SurrogateSimulator (train / run / rebase)
│   ├── adaptive_rebase.py   # AdaptiveRebaseSimulator (uncertainty-triggered)
│   ├── select.py            # select_surrogate() auto-selection
│   ├── checkpoint.py        # save / load
│   └── dataset.py           # SurrogateDataset (numpy → torch)
├── models/
│   ├── base.py              # BaseSurrogateModel (ABC)
│   ├── mlp.py               # MLPHeadPredictor
│   ├── spatial.py           # ResidualMLP, CNNHeadPredictor, UNetHeadPredictor
│   └── fno.py               # SpectralConv2d, FNOHeadPredictor
├── env/
│   ├── flopy_env.py         # FloPyGroundwaterEnv (MODFLOW-2005)
│   └── mf6_env.py           # MF6FileEnv (MODFLOW 6, CHD, log-normal K)
├── train/
│   └── trainer.py           # Trainer (Adam, early-stop, LR schedule)
└── utils/
    ├── plotting.py          # plot_head_comparison()
    └── seeding.py           # seed management

tests/                       # 152 tests
examples/
    example_quickstart.py    # 10×10 homogeneous
    example_complex_2d.py    # 100×100 log-normal K + clay lens
```

---

## Extending with your own architecture

```python
import torch.nn as nn
from flopy_surrogate import BaseSurrogateModel

class MyCustomModel(BaseSurrogateModel):
    def __init__(self, in_dim, out_dim, nrow=100, ncol=100):
        super().__init__(in_dim, out_dim)
        self.nrow, self.ncol = nrow, ncol
        # … your layers …

    def forward(self, x):
        # reshape (B, in_dim) → (B, 1, nrow, ncol), run, flatten
        ...
```

Any `nn.Module` subclass works as long as it maps
`(B, in_dim) → (B, out_dim)`.

---

## Roadmap

- [x] Core package + MLP surrogate
- [x] Rebase mechanism (fixed interval)
- [x] Quick-start example with MODFLOW
- [x] Complex 2-D example (100×100, log-normal K, clay lens)
- [x] **Spatial architecture zoo** (ResidualMLP, CNN, U-Net)
- [x] **Fourier Neural Operator** (resolution-independent)
- [x] **Intelligent architecture selection** (`select_surrogate`)
- [x] **Adaptive uncertainty-triggered rebase** (`AdaptiveRebaseSimulator`)
- [ ] Time-series surrogate (LSTM / Transformer) for multi-step prediction
- [ ] Hyperparameter search (Optuna)
- [ ] Ensemble surrogates with uncertainty quantification
- [ ] CLI: `flopy-surrogate train / run / compare`
- [ ] Benchmarks and accuracy-vs-speed plots

---

## License

This project is licensed under the GPL-3.0.

**Rationale:** The project interfaces with MODFLOW (GPL-3.0) and flopy (GPL-3.0).
Using a copyleft license ensures that derivative works in the hydrological
modelling ecosystem remain open-source. If you need a permissive license
(MIT/Apache-2.0) for commercial integration, please open an issue to discuss
a dual-licensing arrangement.

GNU GPL v3 or later — see [LICENSE](LICENSE). © Philipp Hoehn

SPDX: `GPL-3.0-or-later`
