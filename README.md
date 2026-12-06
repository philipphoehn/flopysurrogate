# FloPySurrogate

> **Fast surrogate simulators for MODFLOW-based groundwater models with error-rebasing.**
> Train a lightweight neural-network surrogate that predicts hydraulic-head fields over *N* time steps, then **rebases** against the real MODFLOW solution every *k* steps to prevent error drift.

[![PyPI](https://img.shields.io/badge/pypi-flopy_surrogate-blue.svg)](https://pypi.org/project/flopy-surrogate/)
[![Tests](https://img.shields.io/badge/tests-85%20passed-brightgreen.svg)](https://github.com/philipphoehn/flopysurrogate/actions)
[![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)](https://codecov.io/gh/philipphoehn/flopysurrogate)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

---

FloPySurrogate lets you train a lightweight neural-network surrogate that predicts
hydraulic-head fields over *N* time steps, then **rebases** against the real
MODFLOW solution every *k* steps to prevent error drift. You define the
surrogate architecture, the rebase interval, and the data pipeline – all in a
few lines of Python.

Built on the [2020 FloPyArcade / FloPySurrogate experiments](https://github.com/philipphoehn/FloPySurrogate)
by Philipp Hoehn, modernised to **PyTorch 2**, a clean package layout, and an
extensible model interface so you can plug in any architecture (MLP, CNN, U-Net,
graph network, …).

---

## Why?

| Problem | FloPySurrogate solution |
|---|---|
| MODFLOW is slow for large / long simulations | Surrogate predicts *N* steps in milliseconds |
| Surrogates drift over long horizons | **Rebase** against ground truth every *k* steps |
| Every model is different | User-supplied `nn.Module` + `FloPyGroundwaterEnv` |
| Old code was monolithic, Keras 2, 2020-era | Clean PyTorch 2 package, typed, tested |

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
- **Architecture** – any `torch.nn.Module` subclass.
- **Rebase interval** `k` – smaller = more accurate, slower; larger = faster, more drift.
- **Data pipeline** – sweep parameters, time-varying stresses, multi-layer, …

---

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python ≥ 3.10, PyTorch ≥ 2.0, flopy ≥ 3.3.6.

---

## Quick start

```python
import numpy as np
from flopy_surrogate import SurrogateSimulator, MLPHeadPredictor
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

# 4. Train a surrogate
model = MLPHeadPredictor(in_dim=X.shape[1], out_dim=Y.shape[1],
                          hidden_dims=(256, 512, 1024))
sim = SurrogateSimulator(model=model, env=env, rebase_every=10)
sim.train(X, Y, epochs=100, batch_size=128)

# 5. Run 200 steps with rebase every 10
trajectory = sim.run(X[0], total_steps=200)

# 6. Save / load
sim.save("my_surrogate.pt")
```

---

## Package layout

```
src/flopy_surrogate/
├── __init__.py              # public API
├── core/
│   ├── surrogate.py         # SurrogateSimulator (train / run / rebase)
│   └── dataset.py           # SurrogateDataset (numpy → torch)
├── models/
│   ├── base.py              # BaseSurrogateModel (ABC)
│   └── mlp.py               # MLPHeadPredictor (default)
├── env/
│   └── flopy_env.py         # FloPyGroundwaterEnv (MODFLOW wrapper)
├── train/
│   └── trainer.py           # Trainer (Adam, early-stop, LR schedule)
└── utils/
    └── plotting.py          # plot_head_comparison()

tests/
examples/
```

---

## Extending with your own architecture

```python
import torch.nn as nn
from flopy_surrogate import BaseSurrogateModel

class UNetHeadPredictor(BaseSurrogateModel):
    def __init__(self, in_dim, out_dim, nrow=100, ncol=100):
        super().__init__(in_dim, out_dim)
        self.nrow, self.ncol = nrow, ncol
        # … your UNet layers …

    def forward(self, x):
        # reshape (B, in_dim) → (B, 1, nrow, ncol), run UNet, flatten
        ...
```

Any `nn.Module` subclass works as long as it maps
`(B, in_dim) → (B, out_dim)`.

---

## Roadmap

- [x] Core package + MLP surrogate
- [x] Rebase mechanism
- [x] Quick-start example with MODFLOW
- [ ] CNN / U-Net surrogate for 2-D and 3-D head fields
- [ ] Time-series surrogate (LSTM / Transformer) for multi-step prediction
- [ ] Hyperparameter search (Optuna / KerasTuner)
- [ ] Ensemble surrogates with uncertainty quantification
- [ ] FloPy 3.9 / MODFLOW 6 support
- [ ] CLI: `flopy-surrogate train / run / compare`
- [ ] Benchmarks and accuracy-vs-speed plots

---

## License

GNU GPL v3 or later — see [LICENSE](LICENSE). © Philipp Hoehn

SPDX: `GPL-3.0-or-later`
