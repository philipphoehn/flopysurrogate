# FloPySurrogate

**Neural-network surrogates for MODFLOW groundwater models, with error rebasing that stops drift.**

[![PyPI](https://img.shields.io/pypi/v/flopy-surrogate.svg)](https://pypi.org/project/flopy-surrogate/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://docs.astral.sh/ruff/)
[![Tests](https://img.shields.io/badge/tests-1259%20passed-brightgreen.svg)](#testing)
[![Coverage](https://img.shields.io/badge/coverage-99.98%25%20statements-brightgreen.svg)](#testing)

Train a compact surrogate that maps groundwater parameters and the current head field to the next head field, then **rebase it against the real MODFLOW solution** every *k* steps — or adaptively, when the surrogate's own uncertainty crosses a threshold. The result is a simulator that stays fast over long horizons without accumulating unbounded error.

**Contents**

- [Why use it](#why-use-it)
- [Core idea: rebasing](#core-idea-rebasing)
- [Features](#features)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [CLI](#cli)
- [Architecture zoo](#architecture-zoo)
- [Model selection](#model-selection)
- [Rebase strategies](#rebase-strategies)
- [Ensembles and uncertainty](#ensembles-and-uncertainty)
- [Time-series (LSTM) surrogate](#time-series-lstm-surrogate)
- [Benchmarks](#benchmarks)
- [Configuration reference](#configuration-reference)
- [Project layout](#project-layout)
- [Examples and notebooks](#examples-and-notebooks)
- [Testing](#testing)
- [Extending](#extending)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

---

## Why use it

| Problem | What FloPySurrogate does |
|---|---|
| MODFLOW is expensive for large grids, long horizons, or many realisations | A trained surrogate predicts a head field in milliseconds instead of solving the flow equation |
| Pure surrogates drift over long rollouts | **Fixed** or **adaptive** rebasing resets the surrogate state from the real MODFLOW solution |
| Choosing an architecture is guesswork | `select_surrogate()` picks MLP / ResMLP / CNN / U-Net / FNO from grid size, parameter count and optional budget |
| Every study site is different | Bring your own `torch.nn.Module`; the environment wrappers cover MODFLOW-2005 (via flopy) and MODFLOW 6 file I/O |
| Single predictions hide risk | `EnsembleSurrogate` produces mean/variance maps for calibration and out-of-distribution screening |

**Intended audience:** hydrogeologists and simulation engineers who need fast forward models (optimisation, uncertainty quantification, Monte Carlo realisations), and ML engineers extending operator-style architectures for PDE surrogates.

## Core idea: rebasing

A surrogate alone is an autonomous dynamical system, so its trajectory eventually leaves the training manifold. Rebasing pins it back to physics at a controlled cost:

```mermaid
flowchart LR
    A[initial state<br/>x_init] --> B[Surrogate<br/>k fast steps]
    B --> C{rebase?}
    C -- fixed interval k --> D[MODFLOW<br/>ground truth]
    C -- uncertainty > threshold --> D
    C -- never --> E[free rollout<br/>error accumulates]
    D --> F[surrogate state reset] --> B
```

Two knobs control the trade-off:

- **How often** — `rebase_every=k` (fixed) or `threshold` (adaptive, uncertainty-triggered).
- **What the model is** — any module implementing the `(B, in_dim) → (B, out_dim)` contract.

## Features

| Capability | API | Notes |
|---|---|---|
| Head-field surrogate | `SurrogateSimulator` | `train()` with Adam + early stopping + LR schedule; `run()` with periodic rebasing |
| Uncertainty-triggered rebasing | `AdaptiveRebaseSimulator` | Monte-Carlo dropout style σ estimate over `n_samples_for_uncertainty`; hard cap via `max_rebase_interval` |
| Automatic architecture choice | `select_surrogate()` | Decision table by cell count; optional `budget_params` fallback; `validate=True` runs an empirical sweep |
| Spatial + spectral models | `ResidualMLP`, `CNNHeadPredictor`, `UNetHeadPredictor`, `FNOHeadPredictor` | FNO is resolution-independent (Fourier spectral convolution) |
| 3-D and temporal models | `FNO3DHeadPredictor`, `LSTMSurrogate` | FNO3D for layered volumes; LSTM for sequence-to-sequence horizons |
| Deep ensembles | `EnsembleSurrogate` | Mean and per-cell variance across members |
| MODFLOW connectivity | `FloPyGroundwaterEnv`, `MF6FileEnv` | MODFLOW-2005 through flopy; MODFLOW 6 by writing/reading package files directly |
| Parameter sweeps | `env.generate_dataset()` | Ranges per key, parallel workers, optional period selection |
| Reproducibility | `set_global_seed()` | Seeds Python/NumPy/torch RNGs; optional cuDNN determinism |
| Diagnostics | `plot_head_comparison()`, `flopy_surrogate.jupyter` | Plotting helper plus notebook widgets |
| Checkpointing | `save` / `load_checkpoint` | Versioned state dicts |

## Architecture

The package is a thin set of layers over `torch` and `flopy`, with no hidden global state:

```mermaid
flowchart TD
    subgraph env [Environment layer]
        FE[FloPyGroundwaterEnv<br/>MODFLOW-2005 via flopy]
        MF[MF6FileEnv<br/>writes mfsim/gwf packages]
    end
    subgraph core [Core layer]
        SS[SurrogateSimulator<br/>train / run / rebase]
        AR[AdaptiveRebaseSimulator]
        TS[TimeSeriesSimulator]
        ES[EnsembleSurrogate]
        SEL[select_surrogate]
        DSs[SurrogateDataset]
        CK[checkpoint save/load]
    end
    subgraph models [Model layer]
        BM[BaseSurrogateModel ABC]
        ML[MLP / ResidualMLP]
        SP[CNN / U-Net]
        FN[FNO2D / FNO3D]
        LS[LSTMSurrogate]
        REG[registry<br/>register_arch/get_arch/list_archs]
    end
    FE --> SS
    MF --> SS
    FE --> TS
    SEL --> BM
    REG --> BM
    BM --> ML
    BM --> SP
    BM --> FN
    BM --> LS
    SS --> DSs
    SS --> CK
    AR --> SS
    TS --> LS
    ES --> BM
```

**Key design decisions**

- **Models are plain `torch.nn.Module`s.** The only contract is `(B, in_dim) → (B, out_dim)`. Nothing else is required, so any PyTorch model drops in.
- **Environments are duck-typed.** The simulators call `get_state()`, `set_state()`, `step()` and `generate_dataset()`; anything with that surface works, which is why the test suite can use lightweight mocks.
- **Selection is a decision table, not a search.** `select_surrogate()` maps grid cell count to an architecture (≤400 → `ResidualMLP`, ≤4096 → `CNNHeadPredictor`, larger → `FNOHeadPredictor`), with `budget_params` narrowing to smaller configurations and `ValueError` if nothing fits.
- **State is normalised to `np.float32` arrays.** Rebase assignments coerce whatever the environment returns, so numpy-based and torch-based environments both work.

## Requirements

| Item | Requirement | Evidence |
|---|---|---|
| Python | ≥ 3.10 (CI matrix: 3.10, 3.11, 3.12, 3.13) | `pyproject.toml` `requires-python` |
| Core dependencies | `numpy>=1.24`, `torch>=2.0`, `flopy>=3.3.6`, `matplotlib>=3.7` | `pyproject.toml` `dependencies` |
| MODFLOW executable | only for real MODFLOW runs | `find_mf2005_binary()` / `find_mf6_binary()` |
| GPU | optional | models run on CPU; `SurrogateSimulator` selects CUDA automatically |

## Installation

```bash
# Released package from PyPI
pip install flopy-surrogate

# From a checkout, with development tooling (pytest, ruff, mypy, pytest-cov)
git clone https://github.com/philipphoehn/flopysurrogate.git
cd flopysurrogate
pip install -e ".[dev]"

# Documentation build tooling
pip install -e ".[docs]"
```

Verify the installation:

```bash
flopy-surrogate info
```

This prints a JSON summary of the version, interpreter, torch build, CUDA availability, and every registered architecture and simulator (`src/flopy_surrogate/cli.py`). Example output from this environment:

```json
{
  "version": "0.5.1",
  "python": "3.13.14",
  "torch": "2.15.0+cu132",
  "cuda_available": false,
  "architectures": ["MLPHeadPredictor", "ResidualMLP", "CNNHeadPredictor",
                    "UNetHeadPredictor", "FNOHeadPredictor", "EnsembleSurrogate"]
}
```

## Quick start

The snippets below use the real signatures from `src/flopy_surrogate`.

```python
import numpy as np
from flopy_surrogate import SurrogateSimulator, select_surrogate
from flopy_surrogate.env import FloPyGroundwaterEnv

# 1. Build a MODFLOW model with flopy (see examples/example_quickstart.py), then wrap it
env = FloPyGroundwaterEnv(model=mf, nsteps_per_rebase=1)

# 2. Sweep parameters and collect (params, head-field) training pairs
X, Y = env.generate_dataset(
    {"Q_well": (-5.0, -0.5)},
    n_samples=500,
    seed=42,
)

# 3. Pick an architecture for the grid
model = select_surrogate(nrow=10, ncol=10, n_params=1)

# 4. Train
sim = SurrogateSimulator(model=model, env=env, rebase_every=10)
sim.train(X, Y, epochs=100, batch_size=128)

# 5. Roll out 200 steps, rebasing against MODFLOW every 10
trajectory = sim.run(X[0], total_steps=200)

# 6. Save / load
sim.save("my_surrogate.pt")
```

`SurrogateSimulator.train()` also accepts `X_val`/`Y_val`, `lr`, `patience` and `save_path`; `run()` accepts `param_schedule` (time-varying inputs) and `periods` (multi-period transient runs).

**No MODFLOW binary available?** Every example in `examples/` and the test suite exercise the same code paths against the file-based `MF6FileEnv` or in-repo mocks; `MF6FileEnv` writes and solves a real MODFLOW 6 GWF model if `mf6` is on `PATH`.

## CLI

A console script `flopy-surrogate` is installed with the package (`python -m flopy_surrogate` also works).

```bash
flopy-surrogate --help          # top-level: --version, -v/--verbose
flopy-surrogate info            # JSON: version, torch, CUDA, architectures, simulators

# Generate a dataset and train
flopy-surrogate train --grid 100 --arch auto --n-params 2 --n-samples 100 \
    --epochs 50 --lr 1e-3 --batch-size 16 --seed 42 --out model.pt

# Run a trained checkpoint with adaptive or fixed rebasing
flopy-surrogate run --model model.pt --steps 100 --rebase adaptive \
    --threshold 0.5 --max-interval 50 --out trajectory.pt

# Compare the surrogate against MODFLOW
flopy-surrogate compare --model model.pt --steps 50
```

| Subcommand | Options |
|---|---|
| `info` | — |
| `train` | `--grid`, `--arch {mlp,residual,cnn,unet,fno,auto}`, `--n-params`, `--n-samples`, `--epochs`, `--lr`, `--batch-size`, `--seed`, `--data` (reuse a pre-generated dataset), `--out` |
| `run` | `--model` (required), `--steps`, `--rebase {adaptive,fixed}`, `--threshold`, `--max-interval`, `--rebase-every`, `--out` |
| `compare` | `--model` (required), `--steps` |

Defaults: grid `10x10`, 2 input parameters, 100 samples, 50 epochs, `lr=1e-3`, batch 16, seed 42, 100 steps, threshold 0.5, fixed rebase every 10.

## Architecture zoo

| Model | Module | Best for |
|---|---|---|
| `MLPHeadPredictor` | `models/mlp.py` | Small grids, quick baseline |
| `ResidualMLP` | `models/spatial.py` | Small–medium grids, stable training |
| `CNNHeadPredictor` | `models/spatial.py` | Medium grids, spatial locality |
| `UNetHeadPredictor` | `models/spatial.py` | Medium grids, multi-scale features |
| `FNOHeadPredictor` | `models/fno.py` | Large grids, resolution transfer (`SpectralConv2d`) |
| `FNO3DHeadPredictor` | `models/fno3d.py` | Layered 3-D volumes (`SpectralConv3d`) |
| `LSTMSurrogate` | `models/lstm.py` | Temporal horizons from sequences |
| `EnsembleSurrogate` | `core/ensemble.py` | Uncertainty quantification |

Register your own and resolve by name:

Registered names are short keys, resolved with `flopy_surrogate.models`:

```python
from flopy_surrogate.models import list_archs, get_arch, register_arch

list_archs()
# ['cnn', 'fno', 'fno3d', 'lstm', 'mlp', 'residual_mlp', 'unet']
get_arch("residual_mlp")   # -> ResidualMLP
```

![Architecture zoo](examples/notebooks/assets/architecture-zoo.svg)

## Model selection

```python
from flopy_surrogate import select_surrogate

# Heuristic choice from grid size alone
model = select_surrogate(nrow=100, ncol=100, n_params=2)

# Respect a parameter budget; falls back to smaller configs/architectures
model = select_surrogate(nrow=64, ncol=64, n_params=1, budget_params=500_000)

# Empirical sweep instead of the heuristic
model = select_surrogate(nrow=64, ncol=64, n_params=1, validate=True)
```

Full signature: `select_surrogate(nrow, ncol, n_params, n_samples=500, n_timesteps=50, device=None, budget_params=None, validate=False, seed=42, dimension=2, nlayer=1)`.

## Rebase strategies

### Fixed interval

```python
sim = SurrogateSimulator(model=model, env=env, rebase_every=10)
trajectory = sim.run(X[0], total_steps=200)
```

### Adaptive (uncertainty-triggered)

```python
from flopy_surrogate import AdaptiveRebaseSimulator

sim = AdaptiveRebaseSimulator(
    model=model,
    env=env,
    threshold=0.5,                   # rebase when the σ estimate exceeds this
    max_rebase_interval=50,          # safety net
    n_samples_for_uncertainty=3,
)
trajectory = sim.run(x_init, total_steps=500)
print(sim.total_rebases, sim.rebase_log[:5])
```

The simulator rebase decisions are recorded in `rebase_log` and `total_rebases`, so the MODFLOW call budget is measurable rather than assumed.

![Adaptive rebase](examples/notebooks/assets/adaptive-rebase.svg)

## Ensembles and uncertainty

```python
from flopy_surrogate import EnsembleSurrogate, MLPHeadPredictor

ens = EnsembleSurrogate(MLPHeadPredictor, in_dim=101, out_dim=100,
                       n_models=5, base_seed=42)
```

Members are seeded deterministically from `base_seed`; the ensemble forward pass exposes both the mean and the per-cell variance, which notebook `05_ensemble_uncertainty.ipynb` turns into σ maps and OOD screening.

## Time-series (LSTM) surrogate

```python
from flopy_surrogate import TimeSeriesSimulator, LSTMSurrogate

sim = TimeSeriesSimulator(model=LSTMSurrogate(...), env=env, seq_len=10)
```

`TimeSeriesSimulator` predicts a horizon from a sliding window of length `seq_len` and counts its own rebases via `total_rebases`.

## Benchmarks

Measured numbers, not marketing claims. Each benchmark file states its generation date, grid, hardware, and training configuration.

| File | What it measures |
|---|---|
| [BENCHMARKS.md](BENCHMARKS.md) | Synthetic smooth 2-D target; 10×10, 32×32, 100×100 grids; params / train time / inference time / relative L2 |
| [BENCHMARKS_CREDIBLE.md](BENCHMARKS_CREDIBLE.md) | Credibility-focused comparison (`scripts/benchmark_credible.py`) |
| [BENCHMARKS_REAL.md](BENCHMARKS_REAL.md) | Real MODFLOW-equivalent problem: 20×20 grid, fixed K, 3 wells with swept rates, 500 training samples, 100 validation, CPU |

From `BENCHMARKS_REAL.md` (20×20 grid, CPU, seed 42):

| Model | Params | Train (s) | Infer (ms) | L2 val | RMSE val |
|---|---|---|---|---|---|
| `ResidualMLP` | 355,638 | 10.8 | 0.8 | 0.0264 | 3.2058 |
| `CNNHeadPredictor` | 211,120 | 17.3 | 2.0 | 0.0798 | 9.6850 |
| `UNetHeadPredictor` | 189,793 | 29.5 | 22.5 | 0.6245 | 75.8157 |
| `FNOHeadPredictor` | 2,594,353 | 60.9 | 23.6 | 0.0087 | 1.0504 |
| `LSTMSurrogate` | 471,456 | 8.1 | 1.0 | 0.2303 | 27.9564 |

Reproduce with:

```bash
python scripts/benchmark_architectures.py --epochs 100 --seed 42
```

## Configuration reference

Configuration is by environment variable, constructor argument, or checkpoint — there is no config file.

| Variable | Purpose | Default | Read by |
|---|---|---|---|
| `FLOPY_SURROGATE_MF2005` | Explicit path to the MODFLOW-2005 executable | resolved via `PATH` / known locations | `env/flopy_env.py` |
| `FLOPY_SURROGATE_MF6` | Explicit path to the `mf6` executable | resolved via `PATH` / known locations | `env/mf6_env.py` |
| `FLOPY_SURROGATE_CUDA_DETERMINISTIC` | When set, forces `cudnn.deterministic=True`, `benchmark=False` | unset | `utils/seeding.py` |

Notable runtime defaults (all overridable):

| Setting | Default | Where |
|---|---|---|
| `rebase_every` | 10 | `SurrogateSimulator` |
| `threshold`, `max_rebase_interval`, `n_samples_for_uncertainty` | 0.5, 50, 3 | `AdaptiveRebaseSimulator` |
| `lr`, `batch_size`, `epochs`, `patience` | 3e-4, 128, 100, 15 | `SurrogateSimulator.train()` |
| `n_samples`, `seed`, `period`, `n_workers` | 1000, `None`, 0, 1 | `env.generate_dataset()` |
| `n_models`, `base_seed` | 5, 42 | `EnsembleSurrogate` |
| `seq_len` | 10 | `TimeSeriesSimulator` |

## Project layout

```
src/flopy_surrogate/
├── core/
│   ├── surrogate.py         SurrogateSimulator: train / run / periodic rebase
│   ├── adaptive_rebase.py   AdaptiveRebaseSimulator: uncertainty-triggered rebase
│   ├── select.py            select_surrogate(): grid-size decision table
│   ├── ensemble.py           DeepEnsemble, EnsembleSurrogate
│   ├── timeseries.py         TimeSeriesDataset, TimeSeriesSimulator
│   ├── dataset.py            SurrogateDataset (numpy → torch)
│   └── checkpoint.py         save / load_checkpoint with validation
├── models/
│   ├── base.py              BaseSurrogateModel (ABC)
│   ├── mlp.py               MLPHeadPredictor
│   ├── spatial.py           ResidualMLP, CNNHeadPredictor, UNetHeadPredictor
│   ├── fno.py               SpectralConv2d, FNOHeadPredictor
│   ├── fno3d.py             SpectralConv3d, FNO3DHeadPredictor
│   ├── lstm.py              LSTMSurrogate
│   └── registry.py          register_arch / get_arch / list_archs
├── env/
│   ├── flopy_env.py         FloPyGroundwaterEnv (MODFLOW-2005)
│   └── mf6_env.py           MF6FileEnv (MODFLOW 6 package writer/solver)
├── train/
│   ├── trainer.py           Trainer: Adam, early stopping, LR schedule, AMP
│   ├── pinn_loss.py         PINNHeadLoss (mask + well terms)
│   └── ddp.py               distributed-training scaffolding
├── utils/
│   ├── plotting.py          plot_head_comparison()
│   └── seeding.py           set_global_seed()
├── jupyter.py               notebook helpers
├── cli.py                   flopy-surrogate entry point
└── __init__.py              public API (__all__, __version__)

examples/                    example scripts + 7 explanatory notebooks
docs/                        mkdocs site: index, api reference, tutorials
scripts/                     benchmark and profiling scripts, verify_fresh_clone.sh
tests/                        35 test modules, 1259 tests
.github/workflows/            ci.yml, release.yml
```

## Examples and notebooks

| Script | Purpose |
|---|---|
| `examples/example_quickstart.py` | 10×10 homogeneous synthetic-confined case |
| `examples/example_complex_2d.py` | 100×100 log-normal K with a clay lens |
| `examples/example_phase6_adaptive.py` | Adaptive vs fixed rebase |
| `examples/example_2layer_realsite.py` | Two-layer MODFLOW 6, real-inspired site |

Seven explanatory notebooks under [`examples/notebooks/`](examples/notebooks/) walk through each concept with live MODFLOW physics:

| # | Notebook | Topic |
|---|---|---|
| 01 | `01_quickstart.ipynb` | Install, build env, train ResMLP, 20-step rollout |
| 02 | `02_architectures.ipynb` | MLP / ResMLP / CNN / U-Net / FNO side by side |
| 03 | `03_fno_deep_dive.ipynb` | DFT, `SpectralConv2d`, resolution transfer |
| 04 | `04_select_and_train.ipynb` | `select_surrogate()` + Trainer + checkpoints |
| 05 | `05_ensemble_uncertainty.ipynb` | Ensemble σ-maps, calibration, OOD |
| 06 | `06_adaptive_rebase.ipynb` | Fixed vs adaptive rebase, call budget |
| 07 | `07_cli_walkthrough.ipynb` | The `flopy-surrogate` CLI |

Execution evidence lives in [`examples/notebooks/VALIDATION.md`](examples/notebooks/VALIDATION.md). Site documentation (API reference and tutorials) is in [`docs/`](docs/) and can be served with `pip install -e ".[docs]" && mkdocs serve`.

![Surrogate concept](examples/notebooks/assets/surrogate-concept.svg)

## Testing

| Command | What it verifies |
|---|---|
| `pytest -q` | Full suite (1259 tests) with coverage of `src/` |
| `pytest tests/test_cli_e2e.py -q` | End-to-end CLI behaviour |
| `pytest tests/test_fno_scalability.py -q` | FNO scaling (GPU job in CI is manual, self-hosted) |
| `make test` | `ruff check`, `mypy src`, then `pytest tests/ -q` |
| `make build` | `python -m build` → `dist/` |
| `make verify-clone` | `scripts/verify_fresh_clone.sh --mode head`: builds, installs the wheel and runs the suite inside a clean export of the last commit |
| `make release` | Runs `make test`, builds, then installs the wheel in a clean venv and imports it |
| `make publish` | `make release` then `twine upload dist/*` |
| `make clean` | Removes build, cache and coverage artefacts |

CI (`.github/workflows/ci.yml`) runs **lint** (ruff + mypy), **tests** on Python 3.10–3.13 with a coverage XML artifact, a **packaging smoke test**, a **fresh-clone gate**, and an opt-in **GPU smoke test** (`workflow_dispatch`, self-hosted runner). `.github/workflows/release.yml` builds and attaches artifacts on `v*` tags.

Coverage is configured in `pyproject.toml` (`[tool.coverage.report]`, currently `fail_under = 80`). Local runs on 2026-12-28 measured **1259 passed, 2 skipped** with **99.98 % statement coverage of `src/`** (4408 statements, 1 uncovered). The single uncovered statement lies in uncommitted in-flight work; a clean checkout of the last commit has not been re-measured here.

## Extending

Any module mapping `(B, in_dim) → (B, out_dim)` can act as the surrogate:

```python
import torch.nn as nn
from flopy_surrogate import BaseSurrogateModel

class MyCustomModel(BaseSurrogateModel):
    def __init__(self, in_dim, out_dim, nrow=100, ncol=100):
        super().__init__(in_dim, out_dim)
        self.nrow, self.ncol = nrow, ncol

    def forward(self, x):
        # (B, in_dim) -> spatial -> (B, out_dim)
        ...
```

Register it if you want it reachable by name from the CLI or registry:

```python
from flopy_surrogate.models import register_arch

@register_arch("my-custom")
class MyCustomModel(BaseSurrogateModel): ...
```

## Roadmap

Tracked in [ROADMAP.md](ROADMAP.md) (phases 1–9). Shipped:

- [x] Core package, MLP surrogate, fixed-interval rebasing
- [x] Spatial architecture zoo (ResidualMLP, CNN, U-Net)
- [x] Fourier Neural Operator (resolution-independent) and 3-D FNO
- [x] Automatic architecture selection (`select_surrogate`)
- [x] Adaptive uncertainty-triggered rebasing
- [x] Ensemble surrogates with variance output
- [x] CLI: `flopy-surrogate info / train / run / compare`
- [x] Time-series (LSTM) surrogate
- [x] Benchmarks against real MODFLOW-equivalent data
- [x] Explanatory notebook series with execution validation

In progress / planned: multi-period transient modelling, hyperparameter search, and the strategic phases in [ROADMAP.md](ROADMAP.md) — a general-purpose MODFLOW 6 multi-physics surrogate simulator (Phase 8) and the longer-term self-improving concept (Phase 9).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, code style, test requirements and the pull-request workflow, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations. Bug and feature reports use the templates in `.github/ISSUE_TEMPLATE/`.

## License

**GPL-3.0-or-later** — see [LICENSE](LICENSE). © Philipp Hoehn.

**Why copyleft:** the project interfaces with MODFLOW and flopy, both GPL-3.0. Keeping derivative works in the hydrological modelling ecosystem open preserves that licence chain. For a permissive arrangement, open an issue to discuss.

SPDX: `GPL-3.0-or-later`
