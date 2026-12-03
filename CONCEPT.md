# FloPySurrogate – Concept & Design

## Problem

MODFLOW (and its successors) are finite-difference / finite-volume solvers for
simulating groundwater flow.  They are accurate but **slow** – a single time
step on a 100×100×10 grid can take seconds to minutes.  For scenarios that
require thousands of forward passes (optimisation, uncertainty quantification,
real-time control, RL agents) this is prohibitive.

A **surrogate model** – a neural network trained on MODFLOW outputs – can
predict the head field in milliseconds.  The catch: over long time horizons,
small per-step errors compound and the surrogate **drifts** away from the true
solution.

## Solution: Rebase

**FloPySurrogate** introduces a simple, effective mechanism:

> Run the surrogate for *k* steps.  Then call MODFLOW for *k* steps to get
> ground-truth heads, and **reset** the surrogate state to those heads.

The rebase interval *k* is a user-controlled knob:

| *k* small (e.g. 1–5) | *k* large (e.g. 50–100) |
|---|---|
| Very accurate (frequent ground-truth corrections) | Very fast (few MODFLOW calls) |
| More MODFLOW calls | More drift between rebases |

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SurrogateSimulator                           │
│                                                                     │
│  ┌─────────────┐    ┌──────────────────┐    ┌───────────────────┐   │
│  │  Surrogate  │    │  FloPyGround-    │    │  Trainer          │   │
│  │  Model      │    │  waterEnv        │    │  (Adam + early    │   │
│  │  (any nn.   │    │  (wraps a        │    │   stop + LR       │   │
│  │   Module)   │    │   flopy model)   │    │   scheduler)      │   │
│  └──────┬──────┘    └────────┬─────────┘    └───────────────────┘   │
│         │                    │                                       │
│         │  predict           │  step / rebase                        │
│         │  (fast, approx)    │  (accurate, slow)                     │
│         ▼                    ▼                                       │
│    ┌────────────────────────────────┐                                │
│    │         Trajectory             │                                │
│    │  [t0, t1, … t_k, t_k+1, …]     │                                │
│    │   surr  surr   │  surr  surr   │                                │
│    │                  └─ MODFLOW ─┘  │                                │
│    └────────────────────────────────┘                                │
└─────────────────────────────────────────────────────────────────────┘
```

### Key design decisions

1. **User-defined surrogate** – any `torch.nn.Module` subclass that maps
   `(B, in_dim) → (B, out_dim)` works.  The default is a fully-connected MLP,
   but the user can plug in CNNs, U-Nets, Transformers, graph networks, etc.

2. **Environment abstraction** – `FloPyGroundwaterEnv` wraps a flopy model
   and exposes a uniform `get_state() / set_state() / step() / reset()` API.
   This decouples the surrogate from the specific MODFLOW flavour (MODFLOW 2005,
   MODFLOW 6, SEAWAT, …).

3. **Data generation** – `generate_dataset()` sweeps user-specified parameter
   ranges (pumping rates, hydraulic conductivity, …) and collects
   (input, head-field) pairs for training.

4. **Training** – standard PyTorch loop with Adam, cosine/plateau LR
   scheduling, early stopping, and optional validation split.

5. **Persistence** – `save()` / `load()` for model weights and rebase config.

## Extensibility roadmap

- **CNN / U-Net** surrogates for spatially-structured head fields
- **LSTM / Transformer** surrogates for time-series prediction
- **Ensemble** surrogates with Bayesian uncertainty quantification
- **Optuna / Ray Tune** hyperparameter search
- **CLI** for `train`, `run`, `compare`, `benchmark`
- **MODFLOW 6** native support
- **GPU** multi-GPU training via PyTorch DDP
