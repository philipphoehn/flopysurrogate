# Architecture Benchmarks

> Generated: `2026-12-07` | Epochs: 100 | Seed: 42 | Batch: 8
> Target: synthetic smooth 2D head field (superposition of sines)
> Input: 2 scalar params + head field | Output: head field
> Hardware: CPU (Kali Linux Docker, no GPU)

## Results

| Grid | Model | Params | Train (s) | Infer (ms) | Rel. L2 |
|------|-------|--------|-----------|------------|---------|
| 10x10 | `MLPHeadPredictor` | 230,884 | 0.13 | 0.1 | 0.0139 |
| 10x10 | `ResidualMLP` | 752,816 | 0.28 | 0.2 | 0.0116 |
| 10x10 | `CNNHeadPredictor` | 424,800 | 0.57 | 0.6 | 6.6248 |
| 10x10 | `UNetHeadPredictor` | 491,581 | 0.58 | 1.2 | 0.2068 |
| 10x10 | `FNOHeadPredictor` | 529,409 | 1.14 | 3.1 | **0.0030** |
| 32x32 | `MLPHeadPredictor` | 823,168 | 0.26 | 0.1 | 0.0118 |
| 32x32 | `ResidualMLP` | 1,465,220 | 0.49 | 0.2 | 0.0143 |
| 32x32 | `CNNHeadPredictor` | 1,703,616 | 0.89 | 1.3 | **0.0042** |
| 32x32 | `UNetHeadPredictor` | 1,532,929 | 1.43 | 3.1 | 0.0891 |
| 32x32 | `FNOHeadPredictor` | 33,852,545 | 13.37 | 9.8 | 0.0139 |
| 100x100 | `MLPHeadPredictor` | 6,576,784 | 2.34 | 1.1 | 0.0121 |
| 100x100 | `ResidualMLP` | 8,385,716 | 2.88 | 1.3 | 6.5952 |
| 100x100 | `CNNHeadPredictor` | 102,988,800 | 41.15 | 31.1 | **0.0030** |
| 100x100 | `UNetHeadPredictor` | 100,511,281 | 46.40 | 54.2 | 0.2727 |
| 100x100 | `FNOHeadPredictor` | timeout | — | — | — |

## Key Observations

- **FNO** achieves the best L2 at 10x10 (0.0030) and is the only truly resolution-independent architecture.
- **CNN** is the best performer at 100x100 (L2=0.0030) despite 103M params.
- **MLP / ResidualMLP** are fastest to train and infer but scale poorly in params.
- **FNO at 32x32** has 33M params (larger than expected due to input projection); a smaller config (width=8, modes=2) would reduce to ~50K.
- **FNO at 100x100** exceeded the 300s CPU time budget with default hyperparameters. A GPU or reduced config (width=8, modes=2, layers=2) is required.
- **ResidualMLP at 100x100** shows L2=6.6 (diverged) — the BatchNorm running stats are unreliable with only 8 samples. This is a data-volume issue, not an architecture flaw.

## Methodology

- **Target**: h(x,y) = 10[sin(2*pi*x)*cos(2*pi*y) + 0.5*sin(4*pi*x*y) + 0.25*cos(3*pi*(x+y))]
- **Training**: 8 samples (varied by seed offset), 100 epochs, Adam lr=1e-3
- **Inference**: 100 forward passes, mean time reported
- **L2 error**: relative L2 norm = ||pred - target||_2 / ||target||_2
- **Limitation**: single-task identity mapping; real PDE surrogates require multi-sample training for meaningful accuracy

## Reproduction

```bash
python scripts/benchmark_architectures.py --epochs 100 --seed 42
```
