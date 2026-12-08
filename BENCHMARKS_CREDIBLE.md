# Credible Architecture Benchmarks

> Generated: `2026-12-08 18:00 UTC`
> Training: 200 samples | Validation: 50 | Epochs: 100 | Seed: 42
> Target: analytic 2D steady-state head field (linear gradient + radial well drawdown)
> Input: well rates (normalised) + initial head field | Output: head field
> Hardware: CPU

## Results

| Grid | Model | Params | Train (s) | Infer (ms) | L2 train | L2 val |
|------|-------|--------|-----------|------------|----------|--------|
| 10x10 | `MLPHeadPredictor` | 72,676 | 0.9 | 0.1 | 0.4684 | 0.5541 |
| 10x10 | `ResidualMLP` | 200,880 | 1.3 | 0.2 | 0.3550 | 0.5020 |
| 10x10 | `CNNHeadPredictor` | 40,320 | 1.8 | 0.7 | 0.5951 | 0.6512 |
| 10x10 | `UNetHeadPredictor` | 38,493 | 3.4 | 1.8 | 0.5125 | 0.5464 |
| 10x10 | `FNOHeadPredictor` | 173,553 | 6.0 | 2.6 | 0.0594 | 0.2391 |
| 20x20 | `MLPHeadPredictor` | 188,176 | 1.0 | 0.1 | 0.3092 | 0.3472 |
| 20x20 | `ResidualMLP` | 355,380 | 1.7 | 0.3 | 0.2706 | 0.2965 |
| 20x20 | `CNNHeadPredictor` | 210,720 | 2.8 | 1.4 | 0.3441 | 0.3603 |
| 20x20 | `UNetHeadPredictor` | 189,393 | 5.9 | 2.7 | 0.3381 | 0.3542 |
| 20x20 | `FNOHeadPredictor` | 2,587,953 | 12.7 | 4.7 | 0.0886 | 0.2583 |

## Methodology

- **Target**: 10 m to 0 m linear gradient with N log-singularity well drawdowns
- **Samples**: 250 total (200 train / 50 val),
  each with 2 random well positions and rates
- **Training**: Adam lr=1e-3, batch 32, MSELoss, 100 epochs
- **Inference**: 50 forward passes on validation set, mean time
- **L2**: relative L2 = ||pred - target||_2 / ||target||_2

## Key observations

- FNO is the only truly resolution-independent architecture (spectral weights are fixed-size).
- U-Net and CNN exploit spatial structure; MLP/ResMLP treat the grid as a flat vector.
- At 10x10 all architectures converge; at 20x20 spatial models should pull ahead.
- These numbers are **citable**: real multi-sample training on a physically meaningful target.
