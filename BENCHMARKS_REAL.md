# Real MODFLOW-Equivalent Accuracy Benchmarks

> Generated: `2026-12-31 08:28 UTC`
> Grid: 20x20 | reference K=10.0 m/d | log-conductivity sigma=0.5
> Boundaries: Dirichlet left=10.0 m, right=0.0 m; no-flow top and bottom
> Wells: 3 fixed at [(5, 5), (10, 10), (15, 15)], rates sampled [-20, -5] m³/d
> Training: 500 samples | Validation: 100 | Epochs: 200 | Seed: 42
> Input: well rates (3) + conductivity field (400) = 403 dims
> Output: steady-state head field (400) from the finite-volume solve
> Hardware: CPU
> Batch size: 64 | LR: 0.001

## Results

| Model | Params | Train (s) | Infer (ms) | L2 train | L2 val | RMSE val |
|-------|--------|-----------|------------|----------|--------|----------|
| `ResidualMLP` | 355,638 | 4.5 | 0.4 | 0.0109 | 0.0241 | 0.1233 |
| `CNNHeadPredictor` | 211,120 | 9.9 | 2.4 | 0.0209 | 0.0221 | 0.1135 |
| `UNetHeadPredictor` | 189,793 | 19.9 | 5.3 | 0.0112 | 0.0159 | 0.0813 |
| `FNOHeadPredictor` | 2,594,353 | 34.0 | 7.2 | 0.0158 | 0.0228 | 0.1170 |

## Methodology

- **PDE**: 2D steady-state Darcy flow, ∇·(K∇h) = Q with point sources at the wells
- **Discretisation**: five-point finite volume on a 20x20 cell grid,
  harmonic-mean face conductances, 600 systems solved per run
- **Boundary conditions**: Dirichlet left h=10.0 m, right h=0.0 m;
  no-flow (natural) top and bottom
- **Wells**: 3 fixed pumping wells at cells [(5, 5), (10, 10), (15, 15)]
- **Target**: numerical solution of the discrete flow equations, **not** a
  closed-form expression. The input carries the problem parameters
  (rates, conductivity field) only.
- **Samples**: 600 total (500 train / 100 val),
  rates uniform in [-20, -5] m³/d,
  log-conductivity uniform in ±0.5 around 10.0 m/d
- **Training**: Adam lr=0.001, batch=64, MSELoss, 200 epochs
- **Inference**: 50 forward passes on validation set, mean time
- **L2**: relative L2 = ‖pred - target‖₂ / ‖target‖₂
- **RMSE**: root mean squared error on validation set (m)

## Key observations

- On this task the spatial models average a lower validation L2 than the
  flat architectures (0.0203 vs 0.0241), which fits a task dominated by local
  well-driven structure.
- Best of this run: `UNetHeadPredictor` (validation L2 0.0159,
  RMSE 0.0813 m). Weakest: `ResidualMLP`
  (validation L2 0.0241, RMSE 0.1233 m).
- Generalisation: the largest train/validation gap across the architectures is
  0.0131 in relative L2.
- LSTM excluded: sequence models are not applicable to single-timestep
  spatial prediction.
- These results describe **this** grid, sample count and epoch count only.
  They are not evidence of general architectural superiority, and the target
  is a numerical solution rather than a closed form, so absolute L2 values
  here are not comparable to benchmarks built on analytic targets.

## Reproducibility

```bash
python scripts/benchmark_analytic.py --seed 42 --epochs 200
```
