# Notebook Validation Report

Date: 2026-12-08
Version: 0.4.1

| # | Notebook | Cells Executed | Errors | Figures | Status | Notes |
|---|----------|---------------|--------|---------|--------|-------|
| 1 | 01_quickstart.ipynb | 8/8 | 0 | 4 | ✅ PASS | Head-field 3-panel comparison; surrogate-concept + head-field-anatomy SVGs |
| 2 | 02_architectures.ipynb | 8/8 | 0 | 4 | ✅ PASS | FNO + CNN comparison panels; architecture-zoo SVG |
| 3 | 03_fno_deep_dive.ipynb | 7/7 | 0 | 3 | ✅ PASS | fno-pipeline SVG before SpectralConv walkthrough |
| 4 | 04_select_and_train.ipynb | 7/7 | 0 | 1 | ✅ PASS | Quick-start cell added; validate=True warning |
| 5 | 05_ensemble_uncertainty.ipynb | 8/8 | 0 | 3 | ✅ PASS | 4-panel ensemble comparison (true/pred/error/σ); ensemble-uncertainty SVG |
| 6 | 06_adaptive_rebase.ipynb | 8/8 | 0 | 4 | ✅ PASS | Head-field comparison at rebase step; adaptive-rebase SVG |
| 7 | 07_cli_walkthrough.ipynb | 5/5 | 0 | 0 | ✅ PASS | GPU memory warning added |

## Changes in 0.4.1 (head-field comparisons + SVG pictograms)

1. **01_quickstart** – 3-panel head-field comparison (true / surrogate / |error|) after training
2. **01_quickstart** – `surrogate-concept.svg` after "Why surrogates?" section
3. **01_quickstart** – `head-field-anatomy.svg` after head-field visualization
4. **02_architectures** – 3-panel comparison for FNO and CNN architectures
5. **02_architectures** – `architecture-zoo.svg` before architecture comparison table
6. **03_fno_deep_dive** – `fno-pipeline.svg` before SpectralConv walkthrough
7. **05_ensemble_uncertainty** – 4-panel figure (true / ensemble-mean / |error| / σ-map)
8. **05_ensemble_uncertainty** – `ensemble-uncertainty.svg` before ensemble construction
9. **06_adaptive_rebase** – 3-panel comparison after training and at rebase-trigger step
10. **06_adaptive_rebase** – `adaptive-rebase.svg` before rebase explanation
11. **SVGs** – 6 flat-design pictograms in `examples/notebooks/assets/` (Stripe/Vercel aesthetic)
12. **Source fixes** – pinn_loss.py Laplacian (interior-only), registry.py (duplicate check at decorator level), jupyter.py (completed stub)

## Changes in 0.4.0 (15 pedagogical improvements)

1. All notebooks: Cheat Sheet table added after title
2. 01_quickstart: "Why surrogates?" cost comparison (2000x speedup)
3. 01_quickstart: Head-field visualization (cone of depression)
4. 01_quickstart: Manual loop replaced with SurrogateSimulator
5. 01_quickstart: ⚠️ in_dim common-mistakes callout
6. 02_architectures: Resolution transfer uses real 10x10→20x20 upsample
7. 02_architectures: ⚠️ parameter-count-doesn't-equal-accuracy callout
8. 03_fno_deep_dive: SpectralConv2d 5-step traced forward pass
9. 04_select_and_train: ⚠️ validate=True cost warning
10. 04_select_and_train: 3-line quick-start code cell
11. 05_ensemble_uncertainty: ⚠️ ensemble size tradeoff table
12. 05_ensemble_uncertainty: Calibration quality check code cell
13. 06_adaptive_rebase: ⚠️ threshold calibration warning
14. 06_adaptive_rebase: "When NOT to use adaptive" callout
15. 07_cli_walkthrough: ⚠️ GPU memory for large grids

## Issues Found & Fixed (this round)

1. **01_quickstart.ipynb** – SurrogateSimulator.run() expects 1D numpy, not 2D tensor. Fixed x_init to `np.random.randn(dim).astype(np.float32)`. Visualization cell updated to reference `traj` instead of `trajectory`.

2. **03_fno_deep_dive.ipynb** – f-string containing `\n` was split across lines by nbformat serialization. Fixed by using separate `print()` + `print(f"...")` calls.

## Previous fixes (0.3.0)

1. **01_quickstart.ipynb** – Cell 7 trajectory loop tensor/numpy type mismatch. Fixed by keeping xt as 2D tensor.
2. **03_fno_deep_dive.ipynb** – SpectralConv2d attribute names (weight01→w1_real).
3. **04_select_and_train.ipynb** – hidden_dims mismatch in checkpoint reload.
4. **06_adaptive_rebase.ipynb** – CountingEnv.step() optional arg handling.
