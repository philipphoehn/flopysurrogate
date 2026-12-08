# Notebook Validation Report

Date: 2026-12-08

| # | Notebook | Cells Executed | Errors | Figures | Status | Notes |
|---|----------|---------------|--------|---------|--------|-------|
| 1 | 01_quickstart.ipynb | 5/5 | 0 | 1 | ✅ PASS | Fixed tensor/numpy type mismatch in trajectory loop |
| 2 | 02_architectures.ipynb | 6/6 | 0 | 2 | ✅ PASS | |
| 3 | 03_fno_deep_dive.ipynb | 6/6 | 0 | 2 | ✅ PASS | Fixed SpectralConv2d attribute names (weight01→w1_real) |
| 4 | 04_select_and_train.ipynb | 6/6 | 0 | 1 | ✅ PASS | Fixed hidden_dims mismatch in checkpoint reload |
| 5 | 05_ensemble_uncertainty.ipynb | 5/5 | 0 | 1 | ✅ PASS | |
| 6 | 06_adaptive_rebase.ipynb | 6/6 | 0 | 2 | ✅ PASS | Fixed CountingEnv.step() to accept optional arg |
| 7 | 07_cli_walkthrough.ipynb | 5/5 | 0 | 0 | ✅ PASS | CLI walkthrough, text-only output (no figures expected) |

## Issues Found & Fixed

1. **01_quickstart.ipynb** – Cell 7 trajectory loop: `model(xt).squeeze(0).numpy()` converted `xt` to a 1D numpy array, causing `TypeError` (model expects Tensor) and `ValueError` (BatchNorm1d needs 2D/3D). Fixed by keeping `xt` as a 2D tensor inside the loop and only converting to numpy for the trajectory list.

2. **03_fno_deep_dive.ipynb** – Cell 5 referenced non-existent attributes `sc.weight01` / `sc.weight02`. The actual `SpectralConv2d` parameters are `w1_real`, `w1_imag`, `w2_real`, `w2_imag`. Fixed print statements to use correct names.

3. **04_select_and_train.ipynb** – Cell 9 reconstructed the model with `hidden_dims=(64,128)` but the checkpoint was saved with `hidden_dims=(128,256)`. Fixed reconstruction to match.

4. **06_adaptive_rebase.ipynb** – `CountingEnv.step(self, x)` required an argument, but `AdaptiveRebaseSimulator._call_env_step` calls `step()` with no args first. Fixed by making `x` optional (`x=None`) and generating a random vector when omitted.

## Final Status

All 7 notebooks execute cleanly with correct outputs and figures (6 of 7 produce plots; 07 is a text-based CLI walkthrough by design).
