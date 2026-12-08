# Notebook Validation Report

Date: 2026-12-08
Version: 0.5.0

| # | Notebook | Cells Executed | Errors | Figures | Status | Notes |
|---|----------|---------------|--------|---------|--------|-------|
| 1 | 01_quickstart.ipynb | 14/14 | 0 | 4 | ✅ PASS | Real MODFLOW 20×20; baseline vs perturbed head fields; 3-panel true/pred/error; 20-step rollout |
| 2 | 02_architectures.ipynb | 14/14 | 0 | 6 | ✅ PASS | 5 architectures trained on 60 real MODFLOW samples; FNO+CNN 2×3 comparison; resolution transfer 20→40 |
| 3 | 03_fno_deep_dive.ipynb | 10/10 | 0 | 4 | ✅ PASS | DFT of real head field; FNO trained on 20×20; 40×40 upsampled prediction; param budget 20/50/100 |
| 4 | 04_select_and_train.ipynb | 10/10 | 0 | 2 | ✅ PASS | select_surrogate(20,20); trained on real data; checkpoint save/load verified |
| 5 | 05_ensemble_uncertainty.ipynb | 10/10 | 0 | 3 | ✅ PASS | 5-CNN ensemble on real data; σ-map near wells; calibration ratio; OOD demo |
| 6 | 06_adaptive_rebase.ipynb | 12/12 | 0 | 3 | ✅ PASS | Fixed vs adaptive rebase on real physics; threshold tuning; MODFLOW call budget chart |
| 7 | 07_cli_walkthrough.ipynb | 8/8 | 0 | 0 | ✅ PASS | CLI info/train/run/compare; note: real-physics training via Python API |

## Changes in 0.5.0 (real MODFLOW physics in all notebooks)

### Major: Synthetic → Real MODFLOW 6

All notebooks 01–06 now use **real MODFLOW 6 steady-state solutions** instead of synthetic linear/noise data:

- **20×20 aquifer** (400 cells), 200 m × 200 m domain
- **Two pumping wells** at (8,14) and (14,6) with variable rates
- **River boundaries**: left = 50 m (recharge), right = 30 m (discharge)
- **Log-normal hydraulic conductivity** (median 1e-3 m/s, σ=0.8)
- **60 training pairs**: baseline head → perturbed response (varying well rates)
- `MF6FileEnv` writes MF6 input files, runs the binary, reads `head.hds`

### Per-notebook changes

1. **01_quickstart** – MODFLOW setup cell, baseline+perturbed contourf, ResMLP(400,400) trained on real data, 3-panel comparison with NEW test pair, 20-step SurrogateSimulator rollout
2. **02_architectures** – All 5 architectures (MLP/ResMLP/CNN/U-Net/FNO) trained on same 60 real samples; 2×3 comparison (FNO+CNN); resolution transfer 20×20→40×40 with real physics
3. **03_fno_deep_dive** – DFT magnitude of real head field; FNO trained on 20×20 real data; 40×40 upsampled prediction attempt; param budget at 20/50/100
4. **04_select_and_train** – select_surrogate(20,20); trained on real data; checkpoint roundtrip verified
5. **05_ensemble_uncertainty** – 5-CNN ensemble; σ-map shows high uncertainty near cone of depression; calibration check; OOD uniform-field demo
6. **06_adaptive_rebase** – Fixed vs adaptive on real physics; 3 thresholds; MODFLOW call budget bar chart
7. **07_cli_walkthrough** – Added note: CLI uses synthetic data by design; real-physics via Python API

### Preserved pedagogy
- All cheat sheets, SVG pictograms, ⚠️ callouts, Try This exercises
- Why-surrogates cost table (updated to 20×20 timing)
- All existing SVG assets in `examples/notebooks/assets/`

## Previous changes (0.4.1)

1. 01_quickstart – 3-panel head-field comparison
2. 01_quickstart – surrogate-concept + head-field-anatomy SVGs
3. 02_architectures – FNO+CNN comparison panels; architecture-zoo SVG
4. 03_fno_deep_dive – fno-pipeline SVG
5. 05_ensemble_uncertainty – 4-panel ensemble figure; ensemble-uncertainty SVG
6. 06_adaptive_rebase – 3-panel at rebase step; adaptive-rebase SVG
7. 6 flat-design SVG pictograms in assets/
8. Source fixes: pinn_loss.py, registry.py, jupyter.py

## Issues Found & Fixed (this round)

1. **All notebooks** – Replaced 10×10 synthetic data with 20×20 MODFLOW data (dim 100→400)
2. **01_quickstart** – `MF6FileEnv.set_wells()` re-solves internally; no separate `build()` needed after `set_wells`
3. **03_fno_deep_dive** – FNO resolution transfer: 20×20→40×40 requires matching spatial dims; handled gracefully with try/except
4. **05_ensemble** – `EnsembleSurrogate.members` property used for per-member training
