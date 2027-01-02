# Requirements Register — FloPySurrogate

**Date:** 2027-01-02 · **Base:** `main` @ `6789379` · **Branch:** `docs/project-registers` · **Prepared by:** Agent Zero

## Provenance caveat — read this first

**No canonical R01–R14 area list exists in this repository.** I searched the repo, `ROADMAP.md`,
`.a0proj/instructions/`, the workdir promptincludes and the memory store. What exists instead is
`ROADMAP.md` (489 lines), which uses a *different* scheme — `R1.1`–`R1.4`, `R2.1`–`R2.4`, `R3.1`–`R3.6`,
`R4.1`–`R4.5`, `R5.1`, `R6.1`–`R6.4`, `R7.0b`–`R7.2` — and marks all of them `[x]`.

The **area labels below are my reconstruction** from the actual code inventory, not an authoritative
external list. The single corroborated mapping is **R06 = sampling & active learning**, which a prior
session's analysis of this repository used. If a canonical list exists elsewhere, this register must be
renumbered against it; the *status and evidence* columns are independent of the numbering and remain valid.

## Status legend

| Marker | Meaning |
|---|---|
| **Implemented** | Code present, exercised by tests, verified this session |
| **Partial** | Real capability present, materially incomplete against the area |
| **Missing** | No implementation found |
| **Unverified** | Cannot be judged in this environment; stated explicitly |

## Register

| ID | Area | Status | Measured evidence | Gap |
|---|---|---|---|---|
| R01 | Repository integrity & provenance | **Implemented** | 38 test files collected on this tree; `conftest.py` forces `src/` onto `sys.path[0]` so tests exercise the working tree; `scripts/verify_fresh_clone.sh` wired into a CI job | No lockfile — installed set is not reproducible |
| R02 | Surrogate architecture breadth | **Partial** | 7 model modules: `base`, `mlp`, `spatial` (CNN, U-Net, ResidualMLP), `fno`, `fno3d`, `lstm`, `registry` | **No GP, random forest, gradient boosting or polynomial chaos.** Grep for `RandomForest`, `GradientBoosting`, `PolynomialChaos`, `sklearn` across `src/`: **0 files**. `scikit-learn` is not declared in `pyproject.toml` |
| R03 | Data generation & calibration | **Implemented** | `core/dataset.py`, `core/inverse.py` (`CalibrationSpace`, `FreeParameter`, `Observation`, `Calibrator`), `core/scenario.py`, `core/scenario_fit.py`, `core/multivariate.py` | Exercised as part of the 1416-test suite |
| R04 | Training & reproducibility | **Implemented** | `train/trainer.py`, `train/ddp.py`, `train/pinn_loss.py`; `core/checkpoint.py` loads with `weights_only=True` (line 120) | DDP unverified without multi-GPU. **NaN training losses reproduce in notebooks 01/03/04** — cause here, unfixed |
| R05 | Uncertainty quantification | **Implemented** | `core/ensemble.py` (`predict_with_uncertainty`, seeded `torch.Generator`), `core/consistency.py` (`check_error_vs_spread`) | Calibration is empirical, not distributional |
| R06 | **Sampling & active learning** | **Implemented (this session)** | **New** `core/sampling.py` (933 lines) + `tests/test_sampling.py` (720 lines, **80 tests**). Space-filling designs (Sobol, Latin hypercube), an acquisition function and a stopping criterion; module at 99% line coverage (3 uncovered lines) | Single acquisition function only; no multi-objective or batch/parallel acquisition. Pre-existing gap — `core/sensitivity.py` still offers Morris screening alone |
| R07 | Surrogate orchestration | **Implemented** | 23 `core/` modules incl. `surrogate.py`, `select.py`, `sampling.py`, `adaptive_rebase.py`, `transfer.py`, `timeseries.py`, `transient.py`, `state.py`, `multiobjective.py` | `select_surrogate` heuristic is measurably wrong at 32×32 (ISSUE-02) |
| R08 | Test suite | **Implemented** | **1416 passed, 2 skipped**, coverage **99.92%** (4826 stmts / 4 miss) against `fail_under = 80`; CI matrix py3.10–3.13 | Three non-golden test files were data-leaking before the de-leak commit |
| R09 | CLI | **Implemented** | `cli.py`: argparse subcommands `info`, `train`, `run`, `compare`; entry point `flopy-surrogate = flopy_surrogate.cli:main`; exercised end-to-end in notebook 07 with exit code 0 on all three | No `serve`/`export` command |
| R10 | MLOps / serving | **Partial** | `Dockerfile` and `docker-compose` exist at repo root | **No inference API, no ONNX export, no model registry, no batch-inference path.** Grep for `serving`, `inference_api`, `onnx` at depth ≤2: no files |
| R11 | Benchmarking | **Implemented** | `BENCHMARKS.md`, `BENCHMARKS_REAL.md`, `BENCHMARKS_CREDIBLE.md`; `scripts/benchmark_*.py`; `tests/test_benchmark_real.py` | Golden baselines frozen pending a baseline decision (ISSUE-13) |
| R12 | Documentation | **Implemented** | 17 tutorial pages, 7 notebooks, `mkdocs.yml` with mkdocstrings; **`mkdocs build --strict` exit 0**, measured 2027-01-02, mkdocs 1.6.1 | — |
| R13 | Notebooks & validation | **Implemented (this session)** | **Re-executed all 7 against real MODFLOW 6 6.8.2**: 126 cells, 54/54 code cells, 0 errors. `VALIDATION.md` replaced with the measured report | **0 figures captured** in any notebook (all force Agg) — figure correctness unverified. NaN losses in 01/03/04. Hardcoded `/tmp` binary path |
| R14 | Security | **Partial (was Missing)** | **First audit performed this session.** pip-audit: 93 packages, 1 vulnerable. bandit: 4 findings → **2** after two fixes. New `security` CI job added to `.github/workflows/ci.yml` | pip-audit step is `continue-on-error` (**advisory, not gating**) because CVE-2026-137940 has no fix. No secret scanning, no CodeQL, no dependabot |

## Summary

**Implemented: 11 · Partial: 3 · Missing: 0.**

Measured at the start of this session the same register read **Implemented 9 · Partial 4 · Missing 1**.
The movement is R06 (Morris screening only → real space-filling designs plus an acquisition function),
R13 (stale unexecuted report → 7/7 re-executed against real physics) and R14 (zero tooling → first
audit plus a CI job).

The remaining thin areas are **R02** (no classical ML estimators at all, so the neural models are never
benchmarked against a non-neural baseline) and **R10** (no serving path — a trained surrogate cannot be
deployed from what the repo ships).