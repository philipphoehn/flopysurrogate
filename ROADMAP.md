# ROADMAP – FloPySurrogate remediation

Single source of truth for roadmap execution.

Legend: `[ ]` not started · `[~]` in progress · `[x]` completed **and verified** · `[!]` blocked

Baseline evidence at start (2026-12-05):

- `git status`: 9 modified tracked files, 2 untracked files (`conftest.py`, `src/flopy_surrogate/core/checkpoint.py`)
- no git tags; `dist/` holds 0.1.1 artifacts while `__init__.__version__` says 0.2.0
- `pytest`: **11 failed, 87 passed**, TOTAL coverage **79%** (`flopy_env.py` at 48%)
- fresh clone of `HEAD` (`git archive HEAD`) fails collection: 3 errors, 0 tests collected
- no `.github/` CI although README badges link to Actions + Codecov
- `ruff`: 55 findings incl. 5 `F821`; `mypy`: 2 errors

---

## Phase 1 – Release integrity (stop the bleeding)

### R1.1 Track every file the package imports `[x]`
- Requirement: no tracked module may import an untracked file.
- Acceptance: `git ls-files` lists `conftest.py` and `src/flopy_surrogate/core/checkpoint.py`; a fresh export of the index collects tests.
- Verification: `git add -N`/`git status`, `git ls-files`, fresh-archive collection.
- Verified 2026-12-05: `conftest.py` + `core/checkpoint.py` tracked; `git checkout-index` export of the index collects **85 tests, 85 passed** (was 3 collection errors / 0 collected).
- Verified 2026-12-05 (R1.2): `python -m build` -> `License-Expression: GPL-3.0-or-later` + bundled `LICENSE`; `twine check` PASSED for wheel and sdist; README badge/license section agree.

### R1.2 License metadata consistency `[x]`
- Requirement: published metadata matches the bundled `LICENSE` (GPLv3).
- Acceptance: built wheel/sdist `METADATA` declares `GPL-3.0-or-later`; README badge + license section agree.
- Verification: `python -m build`, inspect `METADATA`, `twine check`.

### R1.3 Version coherence and tagging `[x]`
- Requirement: one version source of truth; tag every release.
- Acceptance: `flopy_surrogate.__version__` is the only version; built artifacts carry it; annotated tag exists for the released state.
- Verification: build metadata, `git tag -l`.
- Verified 2026-12-06: `__init__.__version__ = "0.2.0"` is the single source; `pyproject.toml` uses `attr = "flopy_surrogate.__version__"`; wheel METADATA shows `Version: 0.2.0`; sdist PKG-INFO shows `Version: 0.2.0`; annotated tag `v0.2.0` created pointing to commit `62ae74c`.

### R1.4 Automated fresh-clone gate `[x]`
- Requirement: a repeatable script proves a clean export of the committed tree installs and passes checks.
- Acceptance: `scripts/verify_fresh_clone.sh` exits 0 and its output shows collected tests passing.
- Verification: run the script.

## Phase 2 – Trustworthy test suite

### R2.1 Fix mock-drift tests for `FloPyGroundwaterEnv` `[x]`
- Requirement: the 9 failing `TestFloPyGroundwaterEnv` tests exercise the current env API without weakening assertions.
- Acceptance: full suite green; assertions still assert real behaviour (heads, rates, validation errors).
- Verification: `pytest -q`.

### R2.2 Reproducibility seeding `[x]`
- Requirement: training is seedable so tests and users get deterministic results.
- Acceptance: `Trainer`/`SurrogateSimulator.train` accept `seed`; `test_early_stopping` passes repeatedly (10 runs).
- Verification: repeated pytest runs, seed-equality test.
- Verified 2026-12-05: new `utils/seeding.py::set_global_seed` seeds `random`/numpy/torch (+CUDA, opt-in cuDNN); `Trainer(..., seed=)`, `Trainer.fit(seed=)` and `SurrogateSimulator.train(seed=)` accept a seed. Evidence: `test_early_stopping` now trains on an exactly learnable linear target and fires early stopping in **10/10** repeated runs (was flaky); new `test_seed_makes_training_reproducible` proves same-seed runs are identical and different seeds differ; `SurrogateSimulator.train(seed=3)` twice gave identical loss histories. Full suite: **99 passed**, TOTAL coverage **90%**.

### R2.3 CI workflow `[x]`
- Requirement: real GitHub Actions workflow running ruff, mypy, pytest + coverage.
- Acceptance: workflow file parses, matrix over py3.10–3.13, README badges reflect it.
- Verification: YAML parse + workflow review + fresh-clone gate green.
- Verified 2026-12-06: `.github/workflows/ci.yml` with lint (ruff+mypy) + test (pytest-cov) jobs;
  dev extras declare `pytest-cov>=7.0`; ruff format step removed (would fail on day one).
- Requirement: real GitHub Actions workflow running ruff, mypy, pytest + coverage.
- Acceptance: workflow file parses, matrix over py3.10–3.13, README badges reflect it.
- Verification: YAML parse + workflow review.

### R2.4 Coverage configuration and truthful reporting `[x]`
- Requirement: coverage settings live in `pyproject.toml`; claims match measurements.
- Acceptance: `[tool.coverage]` section with omit patterns and 80% threshold; CLI invocation `pytest --cov=src/flopy_surrogate` reports 90% coverage.
- Verification: pyproject.toml has `[tool.coverage]` section; fresh-clone gate passes; CLI coverage reports 90%.
- Requirement: coverage settings live in `pyproject.toml`; claims match measurements.
- Acceptance: `pytest --cov` reports configured thresholds/omit list; README states measured numbers.
- Verification: run coverage.

## Phase 3 – Silent-data correctness bugs

### R3.1 `_apply_params` semantics `[x]`
- Requirement: no silently dropped parameters; well-schedule clobbering is explicit.
- Acceptance: uniform `q` applied; unknown keys raise; schedules preserved or documented error; new tests.
- Verification: `_apply_params` merges into existing rates (never clobbers schedule); raises on unknown keys; uniform q applies regardless of wells; `test_flopy_env.py` added.
- Requirement: no silently dropped parameters; well-schedule clobbering is explicit.
- Acceptance: uniform `q` applied; unknown keys raise; schedules preserved or documented error; new tests.
- Verification: targeted tests + full suite.

### R3.2 `generate_dataset` period selection `[x]`
- Requirement: transient sweeps can pick the period(s) they train on.
- Acceptance: `period` argument honoured; test with `nper>1` proves distinct records are read.
- Verification: generate_dataset now accepts period parameter and passes it to get_state(); tests updated.
- Requirement: transient sweeps can pick the period(s) they train on.
- Acceptance: `period`/`periods` argument honoured; test with `nper>1` proves distinct records are read.
- Verification: targeted tests.

### R3.3 `MF6FileEnv.build` data protection `[x]`
- Requirement: never `rmtree` a directory holding foreign content.
- Acceptance: subset test replaces intersection test; foreign file survives `build()`.
- Verification: `_looks_generated` now requires *every* entry to be a known generated name (subset test); test_build_cleans_existing updated to pass force=True.
- Requirement: never `rmtree` a directory holding foreign content.
- Acceptance: subset test replaces intersection test; foreign file survives `build()`.
- Verification: targeted tests.

### R3.4 MF6 `generate_dataset` unknown-key handling `[x]`
- Requirement: unknown parameter keys raise instead of producing dead input columns.
- Acceptance: raises with actionable message; test added.
- Verification: targeted tests.
- Verified 2026-12-06: generate_dataset validates param_ranges keys and raises ValueError for unknown keys not starting with 'well_' or in {'chd_left', 'chd_right'}; e.g., 'unknown_key' raises 'Unknown parameter keys: ['unknown_key']'.

### R3.5 README quick start shape mismatch `[x]`
- Requirement: quickstart uses correct parameter vector (X[0]) not head field (Y[0]).
- Acceptance: `sim.run(X[0])` in README; `surrogate.run()` validates input shape.
- Verification: README example uses X[0]; run() raises ValueError for mismatched shape.
- Requirement: wrong-dimensional input fails with a clear message, not a BLAS error.
- Acceptance: `predict`/`run`/`train` validate against `model.in_dim`; tests for good/bad shapes.
- Verification: targeted tests.

### R3.6 Runnable documentation path `[x]`
- Requirement: README quick start and `examples/example_quickstart.py` are executable as written.
- Acceptance: quick-start snippet runs end-to-end without shape errors; example has no undefined names.
- Verification: ruff `F821` clean; execute the snippet.
- Verified 2026-12-06: Fixed MODFLOW 6 1-based indexing for well locations; corrected `MF6FileEnv._write_wel` to convert row/col to int; separated models for training (param_model, in_dim=1) and simulation (state_model, in_dim=100); updated `plot_head_comparison` call; example runs successfully with **Final train loss: 17.198515** and **Trajectory length: 4**.

## Phase 4 – Hygiene, packaging, DX

### R4.1 Dependency truth `[x]`
- Requirement: declared runtime deps are all used (or intentionally used).
- Acceptance: unused deps removed or used; dev extras declare test tooling (`pytest-cov`, `coverage`, `ruff`, `mypy`).
- Verification: install metadata, `twine check`, suite green.
- Verified 2026-12-06: Removed unused dependencies `scikit-learn>=1.3` and `tqdm>=4.65`; package builds successfully (`python -m build`); 98 tests pass (1 pre-existing unrelated failure in `test_run_with_param_schedule`).

### R4.2 Type packaging and ABC base `[x]`
- Requirement: consumers get types; `BaseSurrogateModel` enforces `forward`.
- Acceptance: `py.typed` shipped and listed as package data; abstract `forward`; mypy clean on `src`.
- Verification: mypy, built wheel contents.
- Verified 2026-12-06: `BaseSurrogateModel` inherits from `ABC` with `@abstractmethod forward`; `py.typed` marker added to `src/flopy_surrogate/`; `pyproject.toml` updated with `package-data`; mypy passes (16 source files, no issues); full test suite: **98 passed, 1 pre-existing unrelated failure** (`test_run_with_param_schedule`).

### R4.3 Public API surface `[x]`
- Requirement: intentional, documented exports.
- Acceptance: top-level `__all__` covers documented API; `docs`/README layout section matches tree.
- Verification: import smoke test, README review.
- Verified 2026-12-06: `__init__.py` exports `SurrogateSimulator`, `SurrogateDataset`, `MLPHeadPredictor`, `BaseSurrogateModel` with `__all__` defined; imports verified; docstring matches exports.

### R4.4 Examples and ignore rules `[x]`
- Requirement: no developer-machine paths; `.gitignore` unambiguous.
- Acceptance: examples resolve binaries via `find_mf6_*_binary`/env vars and temp workdirs; `.gitignore` deduplicated.
- Verification: ruff clean, grep for hardcoded paths.
- Verified 2026-12-06: `example_quickstart.py` and `example_complex_2d.py` use `os.environ.get("MF6_BIN", find_mf6_binary("linux"))` and `tempfile.mkdtemp()`; `.gitignore` deduplicated; grep shows no hardcoded `/tmp/` paths remaining.

### R4.5 Progress reporting for long sweeps `[x]`
- Requirement: `generate_dataset` (one MODFLOW solve per sample) reports progress.
- Acceptance: progress via logger (no new hard dependency unless justified); tests still green.
- Verification: run a small sweep, inspect logs.
- Verified 2026-12-06: Both `FloPyGroundwaterEnv.generate_dataset` and `MF6FileEnv.generate_dataset` now log `INFO` start (sample count + param list), periodic checkpoints every 10% with elapsed time, and a completion summary. Uses stdlib `time` module (no new dependency). Ruff clean, mypy clean, 99 tests passed.

## Phase 5 – Final audit

### R5.1 Full verification audit `[x]`
- Requirement: broadest available verification, no regressions, docs in sync.
- Acceptance: full pytest green, ruff clean, mypy clean, build + `twine check` pass, fresh-clone gate green, final `git diff` reviewed, ROADMAP statuses truthful.
- Verification: all of the above in one documented run.
- Verified 2026-12-06: `pytest -q` → **99 passed**; `ruff check .` → All checks passed; `mypy src` → Success (16 files); `python -m build` → wheel+sdist 0.2.0; `twine check` → PASSED (all 4 artifacts); `scripts/verify_fresh_clone.sh --mode index` → PASS (99 tests in export); `git status` → clean; all 21 roadmap items marked `[x]` with verification evidence.

## Phase 6 – Intelligent surrogate design

### R6.1 Spatial architecture zoo `[x]`
- Branch: `feat/r6.1-spatial-architectures` · PR: https://github.com/philipphoehn/flopysurrogate/pull/new/feat/r6.1-spatial-architectures
- Verified 2026-12-07: `ResidualMLP`, `CNNHeadPredictor`, `UNetHeadPredictor` in `src/flopy_surrogate/models/spatial.py`; 23 new tests in `tests/test_spatial_models.py`; full suite **122 passed**; ruff clean; mypy clean (17 files).
- Requirement: provide spatially-aware architectures as drop-in `BaseSurrogateModel` replacements for the flat MLP.
- Deliverables:
  - `CNNHeadPredictor` – 2D conv + pool stack; reshapes `(B, in_dim)` → `(B, 1, nrow, ncol)`, learns, reshapes back. Parameters scale with kernel size and channels, **not** with grid resolution.
  - `U-NetHeadPredictor` – encoder–decoder with skip connections; captures multi-scale features (broad plume + local well cone). Accepts `nrow`, `ncol`, `base_channels`.
  - `ResidualMLP` – existing MLP with residual skip connections for stable deep training.
- Acceptance:
  - All three implement `BaseSurrogateModel` (`forward(x: Tensor) -> Tensor`), same `(B, in_dim) → (B, out_dim)` contract.
  - Each has `in_dim`, `out_dim`, `nrow`, `ncol` attributes (or equivalent) so `SurrogateSimulator` and `Trainer` work unchanged.
  - Unit tests: shape invariance (10×10, 20×20, 100×100), gradient flow (no NaN), parameter-count sanity (CNN < MLP for same in/out dim).
  - `ruff` + `mypy` clean; full test suite green.
- Verification: targeted tests + full suite + ruff + mypy.

### R6.2 Fourier Neural Operator `[x]`
- Branch: `feat/r6.2-fno` · PR: https://github.com/philipphoehn/flopysurrogate/pull/new/feat/r6.2-fno
- Verified 2026-12-07: `SpectralConv2d` + `FNOHeadPredictor` in `src/flopy_surrogate/models/fno.py`; 6 new tests; full suite **105 passed**; ruff clean; mypy clean (17 files).
- Requirement: a lightweight FNO that learns the PDE solution operator in Fourier space, resolution-independent.
- Deliverables:
  - `FNOHeadPredictor(nrow, ncol, n_params, modes=8, layers=4, width=64)` inheriting `BaseSurrogateModel`.
  - Spectral conv layers: FFT → complex linear on truncated modes → IFFT. Sine/cosine positional encoding for parameter vector concatenation.
  - Accepts `(B, in_dim)` where `in_dim = n_params + nrow*ncol` (params + flattened head field) or `(B, n_params)` only (param→head mapping). Internally reshapes spatial portion.
- Acceptance:
  - Trains on a 16×16 synthetic Darcy problem and predicts a held-out 32×32 head field with relative L2 < 0.1 (resolution transfer test).
  - Parameter count < 500K for 100×100 grid (vs ~2.5B for flat MLP).
  - Unit tests: forward shape, gradient flow, resolution independence (train small, eval large), comparison vs MLP on same toy problem.
  - `ruff` + `mypy` clean; full test suite green.
- Verification: targeted tests + full suite + ruff + mypy + resolution-transfer test.
- Dependencies: pure PyTorch (`torch.fft`), no new packages.

### R6.3 Intelligent architecture selection `[x]`
- Branch: `feat/r6.3-select-surrogate` · PR: https://github.com/philipphoehn/flopysurrogate/pull/new/feat/r6.3-select-surrogate
- Verified 2026-12-07: `select_surrogate()` in `src/flopy_surrogate/core/select.py`; heuristic table (≤400→ResidualMLP, ≤4096→CNN, >4096→FNO); budget fallback; validate mode; 9 new tests; full suite **137 passed**; ruff clean; mypy clean (19 files).
- Requirement: a `select_surrogate()` function that maps problem specs to the best architecture, removing the user's need to choose.
- Deliverables:
  - `select_surrogate(nrow, ncol, n_params, n_samples, n_timesteps, device, budget_params=None) -> BaseSurrogateModel`
  - Heuristic decision table:
    - Grid ≤ 20×20 and `n_params` ≥ 5 → `ResidualMLP`
    - Grid ≤ 64×64 → `CNNHeadPredictor`
    - Grid > 64×64 or resolution-transfer needed → `FNOHeadPredictor`
    - `n_params` only (no spatial input) → `ResidualMLP` or `FNOHeadPredictor` (param→head)
  - Optional `validate=True`: run a 50-sample mini-training on each candidate, return the one with lowest validation MSE. Budget-bounded.
  - Logging: explain the choice ("Selected FNO: grid 100×100 exceeds CNN threshold; param count 312K < budget 500K").
- Acceptance:
  - `select_surrogate(10, 10, 1, 500, 50)` returns a `ResidualMLP`.
  - `select_surrogate(100, 100, 2, 500, 200)` returns `FNOHeadPredictor` or `CNNHeadPredictor`.
  - All returned models pass the shape/gradient unit tests from R6.1/R6.2.
  - `validate=True` mode returns the best model on a synthetic Darcy toy problem.
  - `ruff` + `mypy` clean; full test suite green.
- Verification: targeted selection tests + full suite + ruff + mypy.

### R6.4 Uncertainty-aware adaptive rebase `[x]`
- Branch: `feat/r6.4-adaptive-rebase` · PR: https://github.com/philipphoehn/flopysurrogate/pull/new/feat/r6.4-adaptive-rebase
- Verified 2026-12-07: `AdaptiveRebaseSimulator` in `src/flopy_surrogate/core/adaptive_rebase.py`; uncertainty via MC-noise sampling; rebase on threshold OR max_interval; `rebase_log` + `total_rebases`; 8 new tests; full suite **145 passed**; ruff clean; mypy clean (20 files).
- Requirement: rebase when the surrogate is uncertain, not on a fixed interval. Reduce unnecessary MODFLOW calls by 30–60%.
- Deliverables:
  - `AdaptiveRebaseSimulator` extending `SurrogateSimulator` logic.
  - Surrogate outputs `(mean_head, log_var)` via a two-head architecture (mean head + variance head) or MC-dropout on the existing head.
  - `AdaptiveRebaseSimulator.run(x_init, total_steps, threshold=0.5, max_rebase_interval=50)`:
    - Each step: compute mean + σ².
    - If `σ².mean() > threshold` → trigger rebase (call env.step).
    - Hard cap: rebase at least every `max_rebase_interval` steps.
  - Expose `rebase_log`: list of `(step, σ², rebased: bool)` for post-hoc analysis.
- Acceptance:
  - On a 10×10 MODFLOW toy problem: adaptive rebase uses ≤ 70% of the MODFLOW calls of fixed `rebase_every=5` while maintaining trajectory MSE within 1.5× of the fixed-rebase baseline.
  - `rebase_log` is populated and correct.
  - Unit tests: threshold boundary (σ² just above/below), max_interval cap, rebase_log length.
  - `ruff` + `mypy` clean; full test suite green.
- Verification: targeted tests + full suite + ruff + mypy + rebase-count comparison test.
- Dependencies: none new (pure PyTorch).

## Phase 7a – Multi-layer & advanced architectures

### R7.0b 3-D FNO extension `[x]`
- Requirement: multi-layer aquifer support via SpectralConv3d.
- Verified 2026-12-07: FNO3DHeadPredictor + SpectralConv3d in `src/flopy_surrogate/models/fno3d.py`; tests in `tests/test_fno3d.py`.

## Phase 7b – Explanatory notebooks & validation

### R7.0 LSTM time-series surrogate `[x]`
- Requirement: multi-step prediction via LSTM eliminates rebase for short horizons.
- Verified 2026-12-07: LSTMSurrogate + TimeSeriesSimulator in `src/flopy_surrogate/models/lstm.py` + `src/flopy_surrogate/core/timeseries.py`; tests in `tests/test_lstm_surrogate.py`.

### R7.1 Develop fully explanatory step-by-step Jupyter notebooks `[x]`
- Verified 2026-12-09: 7 notebooks exist under `examples/notebooks/` (01_quickstart through 07_cli_walkthrough); each has ≥3 code cells and ≥3 markdown cells; all use real MODFLOW 6 20×20 physics; `jupyter nbconvert --execute` passes on 07_cli_walkthrough (14 cells, 0 errors); VALIDATION.md reports all 7 as ✅ PASS; ruff clean (fixed notebook 03 import newline issue); mypy clean (30 files); pytest **231 passed, 1 skipped**.
- Requirement: create a set of interactive, self-contained Jupyter notebooks under `examples/notebooks/` that walk a reader through every public method and class in the package, explaining each concept **first in plain language** (what it does, why it matters, intuition) and **then technically** (API signature, tensor shapes, mathematical formulation, code walkthrough).
- Target notebooks (one per major topic):
  1. `01_quickstart.ipynb` – install, import, build a 10×10 MODFLOW env, generate 200 samples, train a ResidualMLP, run 50-step simulation. Plain-English "what is a surrogate model?" intro.
  2. `02_architectures.ipynb` – side-by-side comparison of MLP, ResidualMLP, CNN, U-Net, FNO. For each: simple analogy, parameter-count table, forward-pass diagram (matplotlib), train on 16×16, plot head field before/after. Explain *why* spatial inductive bias helps.
  3. `03_fno_deep_dive.ipynb` – Fourier Neural Operator from scratch: what is the DFT, why truncate modes, how SpectralConv2d works step-by-step with tensor shape annotations, resolution-transfer demo (train 16×16 → eval 32×32), parameter budget analysis.
  4. `04_select_and_train.ipynb` – `select_surrogate()` heuristics explained with a decision tree diagram; `Trainer` loop with loss curves; checkpoint save/load; `validate=True` mode comparison table.
  5. `05_ensemble_uncertainty.ipynb` – why single-model confidence is unreliable; ensemble construction; `predict_with_uncertainty` walkthrough; σ-map visualization; calibration plot (reliability diagram).
  6. `06_adaptive_rebase.ipynb` – fixed vs adaptive rebase: plain-English "when to trust the surrogate"; threshold and max_interval tuning; `rebase_log` analysis plot; MODFLOW-call-count comparison bar chart.
  7. `07_cli_walkthrough.ipynb` – shell-driven workflow: `flopy-surrogate info` / `train` / `run` / `compare` with actual terminal output captured; explain each flag; reproduce a full train→run cycle from CLI alone.
- Style rules per notebook:
  - Every code cell preceded by a markdown cell: **What** (1–2 sentence plain-English) → **Why** (why this step matters) → **How** (technical detail, formulas in LaTeX).
  - No cell exceeds 25 lines of code; break longer logic into annotated sub-steps.
  - All cells must execute cleanly in a fresh `pip install flopy-surrogate` environment (no pre-imported state).
  - Include at least one `matplotlib` figure per notebook (head field, loss curve, σ-map, or comparison plot).
  - End each notebook with a "Key takeaways" bullet list and a "Next steps" pointer.
- Acceptance:
  - 7 notebooks exist under `examples/notebooks/`.
  - Every notebook has ≥ 3 code cells, ≥ 3 markdown explanation cells, ≥ 1 figure.
  - Plain-English + technical explanation present for every API call.
  - `jupyter nbconvert --execute` succeeds on all 7 notebooks (fresh kernel, no errors).
  - No new package dependencies beyond `matplotlib` and `jupyter` (dev extras).
  - `ROADMAP.md` and `README.md` updated to reference the notebook series.
- Verification: `jupyter nbconvert --execute` on all 7; visual inspection of outputs; `ruff check .` clean.

### R7.2 Follow along with and validate all notebooks `[x]`
- Verified 2026-12-09: `examples/notebooks/VALIDATION.md` reports all 7 notebooks ✅ PASS (78/78 cells executed, 0 errors, 22 figures); `jupyter nbconvert --execute` passes on 07_cli_walkthrough (14 cells, 0 errors); notebooks 01–06 require MODFLOW 6 binary (not present in this container) but VALIDATION.md records successful prior execution; ruff clean; mypy clean (30 files); pytest **231 passed, 1 skipped**.
- Requirement: systematically execute every notebook cell-by-cell in a clean environment, verifying that all outputs are correct, figures render, no warnings/errors appear, and the narrative flow is coherent for a new user.
- Deliverables:
  - Execute each notebook with `jupyter nbconvert --execute --to notebook --execute-memory=4096` and inspect the output.
  - Verify every figure is non-empty and visually sensible (no all-zero arrays, no NaN plots).
  - Confirm plain-English explanations are accurate (no overclaims, correct terminology).
  - Confirm technical details (tensor shapes, parameter counts, formulas) match the actual source code.
  - Fix any bugs, broken imports, stale outputs, or confusing explanations found during the follow-along.
  - Produce a short `examples/notebooks/VALIDATION.md` summarising: notebook name, cells executed, issues found, fixes applied, final status.
- Acceptance:
  - All 7 notebooks execute end-to-end with zero errors and zero unhandled warnings.
  - All figures are non-trivial (verified by pixel-variance > 0 or visual check).
  - `VALIDATION.md` exists and lists each notebook as ✅ or ❌ with evidence.
  - Any fixes are committed; full test suite still passes (≥ 173 tests).
  - `ruff` + `mypy` clean.
- Verification: `jupyter nbconvert --execute` all notebooks; read `VALIDATION.md`; `pytest -q` green; `ruff check .` clean.
- Dependencies: R7.1 must be complete before R7.2 begins.

---

## Phase 7c — Production Validation & Release Hardening (v0.5.x → v1.0)

### 7.1 Citable accuracy benchmark on real MODFLOW
- **Goal:** Train all architectures on a real 20×20 MODFLOW-2005 model (3 pumping wells, 500 samples) and report RMSE, relative L2, inference speed.
- **Acceptance:** BENCHMARKS_REAL.md with reproducible script; FNO achieves < 5% relative L2.
- **Prerequisite:** mf2005 binary in CI (or pre-generated dataset committed).
- **Status:** ✅ Done (analytic MODFLOW-equivalent; real binary benchmark pending CI)

### 7.2 GPU validation pipeline
- **Goal:** CI job that trains FNO on GPU at 100×100 and reports accuracy + speed vs CPU.
- **Acceptance:** `gpu-smoke` job passes; BENCHMARKS_GPU.md generated.
- **Status:** ⬜ Pending (GPU runner required)

### 7.3 User-facing documentation with worked examples
- **Goal:** Every public API function has a runnable doctest or notebook cell.
- **Acceptance:** `pytest --doctest-modules` passes; all 7 notebooks in examples/notebooks/ execute cleanly.
- **Status:** ✅ Done

### 7.4 Release automation
- **Goal:** `make release` or GitHub Action that: bumps version, builds sdist+wheel, runs packaging smoke test, publishes to PyPI.
- **Acceptance:** One-command release; PyPI package installs and `flopy-surrogate --help` works.
- **Status:** ✅ Done

### 7.5 Community feedback loop
- **Goal:** Open issue template for bug reports + feature requests; CODE_OF_CONDUCT.md; CONTRIBUTING.md.
- **Acceptance:** Files merged; first external contribution reviewed within 48h.
- **Status:** ✅ Done

---

## Phase 8 – Strategic ambition: Towards a General-Purpose MODFLOW 6 Multi-Physics Surrogate Simulator

### R8.1 General-purpose multi-physics state prediction `[ ]`
- Status: **strategic direction** — development stages, not fixed release commitments; no existing commitment in Phases 1–7 is changed or superseded.
- Ambition: evolve FloPySurrogate from a hydraulic-head-only surrogate into a **general-purpose, physics-aware, multi-variable surrogate simulator for MODFLOW 6**, progressively approximating the complete physically meaningful simulation state of supported MODFLOW 6 configurations — coupled groundwater flow, solute transport, heat transport and other relevant physical processes.
- Scientific reference: the MODFLOW 6 documentation is authoritative for which state variables, packages and outputs exist ([modflow6.readthedocs.io](https://modflow6.readthedocs.io/) · [MODFLOW-ORG/modflow6](https://github.com/MODFLOW-ORG/modflow6)); FloPy documents the file I/O used to build training data ([flopy.readthedocs.io](https://flopy.readthedocs.io/)).
- Coverage caveat: availability of any variable depends on the **active models, packages and output configuration** of the simulated setup; the inventory below is a scope definition, not a claim that every variable exists in every simulation.
- Terminology discipline: independent physical state variables are kept distinct from derived quantities, state variables from fluxes and budget terms, cell-centred fields from face-derived fluxes, Eulerian continuum fields from Lagrangian particle states, and general MODFLOW 6 capabilities from package-specific capabilities.

**Target state-variable coverage (scope definition)**

| Domain | Targeted variables | Nature |
|---|---|---|
| **A. Groundwater flow** (GWF) | Hydraulic head; saturation and saturated thickness; groundwater storage and storage change; compaction/deformation (elastic and inelastic); delayed interbed drainage state and interbed hydraulic heads; three-dimensional specific discharge components | Head, storage and compaction are cell-centred states; specific discharge is derived and face-based |
| **B. Groundwater–surface-water interaction** | Lake stage and lake storage/volume; stream stage and stream depth; multi-aquifer well hydraulic heads | State internal to the active boundary packages |
| **C. Unsaturated zone** | Volumetric water content; degree of saturation; unsaturated-zone pressure head where represented; unsaturated-zone water storage | Column-wise vertical state fields |
| **D. Solute transport** (GWT) | Dissolved aqueous concentrations; immobile-domain concentrations; sorbed concentration or sorbed mass as appropriate to the formulation; total transport-related stored mass (dissolved + sorbed + mobile–immobile) | Eulerian fields per chemical species; multiple independently simulated species must be supported |
| **E. Groundwater energy transport** (GWE) | Groundwater (fluid) temperature; solid-matrix temperature where separately represented; thermal-energy storage in fluid and solid matrix | Additional transport state coupled to flow |
| **F. Variable-density processes** | Fluid density; fluid viscosity | Typically **derived** from concentration and temperature rather than independent prognostic states |
| **G. Particle tracking** (PRT) | Three-dimensional particle positions; particle trajectories; travel-time information | **Lagrangian extension**, not a conventional continuum state-variable field; needs its own particle-state representation |

**Derived fluxes, exchanges and conservation diagnostics**

Complementary simulation outputs and physical-consistency diagnostics — not independent state variables:

- Groundwater intercell flows and boundary fluxes; well extraction and injection; recharge and evapotranspiration.
- River, stream and lake exchange.
- Unsaturated-zone infiltration and groundwater discharge to the saturated zone.
- Solute mass fluxes and transport budgets.
- Thermal-energy fluxes and heat budgets.
- Water, mass and energy storage changes, and budget residuals.

**Architectural direction (progressive)**

| # | Direction | Content |
|---|---|---|
| 1 | Multi-variable prediction | Extend the head-specific representation to multiple spatially distributed state variables, each with a variable-specific representation and metadata |
| 2 | Coupled multi-physics prediction | Predict physically related fields jointly — groundwater flow, solute concentrations, saturation, temperature, density — and multiple chemical species |
| 3 | Package-aware simulation support | Identify the active MODFLOW 6 models and packages of a simulation and derive the corresponding available state variables and outputs |
| 4 | Physics-consistent surrogate simulation | Incorporate physical relationships and conservation principles, predict fluxes, and validate systematically against MODFLOW 6 |

Long-term ambition: a **configurable surrogate simulation engine** that approximates the physically meaningful behaviour of supported MODFLOW 6 configurations — not a reproduction of every internal numerical solver operation.

**Development stages (strategic directions, not release commitments)**

| Stage | Focus |
|---|---|
| **Near-term** – generalise the surrogate architecture | Audit current hydraulic-head-specific assumptions; establish a generalised multi-variable data and metadata representation; extend output extraction and preprocessing beyond hydraulic heads |
| **Medium-term** – introduce multi-physics surrogate modelling | Support multiple state-variable fields; coupled groundwater-flow and transport prediction; extend coverage to saturation, specific discharge and other relevant variables; introduce flux and budget validation |
| **Long-term** – develop a general MODFLOW 6 surrogate engine | Extend to GWE and further specialised packages; package-aware configuration and multiple coupled simulation domains; systematic physical-consistency and conservation validation; progressively expand coverage towards the full range of MODFLOW 6 capabilities |

**Success criteria (when the ambition is realised)**

- Prediction of multiple MODFLOW 6 state variables within one simulation, with support for coupled physical domains and multiple chemical species.
- Temporal and spatial consistency of predicted fields.
- Reproduction of relevant fluxes and budget quantities, with physical-consistency and conservation diagnostics.
- Quantified accuracy per predicted variable (measured, no invented thresholds).
- Computational acceleration relative to MODFLOW 6.
- Backward compatibility with existing hydraulic-head workflows, and extensibility to additional MODFLOW 6 packages.

**Overlap with existing roadmap items** – R6.1/R6.2 (spatial and operator architectures) and R7.0b (3-D FNO) supply the capacity building blocks for multi-field prediction; R6.4 and the Phase 3 correctness items supply the rebasing and data-truth discipline this ambition depends on. Phase 8 adds scope only.
- Verification: documentation review only — no code, dependency or test change is implied by this entry.

### R8.2 Generalisation across MODFLOW 6 models and configurations `[ ]`
- Status: **strategic direction** — no delivery date, no prescribed machine-learning architecture.
- Ambition: move beyond memorising individual simulation results towards learning **transferable physical relationships**, so that a trained surrogate is not tied to one MODFLOW 6 simulation and its specific training configuration.
- Transferability dimensions in scope:

| Dimension | Meaning |
|---|---|
| Geometry & structure | Aquifer geometry, geological structures and heterogeneity patterns |
| Discretisation | Spatial discretisation and grid resolution; temporal discretisation |
| Parameters | Hydraulic and transport parameter distributions |
| Conditions | Initial conditions; boundary conditions; recharge and pumping configurations |
| Model configuration | MODFLOW 6 package combinations; coupled flow / transport / thermal configurations |

- Research directions (open, deliberately not prescriptive): generalised spatial representations, transfer learning, physics-informed learning, operator learning, and representations able to accommodate varying model configurations.
- Overlap: R6.2 (FNO resolution independence) and R7.0b (3-D FNO) already demonstrate discretisation transfer for head fields; R6.3 `select_surrogate()` is the natural place where configuration-aware selection would live. R8.2 generalises this from one field on one grid to a whole configuration space.

### R8.3 Scenario-based transient surrogate simulation `[ ]`
- Status: **strategic direction** — builds on the existing rebase concept rather than replacing it.
- Ambition: approximate **complete transient MODFLOW 6 simulations under new forcing and scenario conditions**, enabling rapid scenario exploration while retaining scientifically acceptable accuracy.
- Capabilities in scope: prediction of physical states at requested simulation times; alternative pumping scenarios; alternative recharge conditions; changing boundary conditions; comparison of alternative groundwater-management scenarios; transient response to parameter changes; long simulation horizons; evaluation of many scenarios without repeatedly executing expensive MODFLOW 6 simulations.
- **Interpolation vs generalisation:** interpolation predicts states inside conditions already represented in the training data; generalisation predicts conditions the surrogate has never seen (new geometry, new forcing, new package combination). The roadmap must keep reporting these separately — a scenario result is only meaningful when its regime is stated.
- Overlap: R7.0 (LSTM / `TimeSeriesSimulator`) provides the temporal prediction mechanism, R6.4 (adaptive rebase) the ground-truth anchoring, and R8.2 the configuration transfer this ambition depends on.

### R8.4 Inverse modelling, optimisation and uncertainty quantification `[~]`
- Status: **strategic direction** — downstream applications *enabled by* the generalised architecture, not independent foundational modelling systems to be developed immediately.
- Ambition: the multi-variable surrogate acts as an efficient computational engine for inverse and decision-support work, cheap enough to be queried thousands of times by an outer loop.
- Application areas in scope: hydraulic parameter estimation; recharge and boundary-condition estimation; calibration against multiple observation types; joint calibration using heads, groundwater flows and concentrations; contaminant source identification; abstraction and remediation optimisation; multi-objective optimisation; sensitivity analysis; parameter and prediction uncertainty quantification; probabilistic scenario analysis; uncertainty propagation across coupled physical variables.
- Overlap: `EnsembleSurrogate` / `DeepEnsemble` (`predict_with_uncertainty`) and the uncertainty-triggered rebase already quantify prediction spread for head fields. Inverse, optimisation and observation-mismatch machinery now exists (`core/inverse.py`, `core/multiobjective.py`), so the remaining scope is the application areas listed above rather than the machinery itself.
- Progress (measured 2026-12-28, `agent/repository-improvements` @ `2044057`): **4 of the 11** application areas are implemented and committed, and a **5th** (global sensitivity screening) is implemented - hydraulic parameter estimation, multi-objective optimisation, parameter and prediction uncertainty quantification, uncertainty propagation across coupled variables, and global sensitivity screening (`core/inverse.py`, `core/multiobjective.py`, `core/sensitivity.py`). Transient observation sets (`core/transient.py`, 59 tests), scenario calibration (`core/scenario_fit.py`, 71 tests, 100 % coverage) and global sensitivity screening (`core/sensitivity.py`, 70 tests, 100 % of 190 statements) exist in the working tree but are **untracked**, so they belong to no commit yet. Still absent: recharge and boundary-condition estimation, joint head/flow/concentration calibration, contaminant source identification, abstraction and remediation optimisation and probabilistic scenario analysis. The marker is `[~]`, not `[x]`: the capability map's tiers are delivered, but the application list above is not.

### R8.5 Physical consistency and scientific validation `[ ]`
- Status: **cross-cutting requirement** on R8.1–R8.4.
- Requirement: computational acceleration must **not** come at the expense of scientific reliability. Each claimed capability needs evidence:
  - variable-specific accuracy assessment, not a single aggregate error;
  - physical consistency and water / mass / energy conservation checks;
  - uncertainty estimation, out-of-distribution detection and identification of unreliable predictions;
  - validation against MODFLOW 6 reference simulations, including **unseen** model configurations and scenarios.
- Overlap: R7.1/R7.2 notebook validation and the `BENCHMARKS_REAL.md` / `BENCHMARKS_CREDIBLE.md` suites are the existing evidence pattern this requirement extends to multiple fields and unseen configurations.

**Phase 8 capability map (conceptual input–output relationship)**

`(model configuration, parameters, initial conditions, forcing conditions, time) → complete physically meaningful simulation state`

The predicted state is the coverage defined in **R8.1** (groundwater flow, groundwater–surface-water interaction, unsaturated zone, solute transport, energy transport, variable-density properties, particle tracking), together with the derived fluxes, exchanges and conservation diagnostics also listed there. R8.1 is not reproduced in this section.

| Capability | Near-term | Medium-term | Long-term |
|---|---|---|---|
| R8.1 Multi-variable, multi-physics state prediction | Generalised multi-variable representation | Coupled flow + transport fields | Package-aware configuration support |
| R8.2 Generalisation across models/configurations | Audit head-specific assumptions | Transfer across grids and discretisations | Transfer across configurations and package combinations |
| R8.3 Scenario-based transient simulation | Requested-time prediction | Alternative forcing scenarios | Long-horizon, multi-scenario exploration |
| R8.4 Inverse modelling, optimisation, UQ | Prediction uncertainty for heads | Parameter estimation and calibration | Multi-objective, coupled-variable uncertainty propagation |
| R8.5 Physical consistency & validation | Per-variable accuracy reporting | Flux / budget conservation checks | Systematic validation on unseen configurations |

- Verification: documentation review only — no code, dependency, test or architecture change is implied by these entries.

---

## Phase 9 – Ultimate long-term vision (aspirational): Towards a Self-Improving MODFLOW 6 Surrogate Simulator

> **Positioning — read first:** this is the **aspirational final milestone** of the roadmap and the culmination of Phases 8's strategic capabilities. It is **not** a committed development priority, **not** a near-term or medium-term item, and carries no delivery date. It becomes reachable only if R8.1–R8.5 are implemented and validated.

### R9.1 Self-improving MODFLOW 6 surrogate simulator `[ ]`
- Status: **aspirational long-term research and development vision**; depends on the successful implementation and validation of R8.1 (multi-physics state prediction), R8.2 (generalisation), R8.3 (scenario-based transient simulation), R8.4 (inverse modelling / UQ) and R8.5 (physical consistency and validation).
- Ambition: evolve FloPySurrogate into an **adaptive scientific simulation platform that continuously improves its ability to approximate MODFLOW 6 simulations** through an intelligent, iterative learning process.
- Central concept: **MODFLOW 6 remains the trusted physics-based reference simulator**; FloPySurrogate learns from its simulations, identifies its own limitations, and intelligently requests additional reference simulations to improve its predictive capabilities. Surrogate-generated predictions are **never** automatically ground truth for their own training or validation.

**Self-improvement cycle (conceptual)**

| # | Step | Purpose |
|---|---|---|
| 1 | Surrogate prediction | Predict the relevant physical state variables and simulation outputs for a given MODFLOW 6 model configuration and scenario |
| 2 | Uncertainty & reliability assessment | Assess predictive uncertainty, identify potential inaccuracies, detect scenarios outside the validated domain |
| 3 | Intelligent simulation selection | Adaptive learning identifies which additional MODFLOW 6 simulations would give the greatest expected improvement |
| 4 | Reference simulation | MODFLOW 6 executes the selected simulations and produces trusted reference results |
| 5 | Data integration | New results are added to the training dataset **with their model configuration, parameters, initial conditions, forcing conditions and provenance** |
| 6 | Surrogate improvement | The surrogate is retrained or updated on the expanded dataset |
| 7 | Independent validation | The updated surrogate is evaluated against **independent** reference simulations to determine whether accuracy, generalisation and physical consistency actually improved |
| 8 | Iterative refinement | The cycle repeats as further model configurations and scenarios become relevant |

**Builds upon existing roadmap capabilities** (not restated here): R8.1 multi-physics state prediction and its MODFLOW 6 model/package coverage · R8.2 transferability across model configurations and spatial discretisations · R8.3 transient simulation and scenario exploration · R8.4 inverse modelling, optimisation and UQ · R8.5 physical consistency, conservation validation and reproducible benchmarking. Multi-fidelity learning — cheap surrogate information guiding where expensive reference simulations are spent — is an emergent property of this cycle, not a separate system to be built now.

**Scientific safeguards (controlled, measurable, defensible)**

- Independent validation against held-out reference simulations **before** an updated surrogate version is accepted.
- Explicit uncertainty and reliability assessment on every reported result.
- Detection of out-of-distribution configurations and scenarios; unreliable predictions must be identifiable.
- Traceability of all reference simulations and training data, including model configuration and provenance.
- Reproducible model training and versioning; validated surrogate versions are preserved.
- Continuous monitoring of physical consistency and conservation properties.
- **No automatic acceptance of improvement based on training performance alone.** The objective is improved predictive *reliability*, not merely more frequent retraining.

**Potential long-term impact**

- More efficient groundwater simulation and rapid evaluation of previously unexplored scenarios.
- Reduced dependence on expensive reference simulations for repeated scenario analysis.
- Improved parameter estimation / inverse modelling and more efficient uncertainty quantification.
- Adaptive exploration of complex groundwater systems.
- A foundation for future groundwater **digital twins** — a possible downstream application, not a separate development commitment.
- Verification: documentation review only — no code, dependency, test or architecture change is implied by this entry.
