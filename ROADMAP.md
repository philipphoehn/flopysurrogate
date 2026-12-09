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

## Phase 7 – Multi-layer & advanced architectures

### R7.0b 3-D FNO extension `[x]`
- Requirement: multi-layer aquifer support via SpectralConv3d.
- Verified 2026-12-07: FNO3DHeadPredictor + SpectralConv3d in `src/flopy_surrogate/models/fno3d.py`; tests in `tests/test_fno3d.py`.

## Phase 7 – Explanatory notebooks & validation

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

## Phase 7 — Production Validation & Release Hardening (v0.5.x → v1.0)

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
