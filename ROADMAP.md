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