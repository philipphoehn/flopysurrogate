# Changelog

## [Unreleased]

### Added

- **Roadmap R8.1 -- generalised multi-variable state** (`src/flopy_surrogate/core/state.py`, `src/flopy_surrogate/core/multivariate.py`):
  - `StateSpace` / `VariableSpec` declare several physical state variables (size, shape, units, owning MODFLOW model) and pack/unpack them into the existing flat state-vector contract.
  - `MultiVariableState` is a validated, defensively-copied snapshot with per-variable field access.
  - `MultiVariablePredictor` trains one sub-network per variable over a shared input, keeps them in a `ModuleDict` so checkpoint keys carry the variable name, and round-trips through `architecture_config()` / `from_config()`. Architecture overrides are registered names (JSON-serialisable), and `arch_kwargs` are validated against each sub-network's real signature so a mismatch reports the variable, architecture and offending keys instead of an opaque `TypeError`.
  - `MultiVariableDataset` validates training arrays against the declared layout and can build consecutive state pairs.
  - `head_state_space()` gives the single-head special case, so a one-variable space reproduces the existing head-only behaviour exactly.
  - `per_variable_metrics` reports MAE, RMSE, maximum absolute error and Nash-Sutcliffe efficiency per variable instead of one blended score; `nse` is `nan` when the target has near-zero variance.
  - All seven names are exported from the package root, documented in `docs/api.md`, and covered by `tests/test_state.py` and `tests/test_multivariate.py`.
  - New tutorial `docs/tutorials/multi_variable.md` with a nav entry.
- **Roadmap R8.2 -- cross-discretisation transfer** (`src/flopy_surrogate/core/transfer.py`):
  - `resample_state` interpolates a flat state vector between 2-D `(nrow, ncol)` or 3-D `(nlayer, nrow, ncol)` grids, with rank-appropriate modes: `linear`/`cubic` for both ranks, and the rank-specific aliases rejected for the wrong one.
  - `grid_capability` reports `exact` (spectral operators re-evaluated on the target grid), `resample` (native grid plus post-interpolation) or `unsupported`, based on a new `field_grid()` declaration on the models rather than on internal attribute sniffing.
  - `predict_on_grid` combines the two, validating grids before doing work, running in `eval` mode under `torch.no_grad()` and restoring the caller's training mode even when it raises.
  - `field_grid()`, `native_grid()`, `min_grid()` and `forward_at_grid()` are exposed on the models; `CNNHeadPredictor` is now honestly `unsupported` because it flattens to a dense vector despite a field-sized `out_dim`.
  - Exported from the package root and `flopy_surrogate.core`, documented in `docs/api.md`, covered by `tests/test_transfer.py`, and explained in the new `docs/tutorials/cross_grid.md` tutorial.
- **Roadmap R8.3 -- scenario-based transient simulation** (`src/flopy_surrogate/core/scenario.py`):
  - `ForcingSchedule` holds user-controlled stresses over a `StateSpace`, one row per timestep, validating that every parameter variable is supplied and that each array is 1-D or 2-D with the declared width. Stored arrays are copies, so a caller's buffer cannot be rewritten afterwards. `at_step` clamps to the final row and broadcasts single-row arrays, so a rollout longer than the schedule holds the last forcing constant. `to_dict` / `from_dict` round-trip a schedule.
  - `TrainingEnvelope` records the per-element forcing range seen during training. `from_trajectories` measures it from packed training trajectories, validating rank, width and that at least one frame is present, so the envelope cannot silently be measured over the wrong axis.
  - `classify_regime` labels a scenario `interpolation`, `extrapolation` or `mixed` against the envelope, decided per variable and per step. Without an envelope it reports `extrapolation` rather than trusting an unmeasured distribution.
  - `rollout` integrates a surrogate forward under a schedule: the model is queried each step, the parameter slice of its output is replaced by the prescribed forcing (never predicted), and the result becomes the next state. An optional `env` anchors the rollout to reference output every `horizon` steps, reusing the adaptive-rebase concept at scenario scale. Anchoring is best effort: a failing environment or an unusable result is logged and recorded as not rebased instead of aborting the scenario.
  - `ScenarioResult` carries the predicted states, the stated regime and the anchoring log, with `trajectory` stacking every step per variable and `n_rebases` counting successful anchors.
  - A simulation-time axis (`times=` on `ForcingSchedule`) implements the roadmap's "prediction of physical states at requested simulation times": the axis may be non-uniform, must be finite and strictly increasing with one entry per step, and round-trips through `to_dict` / `from_dict` (payloads written before the axis existed still load). `rollout` propagates it, and `ScenarioResult.state_at_time` interpolates linearly between bracketing timesteps while `time_span` reports the simulated window. Out-of-range queries raise instead of clamping, so an unmeasured period is never presented as a prediction.
  - Ground-truth vectors are accepted at state width or full packed width, and a tuple result has its first element used.
  - Exported from the package root and `flopy_surrogate.core`, documented in `docs/api.md`, covered by `tests/test_scenario.py` (140 tests, 100% statement coverage of the new module), and explained in the new `docs/tutorials/scenario.md` tutorial with a nav entry.
- **Roadmap R8.4 -- inverse modelling, optimisation and uncertainty quantification** (`src/flopy_surrogate/core/inverse.py`):
  - `Observation` / `ObservationSet` bind measured values to packed-state offsets over a `StateSpace`, each carrying a weight. Offsets and weights are filled by the same cursor, so a Jacobian row always pairs with the weight that belongs to it. `per_variable` reports the fit separately for every observed variable on the weighted residual, because one aggregate misfit is dominated by whichever variable carries the largest residual.
  - `FreeParameter` / `CalibrationSpace` declare the unknowns: a variable, the bounds of one cell and an initial guess. `spans()` reports where each unknown lives inside the packed state and `apply()` assembles a packed vector with the unknown slices replaced, so the unknown vector is generally shorter than the state vector.
  - `Calibrator` runs projected gradient descent with backtracking on the objective ``0.5 * sum(weighted residual ** 2)``, projecting into the bounds and halving the step until it genuinely improves, so a reported derivative always matches the perturbation that produced it.
  - `CalibrationResult` carries the calibrated vector, the misfit **measured at that vector**, the per-variable fit, the iteration count and the stopping reason. `converged` is a *relative* criterion -- improvement below ``tol`` relative to the misfit so far -- so a run can reach a tiny misfit and still report ``converged=False``; `message` says why the run stopped.
  - `Calibrator.jacobian` takes central finite differences of the model output with respect to each unknown at ``2 * size + 1`` forward passes, restricted to the observation offsets when requested. Steps are clipped into the bounds and a one-sided difference uses the step actually taken.
  - `Calibrator.estimate_posterior` returns the covariance from the weighted Gauss-Newton Hessian ``diag(w)^T J^T J diag(w)`` with a ridge relative to ``max(diag(H))`` and `pinv`, so a rank-deficient problem degrades instead of raising. Observation weights are part of the Hessian, so a trusted observation genuinely tightens the posterior: variance scales as ``1/w^2`` and one-sigma spread as ``1/w``.
  - `Calibrator.propagate` pushes that covariance through the sensitivity of the whole predicted state, returning a `PredictionUncertainty` with the mean state, one-sigma spread, parameter covariance and the spread split per variable. The state sensitivity is unweighted, so spread follows the covariance instead of being rescaled a second time. Negative `pinv` diagonals are clamped, so an unresolvable direction reports zero spread rather than ``nan``.
  - `calibrate` is the one-call form and returns a `CalibrationResult`.
  - Exported from the package root and `flopy_surrogate.core`, documented in `docs/api.md`, covered by `tests/test_inverse.py` (203 tests, 100% statement coverage of the new module), and explained in the new `docs/tutorials/inverse.md` tutorial with a nav entry.
- **Roadmap R8.4 -- multi-objective tier on top of `ObservationSet`** (`src/flopy_surrogate/core/multiobjective.py`):
  - `Objective` binds a name to an existing `ObservationSet` with a trade-off weight, so multi-objective work reuses the single-objective observation machinery instead of duplicating it. `measurements` is an alias of `observations`, and an objective weighted to zero still measures, so it stays comparable when ranking a front.
  - `MultiObjectiveProblem` holds several objectives over **one** state space and enforces that sharing by identity, so a structurally different space is rejected rather than silently reinterpreted. An empty problem, duplicate names, non-finite and negative weights all raise.
  - `scalarised` concatenates every objective's observations and rescales each by the square root of its weight, so the solver's ``0.5 * sum(weighted residual ** 2)`` reproduces the per-objective misfits exactly. `scalarised_misfit` is therefore the lambda-weighted sum of the unweighted misfits, asserted against a manual concatenation.
  - `MultiObjectiveCalibrator` fits the shared unknown vector at a chosen weight vector by reusing `Calibrator`, reachable per call through `solver()`, so the single-objective machinery stays available underneath. The state space and problem are validated at construction; hyperparameters are not, which the tests state explicitly.
  - `ParetoPoint` carries the weights, the fitted vector, the **unweighted** misfits measured at that vector, and the scalarised objective the solver actually descended. They are separate fields because the ratio between them depends on the weights and the residuals, so neither can be derived from the other.
  - Dominance is strict: a point never dominates itself, `dominates` is never symmetric, and it rejects a foreign point or one measured over a different objective set. `non_dominated` preserves production order and keeps both members of an equal pair rather than picking one.
  - `scan_pareto` walks the integer simplex at `steps` per objective, giving ``C(steps + n - 1, n - 1)`` weight vectors, and refuses a grid larger than a ceiling. The returned `MultiObjectiveSweep` keeps every point including those that did not converge, while `front` is a computed view rather than the stored list, so a clean-looking front cannot hide unfinished work.
  - `propagate_coupled` pushes the scalarised parameter covariance through the predicted state and splits the resulting spread per variable, returning a `CoupledUncertainty` that keeps the **off-diagonal** covariance instead of treating correlated unknowns as independent. `spread(variable)` reports one entry per element of a named variable and rejects an unknown one.
  - `to_dict` on both result types is JSON-safe and omits `per_variable` and `result`, which are computed or reconstructed; the dictionaries are deliberately not symmetric with the dataclass fields.
  - Exported from the package root and `flopy_surrogate.core` (9 names), documented in `docs/api.md`, covered by `tests/test_multiobjective.py` (91 tests, 100% statement coverage of the new module), and explained in the new `docs/tutorials/multi_objective.md` tutorial with a nav entry.
- **Roadmap R8.5 -- physical consistency and scientific validation** (`src/flopy_surrogate/core/consistency.py`):
  - `check_budget_closure` verifies a declared mass-balance identity per timestep, reporting the residual, the relative residual against a per-step or caller-supplied reference magnitude, and the worst violation. When every reference magnitude is zero the ratio is undefined, so the verdict is `unassessed` and `worst` is `nan` -- a balance that carries no evidence is never reported as conservation.
  - `check_accuracy` measures MAE, RMSE, maximum absolute error and Nash-Sutcliffe efficiency per variable via `per_variable_metrics`, then judges each against a caller-stated bound. A scalar bound is expanded across every variable; a mapping bound may be partial, leaving the remaining variables `unassessed`. Without any tolerance the accuracy is measured but not judged, and a bound naming an unknown variable raises rather than being ignored.
  - `check_error_vs_spread` scores a quoted prediction spread against the error actually made, giving `z = |predicted - actual| / spread` per element. The verdict keys on `mean_z`; `max_z` and `share_exceeding` are reported for diagnosis but do not gate it, so a single wild cell in a large state cannot fail the check on its own. A non-positive spread raises instead of scoring, because "zero uncertainty" is not a claim the check can evaluate.
  - `ConsistencyReport` holds whichever checks were actually run. A missing check is `None`, never a pass, and `ok` is true only when every check that ran passed -- an empty report is not `ok`, so absence of evidence is not evidence of consistency.
  - `CHECK_PASSED` / `CHECK_FAILED` / `CHECK_UNASSESSED` and the `VERDICTS` taxonomy are exported. Non-finite measurements serialise as `null`, so `json.dumps(..., allow_nan=False)` succeeds instead of emitting the bare `NaN` token that strict parsers reject.
  - Exported from the package root and `flopy_surrogate.core` (11 names), documented in `docs/api.md`, covered by `tests/test_consistency.py` (77 tests, 100% statement coverage of the new module), and explained in the new `docs/tutorials/consistency.md` tutorial with a nav entry.
- Published roadmap page `docs/roadmap.md` with an mkdocs nav entry and a "Strategic direction" note on the docs landing page.
- Four tutorials: ensembles and uncertainty, time-series/LSTM, 3-D FNO surrogates, and the command-line interface.
- `docs` CI job running `mkdocs build --strict`, plus `make docs-build` / `make docs-serve` targets and repository metadata in `mkdocs.yml`.
- Documentation drift checks (`tests/test_docs_snippets.py`) that validate every Python snippet in `docs/` against real imports and signatures.
- Dynamic doctest discovery across all source modules containing examples (`tests/test_doctests.py`).

### Changed

- Roadmap phase headings disambiguated: the three sections that all carried the number 7 are now `Phase 7a`, `Phase 7b` and `Phase 7c`. Item IDs are unchanged, so `R8.1`–`R8.5` and `R9.1` keep their numbers.

### Fixed

- Broken doctest examples in `src/flopy_surrogate/__init__.py` and `src/flopy_surrogate/core/ensemble.py` (undefined names, and a quick start whose tensor dimensions could never run).
- Incorrect API usage in tutorial prose (`budget=` → `budget_params`, `LSTMSurrogate(in_dim=)` → `input_size`, `EnsembleSurrogate(n_members=)` → `n_models=`).

## [0.5.1] - 2026-12-09
### Changed
- All 7 example notebooks re-trained on real MODFLOW 6 head fields (20×20 aquifer, two pumping wells, river boundaries, log-normal K) and shipped with trained models - evidence in `examples/notebooks/VALIDATION.md`
- Version bumped to 0.5.1

### Added
- Real-physics benchmark suite (`BENCHMARKS_REAL.md`, `scripts/benchmark_analytic.py`, `tests/test_benchmark_real.py`)
- Doctest coverage for the public API (`tests/test_doctests.py`) plus `Examples` sections in core docstrings
- Project governance: `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, issue/PR templates, GitHub release workflow, `Makefile`

## [0.5.0] - 2026-12-08
### Added
- Credible multi-sample benchmarks (BENCHMARKS_CREDIBLE.md)
- CLI end-to-end integration test
- Performance profiling script
- Packaging smoke test in CI

### Changed
- Version bumped to 0.5.0

### Fixed
- 2 pre-existing test failures resolved

## [0.4.1] - 2026-12-08
### Added
- Head-field comparison panels in the 7-notebook series plus 6 flat-design SVG pictograms (`examples/notebooks/assets/`)
- MkDocs documentation site (`mkdocs.yml`, `docs/`: quickstart, architectures, adaptive rebase, API reference)
- Architecture benchmark suite (`BENCHMARKS.md`, `scripts/benchmark_architectures.py`, `scripts/benchmark_credible.py`)
- Modules not present in the 0.4.0 build: `jupyter.py`, `models/registry.py`, `train/pinn_loss.py`, `train/ddp.py` (25 → 29 source files, 10 → 20 test modules)

### Fixed
- Source fixes in `train/pinn_loss.py`, `models/registry.py`, `jupyter.py`

### Changed
- Version bumped to 0.4.1 (same-day follow-up release to 0.4.0: PyPI 15:23 vs 10:42)

## [0.4.0] - 2026-12-08
### Added
- FNO reduced-config scalability tests (100×100, 50×50)
- Parallel `generate_dataset` with `n_workers` parameter
- Unified 2D/3D `select_surrogate` with `dimension` and `nlayer` params
- MkDocs documentation site (tutorials + API reference)
- GPU smoke-test CI job (self-hosted, manual trigger)
- Empirical `select_surrogate` validation test
- Mixed-precision training support
- Multi-period transient simulation
- Architecture registry (`@register_arch`)
- Deep ensemble
- Physics-informed loss (PINN)
- Jupyter utilities
- DDP training scaffolding

## [0.3.0] - 2026-12-07
### Added
- FNO, FNO3D, LSTM architectures
- `select_surrogate` intelligent selection
- Adaptive rebase
- Ensemble uncertainty
- CLI (train, run, info)

## [0.2.0] - 2026-12-06
### Added
- CNN, U-Net, ResidualMLP architectures
- Base surrogate ABC
- SurrogateDataset
- Training loop
- Checkpointing (`core/checkpoint.py`), seeding utility, GitHub Actions CI, `ROADMAP.md`

> **Note:** `v0.2.0` exists only as a git tag. It was never published to PyPI, which goes straight from 0.1.1 to 0.3.0.

## [0.1.1] - 2026-12-04
### Added
- Initial MLP surrogate
- FloPyGroundwaterEnv
- Basic training/inference API

## [0.1.0] - 2026-12-04
### Added
- First PyPI release: `core/surrogate.py` (rebased simulation), `core/dataset.py`, `train/trainer.py`, `utils/plotting.py`
- `pyproject.toml` packaging (GPL-3.0-or-later), quickstart example, initial test suite

> **Note:** released from commit `1ba4536` without a git tag; tags start at `v0.2.0`.
