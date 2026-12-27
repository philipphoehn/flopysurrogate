# Improvement Execution Tracker

Resumable record of the repository quality remediation. Read this file, the git
history, the working tree and the latest test output before continuing work.

## Environment

| Item | Value |
|---|---|
| Branch | `agent/repository-improvements` |
| Base commit | `58cb9545a5ebc824ea71be8f5e9760f3a0544d8b` (`feat/r7.1-r7.2-notebooks`) |
| Interpreter | `/opt/venv/bin/python` 3.13.14 |
| pytest / ruff | 9.1.1 / 0.17.6 |
| Measured baseline | 2026-12-27 01:57 CET |

## Baseline gates (measured before any edit)

| Gate | Command | Result |
|---|---|---|
| Tests | `pytest tests/ -q` | 1033 passed, 2 skipped, exit 0 |
| Tests collected | `pytest --collect-only -q` | 1035 |
| Lint | `ruff check .` | exit 1, 76 errors (src 4, tests 72) |
| Types | `mypy src` | 4 errors in 3 files |
| Coverage | `pytest --cov=flopy_surrogate` | 99.56% (threshold 80) |
| CLI | `python -m flopy_surrogate --help` | works, v0.5.1 |

Unverified gates: `mkdocs build --strict` (mkdocs not installed in either runtime),
`python -m build` wheel smoke test (not executed).

## Golden baselines - immutable

These files and their acceptance thresholds must stay byte-identical. Never
regenerate, re-threshold or relax them to make a test pass.

| File | md5 |
|---|---|
| `BENCHMARKS.md` | `b196f72925af5f612c9006700150cf5f` |
| `BENCHMARKS_REAL.md` | `33296b1d7fbe7450a2f49fb8ab79b051` |
| `BENCHMARKS_CREDIBLE.md` | `d2b3c306e75f2d85e7bc6ea5f37d6a75` |
| `tests/test_benchmark_real.py` | `73367d45c68e483d440eb62d4b585620` |
| `scripts/benchmark_analytic.py` | `2b044d6226f3648b241950a19165b799` |
| `scripts/benchmark_credible.py` | `a6d57715bb126d2c904b6494cd6019eb` |

Acceptance assertions protected inside `tests/test_benchmark_real.py`:
`l2 < 0.60` for MLP/CNN/FNO (lines 107/118/129) and
`cnn_l2 < 0.40 or fno_l2 < 0.40` (line 146).

## Item status

| ID | Priority | Description | Status | Files | Validation |
|---|---|---|---|---|---|
| RQ-01 | Critical | Three imported source modules are untracked in git | Completed | `core/consistency.py`, `core/inverse.py`, `core/multiobjective.py` | all three staged; `core/__init__.py` imports all three, so a tracked checkout is importable |
| RQ-02 | Critical | `multiobjective.__all__` names undefined symbols; module orphaned | Resolved upstream | `core/multiobjective.py` | `__all__` now 11 names, 0 missing; star-import works; no edit made by me |
| RQ-03 | High | Lint gate red, blocks `make test` / `make release` | Completed (scoped) | `tests/test_coverage_100.py`, `pyproject.toml` | 0 errors in every file in scope; 9 errors remain in `tests/test_multiobjective.py` (out of scope) |
| RQ-04 | High | 4 mypy errors, one a reachable `None` crash | Completed | `core/scenario.py`, `core/transfer.py`, `core/consistency.py` | `mypy src` 0 errors/37 files; 306 tests pass; ValueError message unchanged |
| RQ-05 | High | Duplicate test classes silently drop tests from collection | Completed | `tests/test_coverage_100.py` | 2 dropped tests now collect; 120 pass, 1 skip |
| RQ-06 | Medium | mkdocs nav references untracked tutorial pages | Completed | `docs/tutorials/consistency.md`, `docs/tutorials/inverse.md` | both pages now staged, so nav resolves on a clean checkout |
| RQ-07 | Medium | README states test/coverage numbers that no longer exist | Completed | `README.md` | 5 stale claims replaced; 0 occurrences of 392/100%/25+ remain; 23 docs+doctest tests pass |
| RQ-08 | Medium | `ROADMAP.md` and `docs/roadmap.md` diverged | Not a defect | `docs/roadmap.md` | page declares `ROADMAP.md` the single source of truth and self-describes as a summary; intentional |
| RQ-09 | Low | CI installs no MODFLOW binary although tests touch env classes | Not a defect | `tests/test_mf6_env.py` | every test patches `subprocess.run`; docstring line 17 states this. No CI change warranted |
| RQ-10 | Low | Order-dependent skip in benchmark suite | Documented only | `tests/test_benchmark_real.py` | golden baseline, read-only. Skip guard at line 141 must not be altered |

## Blockers and evidence

### RQ-02 - concurrent writer on `core/multiobjective.py`

The file changed three times during the audit while no audit command was writing
to it: 538 lines (md5 `cabc454e`) at 00:55, 1243 lines (md5 `0434ba73`) at 01:43,
1469 lines (md5 `14474381`) then 1475 lines (md5 `f2df9735`) at 02:19. Definitions
appeared incrementally (`MultiObjectiveSweep`, `scan_pareto`, `CoupledUncertainty`).
Editing a live-written file would corrupt that work, so RQ-02 is quarantined until
the file is stable across repeated `md5sum` samples. Verified symptom on the
1243-line revision: `from flopy_surrogate.core.multiobjective import *` raised
`AttributeError: module ... has no attribute 'CoupledUncertainty'`.

## Resumption checklist

1. `git rev-parse --abbrev-ref HEAD` must be `agent/repository-improvements`.
2. Re-run `pytest tests/ -q` and compare against the baseline table above.
3. Re-run `md5sum` on the golden baseline table; any change is a hard stop.
4. Re-measure `ruff check .` and `mypy src` - the tree moves, so never trust the
   numbers in this file without re-measuring.
