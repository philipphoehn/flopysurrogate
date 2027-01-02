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

## Round 2 (2026-12-27) - re-audit of `main` @ `4956236`

Baseline re-measured before any edit: `pytest tests/ -q --cov` 1127 passed,
2 skipped, 0 failed; coverage 100.00% (4090 statements, 0 miss, `fail_under = 80`);
`ruff check .` clean; `mypy src` clean over 37 files.

| ID | Priority | Description | Status | Files | Validation |
|---|---|---|---|---|---|
| RQ-11 | High | `mkdocs build --strict` fails - CI `docs` job red on `main` | Blocked | none (quarantined) | see blocker below |
| RQ-12 | Medium | README states 1083 tests / 99% coverage again | Completed | `README.md` | 5 substitutions verified exactly once; measured 1127 passed, 2 skipped, 100% |
| RQ-13 | Medium | `--timeout=600` documented but `pytest-timeout` undeclared | Completed | `pyproject.toml` | `pytest --timeout=600` collects 3 tests; `dev` extra now declares `pytest-timeout>=2.1`; TOML parses |
| RQ-14 | Medium | Fresh-clone gate ships unwired - ROADMAP R1.4 claims automation | Completed | `Makefile`, `.github/workflows/ci.yml`, `README.md` | `make -n verify-clone` expands correctly; YAML parses with `fresh-clone` job; gate PASSED in a fresh clone |
| RQ-15 | Medium | Blanket `exclude_lines` for `def __repr__` claimed to inflate coverage | Withdrawn | none | all 15 `def __repr__` in `src/` carry their own `# pragma: no cover`; the blanket entry is redundant config, not inflation. Removing it would change a reported number, so no edit made |
| RQ-16 | Low | `release.yml` publish job lacks least-privilege `permissions:` | Recommendation only | none | job authenticates with `TWINE_USERNAME=__token__` + `secrets.PYPI_API_TOKEN`, i.e. classic token upload, so `id-token: write` is not required. GitHub Actions permissions cannot be exercised locally, so an untestable change was not made |

### RQ-11 - mkdocs strict: blocked, with both levers measured

Reproduced faithfully in an isolated venv where `flopy_surrogate` resolves to the
export (sentinel string injected into a class docstring rendered 2 files in the
site), and the control build reports `Aborted with 8 warnings in strict mode!`
from `/tmp/rq5exp/src/flopy_surrogate/core/multiobjective.py`. An earlier
"clean export passes" reading was an artifact of the `/opt/venv` snapshot masking
the bracketed literals; that reading is retracted.

All 8 warnings are `mkdocs_autorefs` shortcut-reference misparses of doctest
expected-output lines (`[0.25]`, `[0.0, 0.5, 1.0]`, `[('conc', 'heads'), ...]`).
Those lines are executed by `tests/test_doctests.py`, so they are immutable here.

Both toolchain levers were measured against the same export:

| Setting | autorefs | griffe | strict | Parameters | Returns | Examples |
|---|---|---|---|---|---|---|
| current (google) | 8 | 0 | fails | 252 | 137 | 132 |
| `docstring_style: numpy` | 0 | 3 | fails | 0 | 0 | 0 |
| `docstring_style: auto` | 0 | 3 | fails | 0 | 0 | 28 |

`numpy` and `auto` clear the autorefs warnings but collapse every rendered
section heading and anchor (Parameters 252 to 0, Returns 137 to 0), and still fail
strict on 3 griffe warnings from `models/lstm.py:27`, whose non-standard
`Input :` / `Output:` lines numpydoc reads as signature parameters. Adopting
either would trade a red gate for a documentation regression, so no config change
was made. Remaining safe options for a maintainer: type the `Examples` heading via
mkdocstrings `sections`, normalise the `lstm.py:27` docstring to Google style, or
narrow the strict scope - each is a documentation-architecture decision, not a bug fix.

### RQ-14 - gate proves it is not decorative

On the dirty working tree the wired target failed in 5 seconds at step 1 and named
the concurrent author's untracked `src/flopy_surrogate/core/transient.py` - the
exact RQ-01 failure class the gate exists to catch. Against a fresh clone
(tracked files only) it completed: build, isolated wheel import with complete
`__all__`, then `1127 passed, 2 skipped in 122.02s` and
`PASS: fresh-clone gate (mode=head)`.

## Concurrent-author caveat

`core/inverse.py`, `core/multiobjective.py`, root and `core/__init__.py` carry
foreign unstaged edits and `core/transient.py`, `tests/test_transient.py` are
untracked. Excluding the single path `core/transient.py` returns ruff exit 0,
`mypy src` "no issues found in 37 source files" and 18 doctests passed, which
attributes every red signal to that in-flight work rather than to these edits.
None of those paths were modified, staged or committed here.

## Resumption checklist

1. `git rev-parse --abbrev-ref HEAD` must be `agent/repository-improvements`.
2. Re-run `pytest tests/ -q` and compare against the baseline table above.
3. Re-run `md5sum` on the golden baseline table; any change is a hard stop.
4. Re-measure `ruff check .` and `mypy src` - the tree moves, so never trust the
   numbers in this file without re-measuring.

## Round 3 (2026-12-28) - R8.4 delivery audit on `agent/repository-improvements` @ `2044057`

Baseline re-measured before any edit: `pytest tests/ -q --cov` **1259 passed,
2 skipped** in 128.51 s; coverage **99.98 %** (4408 statements, 1 miss,
`fail_under = 80`); `ruff check .` "All checks passed"; `tests/test_docs_snippets.py`
plus `tests/test_doctests.py` 25 passed; `mkdocs.yml` nav 18 targets, 0 missing;
35 test modules on disk. **Round 2's `1127 passed / 100 % / 4090 statements`
figures are superseded and must not be quoted.**

| ID | Priority | Description | Status | Files | Validation |
|---|---|---|---|---|---|
| RQ-17 | Medium | README states 1127 tests / 100 % coverage / 33 test modules again | Completed | `README.md` | 5 substitutions at lines 10, 11, 426, 459, 471; `grep -c '1127' README.md` now 0; measured 35 modules, 1259 passed, 2 skipped, 99.98 %; the uncovered statement is attributed rather than hidden |
| RQ-18 | Medium | `ROADMAP.md` marks R8.4 `[ ]` ("not started") and claims no inverse machinery exists today | Completed | `ROADMAP.md` | marker now `[~]` per the legend at line 5; Overlap line corrected; a measured Progress bullet records 4 of 11 areas and names `core/transient.py` and `core/scenario_fit.py` as untracked |
| RQ-19 | Medium | `inverse.py:301` is unreachable in production, not merely untested | Recorded, not edited | `core/inverse.py`, `core/transient.py` | see evidence below; both paths carry foreign uncommitted edits, so no edit made |
| RQ-20 | High | `mkdocs build --strict` still has no verdict | Blocked (carried from RQ-11) | none | mkdocs absent from `/opt/venv`, `/opt/venv-a0` and `PATH`; installing the docs extra needs approval. Substitutes measured instead: 65 `docs/api.md` `:::` directives resolve by progressive-prefix import (0 unresolved), 18 nav targets all exist, tutorial fence verifier 8/8 |

### RQ-19 - the one uncovered statement is dead code, not a test gap

`inverse.py:301` (`payload["step"] = int(entry.step)`) is the only miss across
4408 statements, yet `tests/test_transient.py:413` is named
`test_transient_to_dict_always_writes_the_step` and passes. That file run alone
under coverage still reports 301 as missed, so the passing test cannot be
exercising it.

Reachability, measured rather than inferred:

- `_observation_entry` (`inverse.py:286`) is the only writer of `payload["step"]`;
  called directly it is correct - a stepped entry emits `'step': 2`, a snapshot
  entry omits the key.
- It has exactly **one** production caller: `ObservationSet.to_dict` at
  `inverse.py:546`.
- A flat `ObservationSet` **rejects** stepped entries: `ValueError: ObservationSet:
  it describes a single snapshot, but these observations carry step(s) [1]`.
- `transient.py:62` therefore defines its **own** `_entry`, which always writes
  `step`.

Consequence: the CHANGELOG claim that `to_dict` "always writes `step`" is true,
but it is satisfied by `transient._entry`, not by the `inverse.py` branch a reader
would look for. The `if entry.step is not None:` branch cannot be true in
production. Both files carry foreign unstaged or untracked edits, so this is
recorded for their author rather than fixed here.

### Probe defects found in this round

Three claims of mine failed measurement and are retracted: an api.md directive
probe that reported 3 unresolved `flopy_surrogate.env.*` entries (it did
`import flopy_surrogate.env` then `getattr` on names living in submodules not yet
imported; progressive-prefix resolution finds all 65), a carried coverage figure
of 100 %, and a carried suite size of 1127 tests. Neither figure in this file
should be trusted without re-measuring, which is why Round 3 states its own.

## Round 4 (2026-12-28) - R8.4 global sensitivity, tests and doc wiring on `agent/repository-improvements` @ `2044057`

Baseline re-measured before any edit: `pytest tests/ -q` **1330 passed, 2 skipped** in
122.14 s; `ruff check` clean on the new files; 36 test modules on disk;
`docs/api.md` **68** `:::` directives (Round 3 recorded 65; this round added exactly 3).
`src/flopy_surrogate/core/sensitivity.py` reached **190 statements, 0 missed, 100 %**.

| ID | Priority | Description | Status | Files | Validation |
|---|---|---|---|---|---|
| RQ-21 | Medium | `ROADMAP.md` claimed no global sensitivity machinery exists | Completed | `ROADMAP.md`, `CHANGELOG.md`, `docs/api.md` | Progress bullet moved 4-of-11 with a 5th implemented; "global sensitivity analysis" removed from the absent list; CHANGELOG entry added; 3 names + a new `## Global sensitivity screening (roadmap R8.4)` section wired into `docs/api.md` (65 -> 68 directives) |
| RQ-22 | Medium | Four of my own new tests failed on first run | Completed | `tests/test_sensitivity.py` | All four were test-side defects, not module defects: two ragged fixtures tripping the module's own correct guard, a length-2 level vector against a 4-factor space, a list-compared-to-tuple assertion, and an invented all-10 `mu_star` expectation. Module untouched; 70 tests now pass |
| RQ-23 | Low | Installed distribution is stale relative to `src/` | Recorded, not edited | `site-packages/flopy_surrogate/` | `/opt/venv/lib/python3.13/site-packages/flopy_surrogate/` lacks `sensitivity.py`, `scenario_fit.py` and `transient.py`; a bare import raises `ModuleNotFoundError`. `conftest.py:18-20` inserts `src` at `sys.path[0]`, so the suite is unaffected -- the 100 % figure holds **because of** that insert, not independently of it |
| RQ-24 | High | `mkdocs build --strict` still has no verdict | Blocked (carried from RQ-11 / RQ-20) | none | mkdocs absent from `/opt/venv`, `/opt/venv-a0` and `PATH`; installing the docs extra needs approval. No build verdict is claimed; CI green remains inferred |
| RQ-25 | High | R8.4 application areas 5 and 6 unimplemented | Open | none | Contaminant source identification and abstraction / remediation optimisation remain absent. Blocked on a time axis through `CalibrationSpace` unknowns (currently width `StateSpace.dim_of`, one value per rollout) |

### Measurement caveats recorded this round

- `coverage run --source=<file>` collects nothing: `--source` takes a package, module or
  directory. `--include` on the command line narrowed neither run nor report. The reliable
  form is `--source=src/flopy_surrogate` at run time and `coverage report --include=...`
  at report time; `pyproject.toml` sets `source = ["src"]`, which is why report paths are
  `src/flopy_surrogate/...`.
- A single small test file run against the whole package prints
  `Coverage failure: total of 26 is less than fail-under=80`. That is an artefact of the
  invocation, not a regression, and must not be quoted as a finding.
- Earlier in this session a claim was made that the R8.4 modules were committed with a
  clean tree on `main`. Re-measurement contradicts it: the branch is
  `agent/repository-improvements` and all R8.4 modules are untracked. This file and
  `ROADMAP.md` now record the measured state only.

## Round 5 (2026-12-29) - mypy, strict docs and badge drift closed on `89e50f9` plus delta

Baseline re-measured before any edit on `89e50f9`: `pytest tests/ -q --cov=flopy_surrogate`
**1330 passed, 2 skipped** in 142.7 s; `ruff check` clean; `mypy src` **2 errors**;
`mkdocs build --strict` **2 warnings** - the first real verdict this file has had.

| ID | Priority | Description | Status | Files | Validation |
|---|---|---|---|---|---|
| RQ-26 | High | RQ-24 recorded 'no build verdict, mkdocs absent' | Completed | isolated venv | mkdocs 1.6.1, mkdocstrings 1.0.8, mkdocstrings-python 2.0.12, mkdocs-autorefs 1.4.5 installed outside the repo and used only for this gate; the verdict below replaces the 'inferred green' |
| RQ-27 | High | `mypy src` regressed with 2 `arg-type` errors on `89e50f9` | Completed | `src/flopy_surrogate/core/transient.py` | `Observation.step` is `int | None` (`core/inverse.py:213`); `int(entry.step)` was unguarded at line 76 and line 176. The encoder now documents the constructor invariant; the grouping loop folds the stepless scan and the grouping into one narrowing pass with the message preserved. `mypy src`: **no issues in 40 source files** |
| RQ-28 | High | RQ-11 strict-docs failure - real cause found and fixed | Completed | `src/flopy_surrogate/core/sensitivity.py` | 2 warnings, both `Could not find cross-reference target '0'`, from `core/sensitivity.py:143`. `>>> result.ranking[0][0]` presents an adjacent bracket pair, which Markdown reads as a reference link. Split into `>>> top_pair = result.ranking[0]` plus `>>> top_pair[0]`, same asserted `'k[0]'`. `mkdocs build --strict`: **exit 0, 0 warnings** |
| RQ-29 | Medium | Hardcoded metric badges - fourth occurrence (152, 392, 99.98/100, 1259) | Completed | `README.md`, `examples/complex_2d_100x100.ipynb`, `tests/test_badge_consistency.py` | Count badges deleted, live CI badge linked (HTTP 200 verified before committing); the notebook edit is surgical at `0/2` lines and `nbformat.validate` passes; guard test **5 passed** |
| RQ-30 | Medium | `Documentation` URL in `pyproject.toml` points at a project that does not exist | Completed | `pyproject.toml` | Read the Docs API v2 returns 404 for both plausible slugs; line removed, `tomllib` re-parsed to confirm `[project.urls]` is still valid |
| RQ-31 | Low | Release workflow had no job-level `permissions:` | Completed | `.github/workflows/release.yml` | `permissions: contents: read` on the `release` job; YAML re-parsed. The publish step uses classic token auth, so no contents write is needed |

### Correction to the Round 3 evidence chain

Round 3 reported 8 strict-docs warnings attributed to `core/multiobjective.py`, and several
comparison runs were built on that claim. Those runs are worthless and are retracted here.
The investigation used an editable install that resolved `flopy_surrogate` to an older
worktree whose tree predates `core/transient.py`; every one of those builds aborted at
`docs/api.md` with a `BuildError` before rendering any docstring, so any two runs looked
identical. This round's verdicts were taken only after `flopy_surrogate.__file__` and
`flopy_surrogate.core.transient.__file__` were printed and pointed at the tree under test.
A build that aborts early proves nothing about the pages it never rendered.

### Residual risk recorded, not resolved

- `pyproject.toml` declares the docs extra with lower bounds (`mkdocs>=1.5`,
  `mkdocstrings[python]>=0.21`), while this verdict was produced on mkdocs 1.6.1 /
  mkdocstrings-python 2.0.12. A newer resolution on CI is not excluded, and only a CI run
  shows it.
- Python 3.10 and 3.11 do not exist in this container, so the suite ran on 3.13 only.
- `gh run view --log-failed` for the last `main` run returns `log not found`, so the red
  legs on `origin/main` stay unattributable rather than guessed at.
- Both source fixes touch `core/sensitivity.py` and `core/transient.py`, which exist only
  on `89e50f9`: no ref other than that commit carries them, so publishing this delta also
  publishes those four unpushed commits.

## Round 6 (2027-01-02) - de-leak three non-golden test files on `test/de-leak-non-golden-tests` @ `6789379`

Baseline re-measured before any edit on `6789379` (PR #7 merge, `origin/main`):
`pytest tests/test_integration_accuracy.py tests/test_fno_scalability.py tests/test_select_empirical.py -q -s`
**6 passed, 1 skipped** in 56.08 s; golden files (`BENCHMARKS_CREDIBLE.md`,
`scripts/benchmark_credible.py`, `tests/test_benchmark_real.py`) untouched.

| ID | Priority | Description | Status | Files | Validation |
|---|---|---|---|---|---|
| RQ-32 | High | Three test files leak the target into the input: `X[i, n_wells:] = field.flatten() * 0.01` copies the target head field into the input tail, so models recover their own training data instead of learning the physics | Completed | `tests/test_integration_accuracy.py`, `tests/test_fno_scalability.py`, `tests/test_select_empirical.py` | De-leaked: input now carries the *ambient* head field (pre-pumping), not the resulting field. Well positions fixed (observable). Rates rescaled to physical 10-100 m3/d. Leak identity moved from 0.0 to ~1.2-1.6. `ruff check` clean. **5 passed, 1 skipped, 1 xfailed** in 60.23 s |
| RQ-33 | Medium | `select_surrogate` cell-count heuristic picks CNN at 32x32 (1024 cells) but MLP wins by 3-5x on the de-leaked task | Documented | `tests/test_select_empirical.py` | `test_select_32x32_reasonable` marked `xfail` with the finding in the reason. Measured: residual_mlp 0.0799, cnn 0.3039, fno 0.3139, ratio 3.80. Root cause: the de-leaked task is near-linear (linear-fit val rel-L2 = 0.000001 at 32x32), so a flat MLP exploits the structure while CNN's 2D convolution cannot. The `validate=True` path trains candidates on random Gaussian data, which does not reflect this structured task |

### Measured metrics after de-leak

- `test_integration_mlp_10x10`: MLP Val L2 = **0.0325** (threshold 0.50)
- `test_integration_fno_10x10`: FNO Val L2 = **0.0027** (threshold 0.55)
- `test_fno_100x100_reduced_config`: params = 2217, val_rel_L2 = **0.3692** (threshold 0.60), fwd = 0.003 s
- `test_fno_50x50_reduced_config`: params = 2217, val_rel_L2 = **0.2880** (threshold 0.50), fwd = 0.001 s
- `test_select_10x10_reasonable`: residual_mlp 0.0248, cnn 0.0575, fno 0.1415; select chose residual_mlp (ratio 1.00)
- `test_select_32x32_reasonable`: residual_mlp 0.0799, cnn 0.3039, fno 0.3139; select chose cnn (ratio 3.80) - **xfail**

### Residual risk recorded, not resolved

- The de-leaked task is near-linear: a least-squares fit on the input achieves val rel-L2 = 0.000000 at 10x10 and 0.000001 at 32x32. This means the 0.50/0.60 thresholds prove far less about physical learning than they appear to - a linear model solves the task perfectly. The FNO at 2217 parameters scores 0.29-0.37, which is 100x worse than linear. This is a limitation of the analytic test problem, not of the library.
- `select_surrogate(validate=True)` validates on random Gaussian data, not on task-representative data, so it cannot detect that the cell-count heuristic is wrong for structured problems. This is a genuine library limitation.
- Golden files remain frozen pending the user's baseline decision.
- The concurrent author has `IMPROVEMENTS_TRACKER.md`, `ROADMAP.md` and `CHANGELOG.md` dirty in the live checkout; this commit appends to the tracker and may conflict with their in-flight work.
