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

## Round 3 (2026-12-28) - approved remediation set

Branch `agent/repository-quality`, based on `5315bcf` (one commit ahead of
`origin/main`, tree identical to `2044057`). The concurrent author's checkout was
branched around and never touched.

### Items executed

| ID | Item | Status | Evidence |
|---|---|---|---|
| RQ-17 | Hardcoded metric badges in `examples/complex_2d_100x100.ipynb` (`tests-392 passed`, `coverage-100%`, codecov link) | Completed | `git diff --numstat` = `0 2`; 9 code cells and all outputs byte-identical to HEAD; notebook still parses as valid nbformat 4.4 JSON |
| RQ-18 | Dead `Documentation` URL `flopy-surrogate.readthedocs.io` in `pyproject.toml` | Completed | single-line removal; Read the Docs API v2 returns 404 for both slugs, so no project exists behind it |
| RQ-16 | `release.yml` publish job lacked least-privilege `permissions:` | Completed | `permissions: contents: read` added to the `release` job; file header intact, YAML parses, `on` keys `push`/`workflow_dispatch` unchanged |
| RQ-20 | Guard test ending the badge-drift class | Completed | `tests/test_badge_consistency.py`, 5 tests |
| RQ-11 | `mkdocs build --strict` | **Blocked** | see evidence chain below |

Decision applied: hardcoded test-count and coverage badges removed rather than
re-typed, and the two README badges replaced by the live CI badge
(`.../workflows/ci.yml/badge.svg`, HTTP 200 verified before it was committed).

### Guard test - negative control

A guard that passes vacuously is worse than none, so each defect class was
injected into a backed-up `README.md` and the tests were re-run. Exactly three
failures were produced, one per class, then the file was restored and verified
by md5 (`README.md: OK`, `examples/complex_2d_100x100.ipynb: OK`) with the suite
green again.

| Injected defect | Test that caught it |
|---|---|
| `badge/pypi-flopy_surrogate-0.3.0-blue.svg` (4 segments) | `test_static_badge_urls_have_three_segments` |
| `badge/tests-999%20passed` + `badge/coverage-42%25` | `test_no_hardcoded_metric_badges` |
| `codecov.io/gh/` link | `test_no_unpublished_service_links` |

The three-segment rule unescapes shields.io's `--` literal-dash escape first,
measured against the repository: 7 static badges, 0 malformed after unescaping,
while `origin/main`'s PyPI badge measures 4 segments - the exact 404 defect.

### RQ-11 - blocked, mechanism fully traced

Root cause is structural, proven on real builds of this commit:

| Observation | Measurement |
|---|---|
| `Examples` sections rendered as prose | 132 headings, 132 followed by `<blockquote>`, 0 followed by `<pre>` |
| Modern `<autoref>` path | `autoref_tags=0` in the built page, so all 8 warnings come from the deprecated legacy path |
| `legacy_refs` lever | plain class attribute on `AutorefsPlugin` only; not a validated `AutorefsConfig` field (`link_titles`, `resolve_closest`, `strip_title_tags`) - both variants aborted with `Unrecognised configuration name: legacy_refs` |
| `show_docstring_examples: false` | byte-identical output to baseline |
| `docstring_section_style: table/list/spacy` | byte-identical output to baseline |
| `heading_level: 2` | byte-identical output to baseline |
| Control proving the options block IS honored | `members: false` shrank the page 1322801 -> 1030309; `show_signature: false` shrank it to 1284519 |

So the approved lever (a) has no surface in mkdocstrings-python 2.0.12. The
`xref=0` seen in the two `legacy_refs` variants meant the cross-reference stage
never ran, and is explicitly NOT recorded as a fix. No docstring and no doctest
expected output was edited to silence the warning.

### Round 3 gates (measured on this tree)

| Gate | Result |
|---|---|
| `pytest tests/ -q --cov=flopy_surrogate` | 1132 passed, 2 skipped, 0 failed, 124.12 s |
| Coverage | 100.00% (4090 stmts, 0 miss) |
| `ruff check .` | All checks passed |
| `mypy src` | no issues in 37 source files |
| Golden baselines | all six md5s byte-identical to the table above |
