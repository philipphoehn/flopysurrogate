# Verification Matrix — FloPySurrogate

**Date:** 2027-01-02 · **Tree:** working copy `/a0/usr/workdir/fps_pm`, branch `docs/project-registers`
off `main` @ `6789379` (`origin/main` re-fetched and confirmed unmoved before this commit)

Every row records a command that was **actually executed here**, or the reason it could not be.
A row is never marked PASS on the basis that a previous report said so.

## Environment actually used

| Component | Version | Path |
|---|---|---|
| Python | 3.13.18 | `/a0/usr/workdir/venv-fps` |
| torch | 2.16.0+cpu | venv |
| numpy | 2.6.0 | venv |
| flopy | 3.12.0 | venv |
| matplotlib | 3.11.2 | venv |
| scipy | 1.18.1 | venv (installed this session; **not** a project dependency) |
| mypy | 2.5.0 | venv |
| pytest | 9.2.0 | venv |
| pip-audit | 2.10.1 | venv |
| bandit | 1.9.4 | venv |
| mkdocs | 1.6.1 | venv (installed this session) |
| nbclient | 0.11.0 | venv (ipykernel 7.4.0) |
| MODFLOW 6 | 6.8.2 official Linux build | `/tmp/mf6.8.2_linux/bin/mf6` (fetched this session from MODFLOW-ORG releases) |

## Gates — final verdicts

| Gate | Command | Verdict | Measured result |
|---|---|---|---|
| Ruff | `ruff check .` | **PASS** | exit 0, "All checks passed!", whole repository |
| Mypy | `mypy src` | **PASS** | exit 0, "Success: no issues found in 41 source files" |
| Pytest + coverage | `pytest -q -p no:randomly --cov=flopy_surrogate --cov-report=term-missing` | **PASS** | **1416 passed, 2 skipped** in 138.91 s, exit 0. Coverage **99.92%** (4826 statements, 4 missed) against `fail_under = 80` |
| mkdocs strict | `mkdocs build --strict` | **PASS** | exit 0, built in 2.56 s, mkdocs 1.6.1 |
| bandit — CI form | `bandit -r src -q -ll -i` | **PASS** | exit 0 — no MEDIUM-or-higher finding remains |
| bandit — raw | `bandit -r src -q` | 2 findings, both Low | B404 + B603, both in `env/mf6_env.py`; reviewed and accepted |
| pip-audit | `python -m pip_audit --progress-spinner off` | **1 vulnerable of 93** | `pillow==13.0.0`, CVE-2026-137940, no fix available → advisory, not gating |
| Notebook execution | nbclient, per-cell timeout 2400 s | **PASS 7/7** | 126 cells, 54/54 code cells executed, **0 errors**, 136.06 s, against real MODFLOW 6 6.8.2. Full detail in `examples/notebooks/VALIDATION.md` |
| Fresh-clone gate | `bash scripts/verify_fresh_clone.sh --mode head` | not run this session | wired into a CI job; no local verdict claimed |

### Bandit before and after this branch

Measured on the same tree, before and after the two security fixes:

| | Total | MEDIUM | LOW |
|---|---|---|---|
| Before | 4 | 2 — B614 (`cli.py`), B108 (`env/flopy_env.py`) | 2 — B404, B603 (`mf6_env.py`) |
| After | **2** | **0** | 2 (unchanged) |

The two eliminated MEDIUM findings are ISSUE-03 and ISSUE-05; the fixes are described in
`SECURITY_AUDIT.md` §3.1 and §3.2. The two surviving LOW findings are list-form `subprocess` calls
with no shell and an explicit `timeout`; they are deliberately accepted, which is why the CI gate uses
`-ll` rather than fail-on-any-severity.

The full test suite was re-run **after** those two source edits, not before, so the 1416-pass result
includes them. 80 of those tests are new and cover `core/sampling.py`.

## Requirement → verification mapping

| Area | How it is verified | Verified this session? |
|---|---|---|
| R01 repo integrity | `pytest` collection + fresh-clone script | collection counted on this tree; fresh-clone **not** run locally |
| R02 architectures | `tests/test_fno*.py`, `test_lstm*.py`, `test_select*.py` | absence of classical estimators measured by grep |
| R03 data / calibration | `tests/test_inverse.py`, `test_scenario*.py` | executed as part of the full suite |
| R04 training | `tests/test_trainer*.py`, checkpoint round-trip | executed; `checkpoint.py:120` uses `weights_only=True` (read) |
| R05 UQ | `tests/test_deep_ensemble.py`, `test_consistency.py` | executed as part of the full suite |
| R06 sampling / active learning | new module + new tests | **yes — added this session**, 80 tests, module at 99% line coverage |
| R07 orchestration | `tests/test_select_empirical.py` | 32×32 select failure measured (ratio 3.80), marked `xfail` |
| R08 test suite | pytest + coverage | **yes — 1416 passed, 99.92%** |
| R09 CLI | `tests/test_cli_e2e.py` + live CLI runs in notebook 07 | executed as part of the suite and the notebook run |
| R10 MLOps | — | no serving path exists to verify |
| R11 benchmarks | `tests/test_benchmark_real.py` | executed; golden hashes unchanged |
| R12 docs | `mkdocs build --strict` | **yes — PASS** |
| R13 notebooks | nbclient execution of all 7 | **yes — 7/7 PASS**; figures unverified (Agg backend, see VALIDATION.md §2) |
| R14 security | pip-audit + bandit, local and CI | **yes — first audit done**, CI job added |

## Carried-forward blockers, now closed

`IMPROVEMENTS_TRACKER.md` records **RQ-11** (round 2), **RQ-20** (round 3) and **RQ-24** (round 4) as
"Blocked: mkdocs absent from `/opt/venv`, `/opt/venv-a0` and `PATH`; installing the docs extra needs
approval". No build verdict was claimed in any of those rounds.

**This session installed the docs extra and ran the build: `mkdocs build --strict` exits 0.**
The blocker was an environment gap, not a documentation defect. Those three rows can be closed.

## Known gaps in this verification

- The pip-audit result audits **this container's** environment, not a lockfile. There is no lockfile.
- `bandit` scanned `src/` only. `tests/` and `scripts/` were not scanned.
- No secret scanning was performed.
- The notebook run used `main` @ `6789379` **plus** the two security fixes on this branch. It is not a
  pristine-HEAD measurement.
- **No figure was captured in any notebook** (all force `matplotlib.use('Agg')`), so figure correctness
  is unverified. Stated in `examples/notebooks/VALIDATION.md`.
- NaN training losses reproduce in notebooks 01, 03 and 04. Cause is in `src/`; **not** investigated
  and **not** fixed here.