# External Limitations — FloPySurrogate

**Date:** 2027-01-02 · **Tree:** `main` @ `6789379`

Limitations the project **cannot resolve by editing its own code**. Each was measured in this
environment. Recording them prevents them being re-discovered as "bugs" each round.

| ID | Limitation | Evidence | Why it is external |
|---|---|---|---|
| EXT-01 | **MODFLOW 6 / 2005 binaries are not installable from the declared dependency set.** The physics tests and 6 of 7 notebooks need an executable the project does not ship | No `mf6*` or `mf2005` binary found on the filesystem. `pypi.org/simple/mf6` → **404**. `flopy` declares `scipy` only as `optional` and ships no simulator | Binaries come from USGS/MODFLOW-ORG. I fetched the official 6.8.2 Linux build (136.9 MB) from `MODFLOW-ORG/modflow6` releases to work here; CI has no equivalent step |
| EXT-02 | **`pillow` CVE-2026-137940 has no available fix** | pip-audit: 93 packages, 1 vulnerable, `fixes` array **empty**. Chain: `matplotlib>=3.7` → `pillow>=9` → `pillow==13.0.0` | Fixing it requires upstream `pillow` or a `matplotlib` release. The project can only *detect* it |
| EXT-03 | **CI cannot validate real-physics behaviour.** All CI jobs install from `pyproject.toml` only | `.github/workflows/ci.yml`: lint, test (py3.10–3.13), packaging, fresh-clone, docs. No binary download step. `tests/test_mf6_env.py` patches `subprocess.run` (recorded as RQ-09 "not a defect") | Consequence of EXT-01. Physics correctness is untestable in CI without committing a binary or a pre-generated dataset |
| EXT-04 | **GPU verification requires infrastructure this project does not own** | `gpu-smoke` job uses `runs-on: [self-hosted, Linux, GPU]` and `if: github.event_name == 'workflow_dispatch'` | Needs a self-hosted runner. Cannot be exercised from a normal environment |
| EXT-05 | **Dependency set is not reproducible and no lockfile is conventional here** | No `requirements*.txt` lock, `uv.lock` or `poetry.lock`. `pip-audit` therefore audits *this container*, not the project | Adding a lockfile is possible but changes the project's install contract — an owner decision, not a silent edit |
| EXT-06 | **The verification container is replaceable, and has been.** Installed tooling and staged binaries do not survive it | `/tmp/fps_p0` and `/opt/venv` were both gone at the start of this session; branch tip had reverted to `6789379`, proving an earlier session's work was never committed | Outside project control. Mitigated by putting the venv and worktrees under the durable `/a0/usr/workdir` |
| EXT-07 | **Notebooks hardcode a `/tmp` binary path** | `MF6_BIN = '/tmp/mf6.8.2_linux/bin/mf6'` in 01–06 | Executing them anywhere else requires either that path or an edit. The durable fix (`FLOPY_SURROGATE_MF6` env discovery, already implemented in `mf6_env.py:39`) is a code change the notebooks do not use |
| EXT-08 | **Branch protection and merge policy are repository settings, not code** | `GET /repos/philipphoehn/FloPySurrogate/branches/main/protection` → **404 "Branch not protected"** | Cannot be enforced from a commit. Recorded so the absence is not mistaken for an oversight in the code |
| EXT-09 | **A concurrent author holds local work that is not on the remote** | The live checkout now reports **0 dirty**. `agent/repository-improvements` tip `f5255b4` is **2 commits ahead of `origin/main`** and appears on no remote branch; those commits overlap `CHANGELOG.md`, `ROADMAP.md` and `IMPROVEMENTS_TRACKER.md` | That work lives in another session's checkout. It is unrecoverable if clobbered and is invisible to me from `origin`, so it still bounds what any agent may merge |

## What follows from these

- Claims about *real MODFLOW physics* cannot be reproduced by a reviewer who does not independently
  obtain a binary. Documentation should say so rather than imply one-command reproducibility.
- "All tests pass" in CI does **not** mean "physics is correct" — see EXT-03.
- Security scanning in CI can only report; it cannot remediate EXT-02.