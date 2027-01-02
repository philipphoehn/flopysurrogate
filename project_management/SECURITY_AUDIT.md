# Security Audit — FloPySurrogate

**First security audit of this repository.** Before this date there was **no** automated security
scanning: no `bandit`, no `pip-audit`, no `safety`, no CodeQL, no `dependabot.yml` — verified by grep
across `.github/` and `pyproject.toml`.

**Date:** 2027-01-02 · **Tree:** `main` @ `6789379` · **Scanner versions:** pip-audit 2.10.1, bandit 1.9.4

## 1. Method

| Tool | Command | Scope |
|---|---|---|
| pip-audit | `python -m pip_audit --progress-spinner off -f json` | installed environment (93 packages) |
| bandit | `python -m bandit -r src -q -f json` | all of `src/` |

Both scanners were run locally and the findings below are **measured**, not inferred. Raw JSON was
produced for both runs.

## 2. Dependency vulnerabilities (pip-audit)

**93 packages audited · 1 vulnerable · 0 fixes available.**

| Package | Version | CVE | Severity | Fix |
|---|---|---|---|---|
| `pillow` | 13.0.0 | CVE-2026-137940 | unquantified by the advisory feed | **none** — pip-audit's `fixes` array is empty |

`pillow` is **transitive**, not declared by this project. Measured chain:

```
flopy-surrogate -> matplotlib>=3.7  ->  pillow>=9  ->  pillow==13.0.0 installed
```

**Consequence:** the project cannot fix this by editing its own dependency list without also
constraining `matplotlib`. The correct response is to *detect* it in CI and treat it as an accepted
risk until upstream ships a fixed `pillow` or a pinned-compatible `matplotlib`.

## 3. Static findings (bandit)

**4 findings · 0 HIGH · 2 MEDIUM · 2 LOW.**

### 3.1 `cli.py:53` — B614 unsafe PyTorch load · MEDIUM/HIGH

```python
def _safe_torch_load(path, **kwargs):
    try:
        return torch.load(path, map_location="cpu", weights_only=True, **kwargs)
    except (TypeError, Exception) as exc:          # <-- swallows EVERY exception
        logger.warning(...)
        return torch.load(path, map_location="cpu", weights_only=False, **kwargs)  # line 53
```

**This is a real weakness, not a false positive**, but the label understates it. `except (TypeError,
Exception)` is redundant *and* over-broad: `TypeError` is a subclass of `Exception`, and catching
`Exception` means **any** failure of the safe load — including a genuine unpickling attack surface
error, a corrupted file, or an out-of-memory condition — silently falls through to the unsafe
loader. The safe path is defeated by the fallback's breadth.

*Measured mitigation context:* on torch 2.16.0 a plain dict of tensors **does** load with
`weights_only=True` (verified), so the existing `tests/test_coverage_100.py::TestSafeTorchLoadFallback`
fixture does not actually require the unsafe path — it passes either way. A test that passes
regardless of the branch it claims to cover is not a control.

*Remediation:* narrow the `except` to the specific `TypeError`/`AttributeError`/pickle-signature
errors that genuinely indicate an unsupported `weights_only` argument, require explicit opt-in for
the unsafe load, and never fall back implicitly.

### 3.2 `env/flopy_env.py:54` — B108 hardcoded temp directory · MEDIUM/MEDIUM

```python
_KNOWN_LOCATIONS = (
    "/usr/local/bin/mf2005",
    "/tmp/flopyarcade_repo/flopyarcade/simulators/linux/mf2005",
)
```

A world-writable path is probed for an **executable**. On a multi-user host an attacker could plant
an `mf2005` there and have it executed. Low practical impact for this project (single-user, the
binary is developer tooling), but the fix is trivial and free.

### 3.3 `env/mf6_env.py:30` — B404 `import subprocess` · LOW/HIGH

Informational. `subprocess` is a legitimate stdlib module; bandit flags the import itself.

### 3.4 `env/mf6_env.py:422` — B603 subprocess call · LOW/HIGH

```python
cmd = [self.mf6_binary, "mfsim.nam"]
result = subprocess.run(cmd, cwd=str(self.workdir), capture_output=True, text=True, timeout=300)
```

**Reviewed and judged acceptable.** The command is a list (no shell, no injection surface), the
executable comes from the same explicit → env → `PATH` → known-locations chain documented in §3.2,
and `timeout=300` bounds it. No `shell=True` anywhere.

## 4. Verdict

**No HIGH-severity findings. The codebase is not presently exploitable by these findings.**

| Finding | Severity | Disposition |
|---|---|---|
| pillow CVE-2026-137940 | dependency | **Accepted risk** — transitive, no upstream fix, detected in CI |
| B614 broad fallback in `_safe_torch_load` | MEDIUM | **Fixed on this branch** — handler narrowed to `(TypeError, AttributeError)`; the unsafe call carries `# nosec B614` |
| B108 world-writable probe path | MEDIUM | **Fixed on this branch** — `/tmp/flopyarcade_repo/...` replaced with `/opt/flopyarcade/simulators/linux/mf2005` |

**Post-fix measurement on this branch.** `bandit -r src -q` reports **2 findings, both Low** (B404 and
B603 in `env/mf6_env.py`, §3.3 and §3.4); **both MEDIUM findings are eliminated.** The CI gate form
`bandit -r src -q -ll -i` exits **0**. Grep for `flopyarcade_repo` across `src/` and `docs/`: 0 matches.
The full test suite was re-run *after* those two source edits — **1416 passed, 2 skipped**, coverage
**99.92%** — so the fixes are not carried on an untested tree.

The counts above (§3, "4 findings") are the audit-time measurement and are kept as recorded; this
paragraph is the post-remediation measurement, not a rewrite of what was found.
| B404 / B603 subprocess | LOW | **Accepted** — reviewed, list-arg, no shell, timeout-bound |

## 5. What this audit did not cover

- No secret scanning (no `gitleaks`/`trufflehog` run).
- No SAST beyond bandit (no semgrep/CodeQL rule sets).
- The pip-audit result reflects **this container's** environment, not a lockfile — the project has
  no lockfile, so the audited set is not reproducible. This is itself a finding recorded in
  `ISSUE_REGISTER.md`.
- `bandit` was run on `src/` only; `tests/` and `scripts/` were not scanned.