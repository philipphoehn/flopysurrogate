# Project Management Registers — FloPySurrogate

**Established:** 2027-01-02 · **Baseline tree:** `main` @ `6789379`

Before this date the repository had **none** of these registers. Verified by checking for the
existence of each file and directory: `project_management/`, `REQUIREMENTS_REGISTER.md`,
`ISSUE_REGISTER.md`, `VERIFICATION_MATRIX.md`, `GITHUB_DELIVERY_LOG.md`, `SECURITY_AUDIT.md` — all absent.
`ROADMAP.md` (489 lines) and `IMPROVEMENTS_TRACKER.md` existed and are *not* substitutes: the roadmap
tracks a different work scheme and the tracker records per-round audit findings, not requirements
status.

## Files

| File | Purpose |
|---|---|
| `REQUIREMENTS_REGISTER.md` | Requirement areas, status, measured evidence, gap. Carries a provenance caveat about the area numbering |
| `ISSUE_REGISTER.md` | Defects with severity, evidence and disposition. Also lists what was deliberately *not* filed |
| `VERIFICATION_MATRIX.md` | Which commands were actually run, with what verdict. Explicitly separates measured from inferred |
| `RISK_REGISTER.md` | Exposure × consequence, with mitigation and residual risk |
| `SECURITY_AUDIT.md` | First security audit: pip-audit and bandit, measured findings and disposition |
| `EXTERNAL_LIMITATIONS.md` | What the project cannot fix itself |
| `GITHUB_DELIVERY_LOG.md` | Delivery record: what was verified, pushed, merged, and what is blocked |

## Rules these registers follow

1. **Measured, never inferred.** Every status cell names the command or grep that produced it. A row
   is not marked verified because a prior document said so.
2. **Failures are recorded, not removed.** `select_surrogate`'s 32×32 miss is an open issue, not a
   deleted assertion. Test suites that go green by weakening checks are not green.
3. **Absence is a finding.** "No security tooling" and "no lockfile" are recorded as issues even though
   they are absences rather than defects.
4. **Environment gaps are distinguished from defects.** The three-round `mkdocs build --strict`
   "Blocked" status was an environment gap. It is now recorded as measured PASS, not silently dropped.
5. **Provenance is stated.** Where a scheme was reconstructed rather than supplied, the register says so
   on its face.

## Maintenance

Update the register in the same commit as the change it describes. When a fact changes, delete the
superseded row — do not leave both. A register that contradicts itself is worse than no register.