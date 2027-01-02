# GitHub Delivery Log — FloPySurrogate

**Repository:** `philipphoehn/FloPySurrogate` (public) · **Default branch:** `main`

This log records what was actually delivered, what was verified, and what is blocked. It does not
record intentions as if they were accomplishments.

## 2027-01-02 — Credential verification

Before this session there was **no working git credential**: `~/.git-credentials` absent,
`~/.netrc` absent, no `credential.helper` in repo or global config, no `GITHUB_*`/`GH_*` environment
variable. `gh` CLI was not installed.

| Check | Result |
|---|---|
| `gh` CLI | installed 2.62.0 this session |
| `github.com:443` | reachable |
| Token type | classic PAT, 40 chars (value never printed, logged, committed or written to disk) |
| `GET /user` | 200 → `philipphoehn` |
| `GET /repos/philipphoehn/FloPySurrogate` | 200, `default_branch=main`, `permissions.push = true` |
| `git ls-remote --heads` | succeeds, lists remote branches |
| `GET /branches/main/protection` | **404 — branch not protected** |

**Note on `gh auth login`:** it fails with `missing required scope 'read:org'`. That is a *login-time*
scope check; a classic PAT without org scope still authenticates against the API and git. Delivery uses
`GH_TOKEN` directly rather than treating the login check as a blocker.

## Branches and commits

All branches are cut from `main` @ `6789379`. All work happens in worktrees under
`/a0/usr/workdir`; the live checkout is never written to.

| Branch | Base | Commits | Content | Pushed? |
|---|---|---|---|---|
| `test/de-leak-non-golden-tests` | `6789379` | `5062a6f` — 1 commit | De-leaked 3 non-golden test files; documented the `select_surrogate` 32×32 finding; `IMPROVEMENTS_TRACKER.md` Round 6 | recorded below |
| `docs/project-registers` | `6789379` | `463cd0c` R06 sampling · `103f4c7` security fixes + CI job · `94c4824` notebook defects + re-execution · plus a registers commit — 4 commits | `src/flopy_surrogate/core/sampling.py`, `tests/test_sampling.py`, `cli.py` + `env/flopy_env.py` security fixes, `security` CI job, 2 notebook defect repairs, `VALIDATION.md`, `project_management/` (8 registers) | recorded below |

**Push status is recorded in the final commit of each branch's follow-up**, not here, because this
file is itself part of what is being pushed — a row filled in before the push would be a claim about
an event that had not happened yet.

## Open pull requests

Recorded in the follow-up commit on each branch once real PR numbers exist. No PR number is written
here in advance.

## Deliberate non-actions

1. **Nothing merged.** `main` has no branch protection (`/branches/main/protection` → 404), and a
   concurrent author has 2 local commits on `agent/repository-improvements` (tip `f5255b4`, present on
   no remote) that overlap `CHANGELOG.md`, `ROADMAP.md` and `IMPROVEMENTS_TRACKER.md`. Opening PRs is
   reversible; merging into a branch with that overlap is not. Merge requires explicit owner sign-off.
2. **Nothing pushed from the live checkout, nothing staged or committed there.** At the time of writing
   the live checkout reports **0 dirty** — its former 21 uncommitted files were committed *locally* by
   that author during this session. I did not make or author those commits.
3. **No golden baseline regenerated.** The three golden hashes (`d2b3c306…`, `a6d57715…`, `73367d45…`)
   remain exactly as committed.
4. **No branch protection changed.** That is a repository setting, not code (EXT-08).

## Blocked / needs owner decision

| Item | Blocker | What unblocks it |
|---|---|---|
| Merging any of these branches | Owner policy. EXT-08 + RISK-01: unprotected `main`, file overlap with local author commits | Explicit owner instruction |
| CI security gate producing a real run | Requires the push to land | Push of `docs/project-registers` |
| Golden-baseline tests (ISSUE-13) | Owner decision on whether baselines may change | Owner decision |
| `select_surrogate` 32×32 (ISSUE-02) | Not attempted — heuristic redesign is a design decision, not a fix | Owner direction |