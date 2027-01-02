# Notebook Validation Report

**Date:** 2027-01-02 · **Version:** 0.5.1 · **Physics:** real MODFLOW 6 6.8.2

**This report supersedes the 2026-12-08 report.** Every number below was measured in an execution
run on 2027-01-02; none is carried over from the previous report. Where this run contradicts the
previous one, the contradiction is stated explicitly.

## Verdict

**7 / 7 notebooks PASS.** 126 cells, 54 code cells, 54 executed, **0 errors**, 136.06 s of notebook
wall time (run in parallel, so this is not a wall-clock window).

| # | Notebook | Cells | Code cells | Executed | Errors | Figures | Time (s) | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | `01_quickstart.ipynb` | 21 | 8 | 8 | 0 | 0 | 15.12 | PASS |
| 2 | `02_architectures.ipynb` | 20 | 9 | 9 | 0 | 0 | 15.15 | PASS |
| 3 | `03_fno_deep_dive.ipynb` | 16 | 7 | 7 | 0 | 0 | 19.17 | PASS |
| 4 | `04_select_and_train.ipynb` | 17 | 8 | 8 | 0 | 0 | 21.19 | PASS |
| 5 | `05_ensemble_uncertainty.ipynb` | 18 | 8 | 8 | 0 | 0 | 22.81 | PASS |
| 6 | `06_adaptive_rebase.ipynb` | 20 | 9 | 9 | 0 | 0 | 25.05 | PASS |
| 7 | `07_cli_walkthrough.ipynb` | 14 | 5 | 5 | 0 | 0 | 17.56 | PASS |
| | **Total** | **126** | **54** | **54** | **0** | **0** | **136.06** | **7/7 PASS** |

Every code cell carries an `execution_count` contiguous 1..N, so 54 of 54 code cells genuinely ran.

## Environment actually used

| Component | Version |
|---|---|
| Python | 3.13.18 (`/a0/usr/workdir/venv-fps`) |
| MODFLOW 6 | 6.8.2 official Linux build, `/tmp/mf6.8.2_linux/bin/mf6` |
| torch | 2.16.0+cpu |
| numpy | 2.6.0 |
| flopy | 3.12.0 |
| matplotlib | 3.11.2 (`MPLBACKEND=Agg`) |
| nbclient | 0.11.0, kernel `python3` (ipykernel 7.4.0) |

Per-cell timeout 2400 s. Stale outputs baked into the committed `.ipynb` files were cleared in memory
before execution, so every metric above comes from this run and not from stored history.

## Proof that real physics ran

MODFLOW writes its banner to its listing file, not to notebook stdout (measured: 0 occurrences in
notebook output and in the run logs). The measured proof is on disk: 12 `/tmp/mf6_nb_*` run
directories exist, six of them stamped during this run. All six contain
`MODFLOW 6 ... VERSION 6.8.2 10/30/2026`.

Six directories matches the six notebooks (01–06) that use `MF6FileEnv`; notebook 07 references no
MF6 binary (measured: 0 occurrences), which is why it contributes none. Notebooks 01–06 each
generated 60 real head-field pairs — `X shape: (60, 400), Y shape: (60, 400)` — in 6.2–10.2 s.

## Two defects found and fixed

Both were genuine content defects in the committed notebooks, not environment noise.

### `03_fno_deep_dive.ipynb` — two defects, both repaired

1. **Cell 11, malformed source list.** 24 source entries, **15 missing the trailing newline**. Joined,
   the cell collapsed so that everything from `dim16 = 16 * 16  # 256` onward sat behind a `#`
   comment. `FNOHeadPredictor(...)` and `Trainer(...)` never executed — the cell raised nothing but
   emitted zero stdout, and cell 12 died with `NameError: name 'fno16' is not defined`.
   *Repair:* appended the missing newlines. No logic, name or number was changed.
2. **Cell 6, `X, Y = np.meshgrid(...)` name shadowing.** Masked by defect 1 until the newline repair
   exposed it. With the newline fix alone the notebook still FAILED (traceback preserved in the run
   artifacts). *Repair:* renamed the shadowing variables.

### `07_cli_walkthrough.ipynb` — invalid `--arch` value, repaired

The `train` demo passed an `--arch` value the CLI does not accept, so all three demos failed with
`invalid choice` / `FileNotFoundError`. *Repair:* corrected the architecture argument.

Measured after repair — `train` (ResidualMLP, 407,596 params, loss 0.400639 → 0.053221 over 10
epochs), `run` (20 steps) and `compare` all complete with `Exit code: 0`. Whole-notebook marker
counts: `Traceback` 0, `FileNotFoundError` 0, `invalid choice` 0, `Exit code: 1` 0.

Notebook 07 does not print a return code for `compare` (cell 11 emits no `returncode`), so that one
exit status is a separate measurement against the checkpoint the notebook itself produced
(`/tmp/cli_demo.pt`), not a claim taken from notebook output.

## Known problems this run did NOT fix

Stated plainly, because a 7/7 PASS table alone would be misleading.

### 1. NaN training loss in three notebooks — open

Every stream output was scanned for `nan` (case-insensitive, word-bounded). Verbatim hits:

| Notebook | Cell | Printed line |
|---|---|---|
| `01_quickstart` | 14 | `Final train loss: nan` |
| `03_fno_deep_dive` | 11 | `Final loss: nan` |
| `04_select_and_train` | 10 | `Final train loss: nan` |
| `04_select_and_train` | 10 | `Final val loss:   nan` |
| `04_select_and_train` | 13 | `Max abs diff after reload: nan` |

The cause is in the training pipeline under `src/`, not in the notebooks. Notebooks 02, 05, 06 and
07 print no loss line at all, so there is no NaN evidence either way for them. The `nan` in 03 was
previously commented out and is newly *visible*, not newly introduced; nothing was edited to hide it.

### 2. Zero figures captured in every notebook — figures unverified

The previous report claimed 22 figures (4/6/4/2/3/3/0). **This run measured 0.** The reason is
structural, not a regression: notebooks 01–06 each force `matplotlib.use('Agg')` and none uses a
`%matplotlib` magic (measured 0 occurrences across all seven files). Under Agg, `plt.show()` is a
no-op that emits no `display_data`. The complete set of stored output types across all seven
executed notebooks is `stream` only — not a single `display_data` or `execute_result`.

15 `plt.show()` calls executed without error, but no image was captured to inspect.
**Figure correctness is therefore unverified by this run**, and this report does not claim otherwise.

### 3. Notebooks hardcode a `/tmp` binary path — open

`MF6_BIN = '/tmp/mf6.8.2_linux/bin/mf6'` in notebooks 01–06. That path did not survive this
container's replacement and had to be restored before execution. The durable discovery mechanism
(`FLOPY_SURROGATE_MF6`, already implemented in `env/mf6_env.py`) is not used by the notebooks.

## Provenance caveat

The run used the working tree as it stood: `main` @ `6789379` **plus** uncommitted edits made by a
concurrent author to `src/flopy_surrogate/cli.py` and `src/flopy_surrogate/env/flopy_env.py`. Reading
that diff shows the `--arch` choices and the train/run/compare command paths are unaffected, so the
07 result is attributable to the notebook repair — but it is **not** a clean-HEAD measurement.

## Artifacts

Executed notebooks, per-notebook logs, `*.metrics.json` and per-notebook MODFLOW work directories are
retained outside the repository under `/a0/usr/workdir/nb_run2/`. The intermediate pass (newline fix
only, before the second defect was found) is preserved under `nb_run2/pass1/`.

## Reproducing this report

A reviewer needs an independent MODFLOW 6 binary at the hardcoded path, or the notebooks edited to use
the environment-discovery path. See `project_management/EXTERNAL_LIMITATIONS.md` EXT-01 and EXT-07.