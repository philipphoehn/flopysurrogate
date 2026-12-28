# Physical Consistency and Validation (R8.5)

A surrogate can be accurate on the cases it was trained on and still break a
law of physics on the first case it was not. This page covers the three checks
that measure a declared physical property and report what they measured.

The contract is narrow on purpose: **the checks never invent a threshold.** A
tolerance is always supplied by the caller. Without one, the result is
`unassessed` — measured, but not judged — rather than a silent pass.

```python
from flopy_surrogate import (
    CHECK_FAILED,
    CHECK_PASSED,
    CHECK_UNASSESSED,
    ConsistencyReport,
    check_accuracy,
    check_budget_closure,
    check_error_vs_spread,
)

print(CHECK_PASSED, CHECK_FAILED, CHECK_UNASSESSED)
```

```text
passed failed unassessed
```

## The three verdicts

Every result in this module carries one of three verdicts. `VERDICTS` is the
taxonomy itself.

| Verdict | Meaning |
| --- | --- |
| `passed` | the measured quantity is within the stated tolerance |
| `failed` | the measured quantity exceeds it |
| `unassessed` | no evidence either way — no tolerance, or an undefined ratio |

`unassessed` is a real outcome, not a placeholder. It exists so that an
artefact cannot claim conservation it never measured.

## 1. Budget closure

Mass balance is an identity, not a tolerance: inflow must equal outflow plus
accumulation. The check reports the residual per step and the worst relative
residual.

```python
import numpy as np

report = check_budget_closure(
    inflow=[1.0e3, 1.2e3, 900.0],
    outflow=[600.0, 700.0, 500.0],
    accumulation=[400.0, 500.0, 400.0],
    tolerance=1e-6,
)

print(report.verdict)
print(report.n_steps, report.n_violations)
print(report.residual.tolist())
print(report.worst)
print(report.message)
```

```text
passed
3 0
[0.0, 0.0, 0.0]
0.0
passed: worst relative residual 0 against tolerance 1e-06 over 3 step(s)
```

A budget that does not balance is reported, not excused. Move 100 units of the
first period's outflow and the residual appears:

```python
leaky = check_budget_closure(inflow=[1000.0], outflow=[600.0], accumulation=[300.0])

print(leaky.verdict)
print(leaky.residual.tolist(), leaky.relative_residual.tolist())
print(leaky.n_violations)
print(leaky.message)
```

```text
failed
[100.0] [0.1]
1
failed: worst relative residual 0.1 against tolerance 1e-06 over 1 step(s); 1 step(s) exceed the tolerance
```

### When the balance is empty

If every reference magnitude is zero the relative residual is undefined —
there is nothing to divide by. The check refuses to read that as conservation:

```python
empty = check_budget_closure(inflow=[0.0], outflow=[0.0], accumulation=[0.0])

import json

print(empty.verdict)
print(empty.message)
print(json.dumps({"worst": empty.to_dict()["worst"]}, allow_nan=False))
```

```text
unassessed
unassessed: every reference magnitude is zero, so the relative residual is undefined and the balance carries no evidence
{"worst": null}
```

The `worst` attribute stays `nan` because the quantity genuinely is undefined.
Serialisation maps non-finite values to `null`, so `json.dumps` with
`allow_nan=False` still succeeds instead of emitting the bare `NaN` token that
strict JSON parsers reject. The measurement is not falsified into a zero — it
is declared absent.

The `scale` argument replaces the per-step reference magnitude with a
caller-supplied one, which is what you want when fluxes span orders of
magnitude across a model and a per-step maximum would hide a small violation.

## 2. Per-variable accuracy

A single RMSE over the packed state is dominated by whichever variable has the
largest magnitude. `check_accuracy` measures every variable separately and
judges each against its own stated bound.

```python
predictions = {
    "head": np.array([100.0, 101.5, 99.0, 100.5], dtype="float32"),
    "conductivity": np.array([1.0e-4, 2.0e-4, 3.0e-4, 4.0e-4], dtype="float32"),
}
truth = {
    "head": np.array([100.0, 100.0, 100.0, 100.0], dtype="float32"),
    "conductivity": np.array([1.0e-4, 2.0e-4, 3.0e-4, 4.0e-4], dtype="float32"),
}

acc = check_accuracy(
    predictions, truth, tolerance={"head": 2.0, "conductivity": 1.0e-5}
)

print(acc.verdict)
print(acc.verdicts)
for name in sorted(acc.metrics):
    print(name, acc.metrics[name])
print(acc.message)
```

```text
passed
{'head': 'passed', 'conductivity': 'passed'}
conductivity {'mae': 0.0, 'rmse': 0.0, 'max_abs': 0.0, 'nse': 1.0}
head {'mae': 0.75, 'rmse': 0.9354143466934853, 'max_abs': 1.5, 'nse': nan}
passed: judged 2 of 2 variable(s); largest rmse 0.935414 on 'head'
```

Two things in that output are deliberate.

**The head's `nse` is `nan`.** The target is constant at 100.0, so its variance
is zero and the Nash-Sutcliffe efficiency is undefined. The module reports
`nan` rather than inventing a value. Like the budget case, this serialises as
`null` while the attribute stays undefined.

**The conductivity bound is `1e-5` on a variable of magnitude `1e-4`.**
`check_accuracy` judges RMSE against the bound without rescaling it. A
comparison this tight is only meaningful because the error is exactly zero;
on a real prediction it would fail. Choose bounds in the variable's own units.

### No tolerance means no judgement

```python
unjudged = check_accuracy(predictions, truth)
print(unjudged.verdict)
print(unjudged.message)
```

```text
unassessed
unassessed: no tolerance was supplied, so the accuracy is measured but not judged
```

A scalar `tolerance` is expanded across every variable, so one bound can be
applied to the whole state. A mapping bound that names a variable absent from
the metrics raises rather than being ignored.

Packed vectors work too: pass the `space` the state was built with and the
metrics are reported per component. Note that the unpacked components appear
**alongside** the caller's own key, so a packed input yields metrics for each
variable *and* for the packed vector itself — inherited unchanged from
`per_variable_metrics`.

## 3. Error against quoted spread

An uncertainty estimate is a claim: *the error I made is of this order*. This
check scores that claim directly by comparing the absolute error to the quoted
spread.

For each element,

<latex>z_i = |p_i - t_i| / s_i</latex>

where <latex>s_i > 0</latex> is the quoted spread. A spread that matches the
error actually made gives <latex>z</latex> of order one.

The demonstration below makes one prediction 8.0 too high and asks whether the
quoted spread was honest about it.

```python
actual = np.array([100.0, 101.5, 99.0, 100.5])
predicted = np.array([108.0, 101.5, 99.0, 100.5])  # one element off by 8.0

overconfident = check_error_vs_spread(
    actual, predicted, np.full(4, 0.5), tolerance=1.0
)
honest = check_error_vs_spread(actual, predicted, np.full(4, 8.0), tolerance=1.0)

print(overconfident.verdict, np.asarray(overconfident.z).tolist())
print("mean_z", overconfident.mean_z, "max_z", overconfident.max_z)
print(overconfident.share_exceeding)
print(overconfident.message)
print()
print(honest.verdict, "mean_z", honest.mean_z, "max_z", honest.max_z)
```

```text
failed [16.0, 0.0, 0.0, 0.0]
mean_z 4.0 max_z 16.0
0.25
failed: mean z 4 exceeds tolerance 1; the quoted spread is overconfident for 25.0% of elements

passed mean_z 0.25 max_z 1.0
```

The same error, the same verdict criterion: a spread of 0.5 is overconfident
and a spread of 8.0 is honest.

### The verdict keys on the mean

`CHECK_FAILED` is raised when `mean_z` exceeds the tolerance. `max_z` and
`share_exceeding` are reported for diagnosis but do **not** gate the verdict.
That has a consequence worth knowing before you rely on the check: a single
large error is only caught while it is a large enough fraction of the sample.

With one element off by <latex>z = 20</latex> and <latex>\text{tol} = 1</latex>,
the verdict flips at <latex>n = z / \text{tol} = 20</latex>:

```text
n =  19   mean_z 1.052632   verdict failed
n =  20   mean_z 1.000000   verdict passed
n =  21   mean_z 0.952381   verdict passed
```

At <latex>n = 20</latex> the mean is exactly 1.0, and the test is
`mean_z > tol`, so it passes. For a state of tens of thousands of cells, a lone
wild cell cannot fail this check on its own. Read `max_z` and
`share_exceeding` alongside the verdict when a single localised failure is what
you are hunting for.

A spread of zero or less raises rather than scoring, because "zero uncertainty"
is not a claim the check can evaluate.

## Combining the three

`ConsistencyReport` holds whichever checks were actually run. A missing check
is `None`, never a pass.

```python
combined = ConsistencyReport(
    accuracy=check_accuracy(predictions, truth, tolerance={"head": 2.0}),
    closure=check_budget_closure(
        inflow=[1000.0], outflow=[600.0], accumulation=[300.0]
    ),
    spread=overconfident,
)

print(combined.verdicts)
print(combined.ok)
print(sorted(combined.to_dict()["checks"]))
```

```text
{'accuracy': 'passed', 'closure': 'failed', 'spread': 'failed'}
False
['accuracy', 'closure', 'spread']
```

`ok` is `True` only when every check that was run passed. An unassessed check
blocks a clean claim, and an empty report is not `ok` — absence of evidence is
not evidence of consistency.

```python
print(ConsistencyReport().ok)
```

```text
False
```

## What this does and does not prove

**Does.** Report whether a declared physical identity holds, whether per-variable
accuracy meets a stated bound, and whether a quoted spread was honest about the
error actually made. Every number it prints is measured.

**Does not.** Validate against physics you did not supply. `check_budget_closure`
checks the numbers you hand it balance; it cannot know whether your outflow
term was computed correctly. It is a bookkeeping check on a declared identity,
not an independent reference simulation.

The systematic validation against unseen MODFLOW 6 configurations that R8.5
envisions remains open, and it is the part that can produce evidence *against*
the surrogate.

## See also

- [Multi-variable states](multi_variable.md) — the per-variable metrics these checks reuse
- [Uncertainty](uncertainty.md) — where a quoted spread comes from
- [API reference](../api.md) — full signatures
