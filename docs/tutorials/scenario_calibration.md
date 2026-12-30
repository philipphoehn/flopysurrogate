# Calibrating forcing against transient observations (roadmap R8.4)

Roadmap R8.4 needed two halves that existed but did not meet.
:mod:`~flopy_surrogate.core.scenario` rolls a surrogate forward under a
prescribed forcing, and :mod:`~flopy_surrogate.core.inverse` calibrates unknowns
against observations. A calibration fitted **one state snapshot**; a scenario
consumed a forcing the caller already knew. Nothing joined them.

:mod:`~flopy_surrogate.core.scenario_fit` is that join. It fits prescribed
forcing to a monitoring-well **time series** by rolling the surrogate out under
a candidate schedule and comparing every observed step.

Nothing here replaces a transient MODFLOW 6 parameter estimation run. The
optimiser fits the **surrogate's** sensitivities.

## Why the unknown lives in the forcing, not the state

:func:`~flopy_surrogate.core.scenario.rollout` treats every parameter-domain
variable as prescribed. At every step it replaces the parameter slice of the
prediction by calling ``next_state.with_values(schedule.at_step(step))``.

An unknown written into the state is therefore erased before any observation can
see it. The only place an unknown can act is the forcing itself.

There is a second trap. Step 0 is predicted from `initial_state`, which the
schedule never touches, so setting only the schedule would leave an unknown with
**exactly zero sensitivity** to any observation taken at step 0 — a dead zone
rather than a fit. The unknown is therefore applied in two places from one
vector: the initial state's parameter rows and every schedule row.

## Set up a transient calibration

One unknown (abstraction rate), three observed steps. The toy model sets head to
`-gain * sum(pumping)`, so the true answer for an observed head of `-1.0` at
`gain=0.5` is a pumping rate of `2.0`.

```python
import numpy as np

from flopy_surrogate import (
    CalibrationSpace, FreeParameter, Observation, ScenarioCalibrator,
    TransientObservationSet, calibrate_scenario,
)
from flopy_surrogate.core.scenario import ForcingSchedule
from flopy_surrogate.core.state import MultiVariableState, StateSpace, VariableSpec


class Aquifer:
    """Head drops with total abstraction: head = -gain * sum(pumping)."""

    def __init__(self, space, gain=0.5):
        self._head = space.slice_of("head")
        self._pumping = space.slice_of("pumping")
        self.gain = float(gain)

    def forward(self, packed):
        out = np.array(packed, dtype="float32").copy()
        out[self._head] = -self.gain * float(np.sum(out[self._pumping]))
        return out


space = StateSpace([
    VariableSpec("head", 1, shape=(1,), units="m"),
    VariableSpec("pumping", 1, domain="parameter", units="m3/d"),
])

prior = ForcingSchedule(
    {"pumping": np.zeros((3, 1), dtype="float32")}, space=space
)
observations = TransientObservationSet(space, [
    Observation("head", [0], [-1.0], step=0),
    Observation("head", [0], [-1.0], step=1),
    Observation("head", [0], [-1.0], step=2),
])
calibration = CalibrationSpace(space, [FreeParameter("pumping", 0.0, 10.0)])
initial = MultiVariableState(space, {
    "head": np.zeros(1, dtype="float32"),
    "pumping": np.zeros(1, dtype="float32"),
})

calibrator = ScenarioCalibrator(
    Aquifer(space), observations, prior, calibration, initial
)
print(calibrator.unknown_names, calibrator.size)
print(observations.steps)
print(calibrator.misfit(calibration.initial_vector()))
```

```text
('pumping',) 1
(0, 1, 2)
1.5
```

The initial misfit is `1.5`, not `1.0`. The objective is
<latex>0.5 \sum r^2</latex>, and three observed steps each carry a residual of
`1.0`, so the sum is <latex>0.5 \times 3 = 1.5</latex>. A transient misfit stays
in the same units as a snapshot fit and equals the sum of the per-step snapshot
misfits.

`size` is `1`, not the state space's packed width: one unknown cell. The
`FreeParameter` must name a **parameter-domain** variable, which
`CalibrationSpace` enforces:

```python
try:
    CalibrationSpace(space, [FreeParameter("head", 0.0, 5.0)])
except ValueError as exc:
    print(exc)
```

```text
CalibrationSpace: 'head' is a state-domain variable; only parameter-domain variables can be unknowns
```

## Run the fit

```python
result = calibrator.run()
print(result.converged, result.iterations)
print(result.message)
print(np.round(result.vector, 6))
print(result.misfit)
```

```text
False 600
optimiser budget exhausted after 200 steps
[1.999042]
3.438800657562524e-07
```

Three things are worth reading carefully here.

**`converged` is `False` and `iterations` is 600.** `max_iter` counts *outer*
optimiser steps, not misfit evaluations. Each outer step also evaluates the
finite-difference Jacobian at `size + 1` forward passes and may backtrack, so
`iterations` exceeds `max_iter` by a wide margin rather than being capped by it.
The run reached a misfit of `3.44e-07` and then could not find a further
improving step within its budget. `message` says which condition stopped it,
because "it stopped" alone does not say whether the answer can be trusted.

**The vector is `1.999042`, not `2.0`.** A tiny misfit is not an exact answer,
and the reported misfit is measured **at the returned vector** rather than at
the best iterate seen on the way.

**`converged` is setup-dependent.** The same solver reports `True` on the
shorter two-step example in the API reference. Do not read a `False` verdict as
"the fit failed"; read `message`.

## What was actually simulated

A misfit number alone does not tell a caller what forcing produced it, so the
result carries the schedule and the initial state it implies.

```python
print(sorted(result.schedule.names), result.schedule.n_steps)
print(np.round(result.schedule.at_step(0)["pumping"], 6))
print(np.round(result.initial_state["pumping"], 6))
for variable, stats in result.per_variable.items():
    print(variable, {k: round(v, 9) for k, v in stats.items()})
```

```text
['pumping'] 3
[1.999042]
[1.999042]
head {'n': 3.0, 'rmse': 0.000478804, 'max_abs': 0.000478804, 'misfit': 3.44e-07}
```

The same unknown appears in both the step-0 forcing row and the initial state's
parameter rows. That duplication is the dead-zone fix described above, and this
is where you can see it. Use `state["pumping"]` rather than `state.field(...)`
for a variable declared without a `shape`; `field()` reshapes to a declared grid
and refuses a shapeless variable.

## The step-0 dead zone, demonstrated

Set the unknown by hand to `4.0` and look at what step 0 predicts. If the
unknown were applied only to the schedule, the step-0 head would still be `0.0`
and the unknown would have no sensitivity to that observation.

```python
vector = np.array([4.0])
schedule = calibrator.schedule_for(vector)
state = calibrator.initial_state_for(vector)
print(np.round(schedule.at_step(0)["pumping"], 6))
print(np.round(state["pumping"], 6))
print(np.round(calibrator.predict(vector)[0]["head"], 6))
```

```text
[4.]
[4.]
[-2.]
```

Step 0 predicts a head of `-2.0`, which is `-0.5 * 4.0`. The unknown reaches the
first observation.

## Per-step and per-variable diagnostics

`per_step` splits the misfit across observed steps and `per_variable` across
observed variables, both measured at a vector you choose rather than only at the
result.

```python
print(sorted(calibrator.per_variable(result.vector)["head"]))
for step, value in calibrator.per_step(result.vector).items():
    print(step, f"{value:.6g}")
```

```text
['max_abs', 'misfit', 'n', 'rmse']
0 1.14627e-07
1 1.14627e-07
2 1.14627e-07
```

Steps are ordered ascending, and the three per-step values sum to the reported
`3.44e-07` total.

## The one-call form

`calibrate_scenario` constructs a calibrator and runs it once.

```python
result = calibrate_scenario(
    Aquifer(space), observations, prior, calibration, initial
)
print(np.round(result.vector, 6), bool(result.misfit < 1e-9))
```

```text
[1.999042] False
```

The second value is `False`, and that is the honest answer: the misfit is
`3.44e-07`, which is small but is **not** below `1e-9`. A threshold is a claim
about precision, so pick one your problem can actually support rather than
assuming a tidy tolerance.

## Guards that refuse rather than guess

```python
try:
    ScenarioCalibrator(
        Aquifer(space), observations, prior, calibration, initial,
        max_iter=-1,
    )
except ValueError as exc:
    print(exc)

short_prior = ForcingSchedule(
    {"pumping": np.zeros((1, 1), dtype="float32")}, space=space
)
try:
    ScenarioCalibrator(
        Aquifer(space), observations, short_prior, calibration, initial
    )
except ValueError as exc:
    print(exc)
```

```text
ScenarioCalibrator: max_iter must be at least 1, got -1
ScenarioCalibrator: observations reach step 2 but the prior holds only 1 step(s); at_step() clamps instead of raising, so a short prior would silently simulate constant forcing past its end
```

The second guard is the important one. `ForcingSchedule.at_step` **clamps** an
out-of-range step instead of raising, so a short prior would hold the forcing
constant past its end. A calibration could then report a clean fit against a
schedule that was never simulated. A partial prior also cannot be *completed*
here: `rollout` requires the schedule to cover every parameter variable.

## Scope limits, stated plainly

- **Constant over the window.** A `CalibrationSpace` unknown has width
  `StateSpace.dim_of`, the per-cell size, so it cannot express a per-step series.
  One value per unknown cell is held for the whole rollout. Time-varying recharge
  is a follow-on, not a silent gap here.
- **Finite differences.** A rollout returns numpy-backed `MultiVariableState`
  objects, so autograd cannot reach the unknown. Sensitivities are central
  differences in parameter units, matching `Calibrator.jacobian`.
- **Local optimiser.** Projected gradient descent with backtracking, so a
  non-convex misfit surface can stop at a local minimum.
- **Linearised uncertainty only.** This module reports the misfit and its
  split; it does not propagate a posterior through the rollout. Posterior
  covariance and prediction spread live in
  :meth:`~flopy_surrogate.core.inverse.Calibrator.estimate_posterior` and
  :meth:`~flopy_surrogate.core.inverse.Calibrator.propagate`.

## See also

- [Scenario rollouts](scenario.md) — the rollout machinery this builds on.
- [Inverse modelling](inverse.md) — observations, unknowns and posterior UQ.
- [Observation time axis](../api.md) — `TransientObservationSet` and `step`.
