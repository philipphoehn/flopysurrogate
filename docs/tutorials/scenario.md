# Scenario rollouts (roadmap R8.3)

A surrogate trained under one set of stresses can be asked what happens under
a different pumping plan, a different recharge regime, or an entirely new
management scenario. This page shows how to describe such a scenario, integrate
it forward in time, and — just as important — establish whether the answer can
be trusted.

Three pieces do the work:

| Piece | Responsibility |
| --- | --- |
| `ForcingSchedule` | user-controlled stresses, one row per timestep |
| `TrainingEnvelope` | the range of forcing the model was trained on |
| `rollout` | forced transient integration returning a `ScenarioResult` |

The forcing is *prescribed, never predicted*. You decide the stresses; the
surrogate decides the physical response.

## Declare a forcing schedule

A schedule names the parameter-domain variables of a state space and holds one
row per timestep.

```python
import numpy as np

from flopy_surrogate import ForcingSchedule, StateSpace, VariableSpec

space = StateSpace(
    [
        VariableSpec("head", 16, shape=(4, 4), units="m"),
        VariableSpec("pumping", 16, domain="parameter", units="m3/d"),
    ]
)

schedule = ForcingSchedule(
    {"pumping": np.zeros((5, 16), dtype="float32")},
    space=space,
)

print(len(schedule))
print("pumping" in schedule)
print(schedule.space is space)
```

Every parameter variable must be supplied, and the width of each array must
match the variable size. A one-dimensional array is broadcast across steps, so
it is the natural way to express a steady stress:

```python
steady = ForcingSchedule(
    {"pumping": np.full(16, 250.0, dtype="float32")},
    space=space,
)

print(steady.n_steps)
print(np.allclose(steady.at_step(99)["pumping"], 250.0))
```

The stored arrays are copies, so mutating your own buffer afterwards cannot
change a schedule that has already been built.

## Roll out a scenario

`rollout` integrates a surrogate forward under a schedule. Each step consumes
the previous step's output, so the state evolves instead of being re-predicted
from the initial condition.

```python
import numpy as np

from flopy_surrogate import (
    ForcingSchedule,
    MultiVariablePredictor,
    MultiVariableState,
    StateSpace,
    VariableSpec,
    rollout,
)

space = StateSpace(
    [
        VariableSpec("head", 4, shape=(1, 2, 2)),
        VariableSpec("pumping", 4, domain="parameter"),
    ]
)

model = MultiVariablePredictor(
    space, arch="mlp", arch_kwargs={"hidden_dims": (8,)}
)

initial = MultiVariableState(
    space,
    {
        "head": np.zeros(4, dtype="float32"),
        "pumping": np.zeros(4, dtype="float32"),
    },
)

schedule = ForcingSchedule(
    {"pumping": np.zeros((3, 4), dtype="float32")},
    space=space,
)

result = rollout(model, space, initial, schedule)

print(len(result))
print(result.regime)
print(sorted(result.trajectory))
print(result.trajectory["head"].shape)
```

Your initial state is not modified, whatever the rollout does.

## Read the scenario result

A `ScenarioResult` is a sequence of `MultiVariableState` objects plus a regime
label and an optional anchoring log.

```python
first = result[0]

print(sorted(first.names))
print(first["head"].shape)
print(first.vector.shape)

for step, state in enumerate(result):
    print(step, float(state["head"].mean()))
```

The `trajectory` property stacks every step into one array per variable, which
is what a plot or a benchmark comparison wants.

```python
head = result.trajectory["head"]

print(head.shape)
print(head.dtype)
```

## Classify the regime before you trust the answer

The roadmap is explicit that *a scenario result is only meaningful when its
regime is stated*. Interpolation predicts conditions already represented in the
training data; extrapolation predicts conditions the surrogate has never seen.

A `TrainingEnvelope` records the per-element range of the forcing variables.

```python
import numpy as np

from flopy_surrogate import (
    ForcingSchedule,
    StateSpace,
    TrainingEnvelope,
    VariableSpec,
    classify_regime,
)

space = StateSpace(
    [
        VariableSpec("head", 4),
        VariableSpec("pumping", 4, domain="parameter"),
    ]
)

envelope = TrainingEnvelope(
    mins={"pumping": np.zeros(4, dtype="float32")},
    maxs={"pumping": np.full(4, 10.0, dtype="float32")},
)

inside = ForcingSchedule(
    {"pumping": np.full((2, 4), 5.0, dtype="float32")}, space=space
)
outside = ForcingSchedule(
    {"pumping": np.full((1, 4), 1.0e4, dtype="float32")}, space=space
)

print(classify_regime(inside, envelope))
print(classify_regime(outside, envelope))
print(classify_regime(inside, None))
```

The last line is the important one. Without an envelope the result is reported
as `extrapolation` rather than silently trusted, because an unmeasured forcing
distribution is not evidence of in-distribution behaviour.

A scenario that crosses the boundary part-way is labelled `mixed`, which is the
honest answer for a plan that starts inside the training range and then steps
outside it:

```python
straddling = ForcingSchedule(
    {
        "pumping": np.array([[5.0] * 4, [1.0e4] * 4], dtype="float32")
    },
    space=space,
)

print(classify_regime(straddling, envelope))
```

The label is decided per variable and per step, so a single element outside the
envelope is enough to make the whole scenario `mixed`.

Pass the envelope to the rollout and the label comes back on the result:

```python
from flopy_surrogate import rollout

labelled = rollout(model, space, initial, inside, envelope=envelope)

print(labelled.regime)
```

## Measuring the envelope from training data

`TrainingEnvelope.from_trajectories` measures the parameter-domain slices of
packed training trajectories, so the envelope cannot be wider than the state
domain by accident.

```python
import numpy as np

from flopy_surrogate import TrainingEnvelope

traj = np.zeros((6, space.total_size), dtype="float32")
traj[:, space.state_size :] = np.linspace(0.0, 4.0, 6)[:, None]

measured = TrainingEnvelope.from_trajectories([traj], space)

print(sorted(measured.mins))
print(measured.mins["pumping"])
print(measured.maxs["pumping"])
```

Each trajectory is a 2-D array of shape `n_steps` by `total_size`; a 1-D vector
is treated as a single frame. Trajectories with a different width, a different
rank, or no frames at all raise instead of producing a meaningless envelope.

## Anchoring to reference simulation output

Long rollouts drift. Passing an environment lets the surrogate be corrected
against reference output part-way through, which is the same rebase idea used
elsewhere in the package.

```python
import numpy as np

from flopy_surrogate import rollout


class ReferenceModel:
    """Stand-in for a MODFLOW 6 environment."""

    def step(self, n):
        return np.full(space.total_size, 2.5, dtype="float32")


model.horizon = 2
anchored = rollout(
    model, space, initial, schedule, env=ReferenceModel()
)

print(anchored.n_rebases)
print(anchored.rebase_log)
```

The interval comes from the model's `horizon` attribute and defaults to `1`.
Anchoring fires on the steps where `(step + 1) % horizon == 0`, so for a
three-step schedule:

| `horizon` | steps anchored | `n_rebases` |
| --- | --- | --- |
| 1 | 0, 1, 2 | 3 |
| 2 | 1 | 1 |
| 3 | 2 | 1 |

The environment's `step` is called with `n` set to that horizon. A state-width
result updates the state variables only; a full packed vector updates
everything; a tuple has its first element used.

Anchoring is best effort by design. A failing environment, or a result matching
neither the state width nor the full width, is logged and recorded as not
rebased — the rollout continues on the surrogate prediction rather than
aborting a long scenario:

```python
class BrokenModel:
    def step(self, n):
        raise RuntimeError("mf6 failed")


continued = rollout(
    model, space, initial, schedule, env=BrokenModel()
)

print(len(continued))
print(continued.n_rebases)
print([entry["rebased"] for entry in continued.rebase_log])
```

## Query at requested simulation times

A rollout advances in discrete timesteps, but a scenario is usually compared
against a MODFLOW output at a specific time. Pass `times=` when building the
schedule to attach a simulation-time axis, and the result can then answer for
any time inside the simulated span.

```python
from flopy_surrogate import ForcingSchedule, rollout

timed = ForcingSchedule(
    {"pumping": np.full((4, 4), 100.0, dtype="float32")},
    space=space,
    times=[0.0, 0.5, 3.0, 30.0],
)

timed_result = rollout(model, space, initial, timed)

print(timed_result.time_span)
print(len(timed_result))
print(timed_result.state_at_time(1.75)["head"].shape)

try:
    timed_result.state_at_time(31.0)
except ValueError as error:
    print(error)
```

The axis may be non-uniform — the timesteps above are 0.5, 2.5 and 27 time
units apart. It must be finite and strictly increasing, with one entry per
step. A non-monotonic axis is refused rather than sorted silently, because
every time query would then be meaningless.

`state_at_time` interpolates linearly between the bracketing timesteps, and it
is deliberately stricter than `at_step`:

| Query | Behaviour outside the simulated span |
| --- | --- |
| `at_step(99)` | clamps to the last step, by design |
| `state_at_time(99)` | raises `ValueError` |

Refusing is the point. A time beyond the simulated window is an unmeasured
region, and blending onto an endpoint would present an extrapolation as if it
were a prediction.

Two details worth knowing:

- The axis travels with the schedule, so `to_dict()` and `from_dict()`
  round-trip it. Schedules saved before the axis existed still load.
- Interpolation covers the whole state vector, so the forcing slice at an
  intermediate time is interpolated too, not snapped back to a timestep.

Without `times=` the result carries no timeline at all: `time_span` is `None`
and `state_at_time` raises, instead of letting a step count pass for a period.

## Scope

This page implements the transient rollout machinery for a multi-variable state
space: prescribed forcing, forward integration, per-step results, regime
labelling, time-axis queries and optional reference anchoring.

Still open in R8.3, and deliberately not implied by anything above:

- **Multi-domain forcing breadth.** The roadmap lists alternative recharge
  conditions and changing boundary conditions as separate capabilities. Here a
  stress is any parameter-domain variable, so expressing them depends on which
  variables the R8.1 state space declares.
- **Scenario comparison tooling.** Running two schedules and diffing them is
  left to the caller.
- **Validation on unseen configurations.** R8.5 requires evidence against
  reference MODFLOW 6 runs on configurations the surrogate has not seen. That
  evidence does not exist yet for scenarios.

## See also

- [Multi-variable states](multi_variable.md) — declaring the state space used above
- [Adaptive rebase](adaptive_rebase.md) — the rebase concept the anchoring extends
- [Roadmap](../roadmap.md) — the full R8.3 ambition and its open items
