# Multi-objective optimisation and coupled uncertainty (roadmap R8.4)

Single-objective calibration answers *"what unknowns fit these observations?"*.
Real calibration rarely stops there: heads, flows and concentrations pull the
same unknown in different directions, and a single weighted objective hides the
choice you made. This page covers the long-term tier of R8.4 — several named
objectives over one state space, the trade-off surface between them, and the
parameter uncertainty that carries through.

Nothing here replaces a multi-response MODFLOW 6 parameter estimation run. The
optimiser fits the **surrogate's** sensitivities.

## Set up conflicting observations

The example below uses one unknown — hydraulic conductivity — and two
objectives that disagree about it. Head cell 0 rises with the unknown, flow cell
0 falls with it, so no single value satisfies both. The conflict is deliberate:
a front over agreeing objectives would be a set of identical points.

```python
import numpy as np
import torch

from flopy_surrogate import (
    CalibrationSpace, FreeParameter, MultiObjectiveCalibrator,
    MultiObjectiveProblem, Observation, ObservationSet, Objective,
    non_dominated, propagate_coupled, scan_pareto,
)
from flopy_surrogate.core.state import StateSpace, VariableSpec

space = StateSpace([
    VariableSpec("head", 2, shape=(2,), units="m"),
    VariableSpec("flow", 2, shape=(2,), units="m3/d"),
    VariableSpec("k", 2, shape=(2,), domain="parameter", units="m/d"),
])
calibration = CalibrationSpace(space, [FreeParameter("k", -5.0, 5.0)])


class Coupled(torch.nn.Module):
    """Head cell 0 rises with the unknown, flow cell 0 falls with it."""

    def forward(self, x):
        out = x.clone()
        out[:, 0] = x[:, 0] + x[:, 4]
        out[:, 2] = x[:, 2] - x[:, 4]
        return out


base = np.zeros(space.total_size, dtype="float32")
problem = MultiObjectiveProblem([
    Objective("heads", ObservationSet(space, [
        Observation("head", [0], [3.0])]), weight=1.0),
    Objective("flows", ObservationSet(space, [
        Observation("flow", [0], [0.0])]), weight=2.0),
])

runner = MultiObjectiveCalibrator(Coupled(), problem, calibration, base,
                                  max_iter=400)
print(problem.names)
print(problem.weights_for())
print(calibration.size)
```

```text
('heads', 'flows')
{'heads': 1.0, 'flows': 2.0}
2
```

`size` is 2, not 6: only `k` is unknown, and it has two cells. The state space
has six packed entries, so the optimiser moves in a two-dimensional space while
every objective reads the full state.

## Scan the trade-off surface

`scan_pareto` fits one point per integer weight vector on the simplex and
returns a `MultiObjectiveSweep`.

```python
sweep = scan_pareto(runner, steps=4)
print(len(sweep.points))
for point in sweep.points:
    print(dict(sorted(point.weights.items())),
          {k: round(v, 9) for k, v in sorted(point.misfits.items())},
          np.round(point.vector, 6).tolist())
```

```text
5
{'flows': 1.0, 'heads': 0.0} {'flows': 0.0, 'heads': 4.5} [0.0, 0.0]
{'flows': 0.75, 'heads': 0.25} {'flows': 0.280057416, 'heads': 2.534832821} [0.748408, 0.0]
{'flows': 0.5, 'heads': 0.5} {'flows': 1.121992217, 'heads': 1.128011809} [1.497994, 0.0]
{'flows': 0.25, 'heads': 0.75} {'flows': 2.528560995, 'heads': 0.282147288} [2.248804, 0.0]
{'flows': 0.0, 'heads': 1.0} {'flows': 4.499987841, 'heads': 0.0} [2.999996, 0.0]
```

Five points, not four. For two objectives the grid holds
<latex>C(s+n-1, n-1) = C(5, 1) = 5</latex> weight vectors at `steps=4`.

Read the first and last rows together. Pure flows drives the unknown to `0.0`
and leaves the head misfit at `4.5`; pure heads drives it to `2.999996` and
leaves the flow misfit at `4.499988`. Everything between is a compromise, and
nothing dominates anything else:

```python
front = sweep.front
print(len(front), len(non_dominated(sweep.points)))
print(front is sweep.points)
```

```text
5 5
False
```

`front` is a computed **view**, so `front is sweep.points` is false even when
every point lies on the front. `sweep.points` still holds points the optimiser
did not converge, so a clean-looking front cannot hide unfinished work.

## The optimiser did not converge, and it says so

Every point above reports `converged=False`. That is the honest state of this
linear toy problem under a projected-gradient solver with a backtracking line
search: the iterate walks to the constrained optimum and then cannot find an
improving step.

```python
for point in sweep.points:
    print(point.result.iterations, "|", point.result.message)
```

```text
20 | no improving step found after 20 evaluations; stopped at the best iterate
140 | no improving step found after 140 evaluations; stopped at the best iterate
149 | no improving step found after 149 evaluations; stopped at the best iterate
167 | no improving step found after 167 evaluations; stopped at the best iterate
283 | no improving step found after 283 evaluations; stopped at the best iterate
```

The misfits are small and the reported stopping reason is truthful. Both facts
matter, which is why `converged` and `message` are separate fields rather than
one summary flag.

## Reported misfits are not what was minimised

Each point carries two different numbers, and confusing them is the easiest way
to misread a sweep. `misfits` is **unweighted** and measured through the
surrogate at the point's own vector, so points from different weight vectors
stay comparable. `scalarised_misfit` is the weighted objective the optimiser
actually descended.

```python
mid = sweep.points[2]
print(dict(sorted(mid.weights.items())))
print({k: round(v, 9) for k, v in sorted(mid.misfits.items())})
print(round(mid.scalarised_misfit, 12))
print(round(sum(mid.misfits.values()), 12))
```

```text
{'flows': 0.5, 'heads': 0.5}
{'flows': 1.121992217, 'heads': 1.128011809}
1.125002013083
2.250004026166
```

At equal weights the scalarised misfit is about half the raw sum, because the
solver minimises <latex>0.5 \sum w_i r_i^2</latex> while `misfits` reports raw
residual magnitudes. The ratio is not a universal constant — it depends on the
weights and on the residuals — so the two numbers are reported side by side
rather than one being derived from the other.

## Uncertainty, carried through the coupling

`propagate_coupled` takes the parameter covariance from the scalarised objective
set at these weights and splits the resulting state spread per variable. That
coupling is the point: unknowns that trade off against each other keep their
**off-diagonal** covariance instead of being treated as independent.

```python
uncertainty = propagate_coupled(runner, mid)
print(np.round(uncertainty.mean, 9).tolist())
print(np.round(uncertainty.std, 9).tolist())
print(np.round(uncertainty.covariance, 9).tolist())
print(sorted(uncertainty.per_variable))
print(np.round(uncertainty.spread("head"), 9).tolist())
print(np.round(uncertainty.spread("flow"), 9).tolist())
```

```text
[1.497993469, 0.0, -1.497993469, 0.0, 1.497993469, 0.0]
[0.9999995, 0.0, 0.9999995, 0.0, 0.9999995, 1000.012922267]
[[1.00002475, 0.0], [0.0, 1000025.749703598]]
['flow', 'head', 'k']
[0.9999995, 0.0]
[0.9999995, 0.0]
```

Two readings, both of which are the honest answer rather than a defect.

The `1000.012922267` spread sits on the second `k` cell. No objective observes
it, so it is unconstrained and keeps only the ridge floor — the covariance
entries `1.00002475` and `1000025.749703598` show the same split across the two
unknowns. An unknown nothing constrains cannot have a tight spread, and
reporting one would be fabrication.

The head and flow spreads are both `0.9999995` on cell 0 because the coupled
model moves those two cells in lockstep with the same unknown. A diagonal
parameter treatment would report the same numbers here and could not express
what happens when two unknowns are correlated, which is why `covariance` is
exposed rather than folded away.

## Serialising a point

Both result types serialise, and their dictionaries are **not** symmetric with
their dataclass fields.

```python
print(sorted(point.to_dict()))
print(sorted(uncertainty.to_dict()))
```

```text
['misfits', 'scalarised_misfit', 'vector', 'weights']
['covariance', 'mean', 'std', 'vector', 'weights']
```

Neither dictionary carries `per_variable` or `result`. Those are computed or
reconstructed properties, so a round-tripped object is not identical to the
original — read them from the live object, not from JSON.

## Reach the single-objective solver

`runner.solver(weights)` returns the underlying `Calibrator` for one weight
vector, so the R8.4 single-objective machinery stays available underneath.

```python
solver = runner.solver()
print(type(solver).__name__)
```

```text
Calibrator
```

## Scope

What this tier does **not** do:

- **No global guarantee.** Weighted-sum scalarisation over a simplex grid, fitted
  by projected gradient descent. Non-convex problems have local minima, and a
  front built from them inherits that.
- **No preference-free front selection.** `non_dominated` returns every point
  nothing else beats; it does not rank, weight or choose among them.
- **No constraint handling between objectives.** A point that satisfies heads
  and violates conservation is reported as a trade-off, not rejected. Physical
  admissibility is R8.5's job, and the two should be composed by the caller.
- **Linearised uncertainty only.** A Gauss-Newton covariance, not a sampled
  posterior.

## See also

- [Inverse Modelling](inverse.md) — the single-objective machinery this builds on
- [Physical Consistency](consistency.md) — checking whether a fit is admissible
- [API Reference](../api.md)
