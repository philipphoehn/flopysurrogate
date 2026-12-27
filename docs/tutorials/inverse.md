# Inverse modelling and uncertainty (roadmap R8.4)

Inverse modelling turns a surrogate into an engine an outer loop can query
thousands of times. This page covers the three pieces that make that possible:
describing the unknowns, fitting them to observations, and reporting what the
fit leaves uncertain.

Nothing here replaces a MODFLOW 6 parameter estimation run. The calibrator
fits the **surrogate's** sensitivities, so its answer is only as good as the
surrogate behind it.

## Declare what you do not know

A `CalibrationSpace` is a list of `FreeParameter` entries over a `StateSpace`.
Each entry names a variable, the bounds of one cell and the initial guess.

```python
import numpy as np
from flopy_surrogate import CalibrationSpace, FreeParameter
from flopy_surrogate.core.state import StateSpace, VariableSpec

space = StateSpace([
    VariableSpec("head", 6, shape=(2, 3), units="m"),
    VariableSpec("conductivity", 6, shape=(2, 3), units="m/d", domain="parameter"),
])

calibration = CalibrationSpace(space, [
    FreeParameter("conductivity", np.full(6, -2.0), np.full(6, 2.0)),
])

print(calibration.names)
print(calibration.size)
```

`size` is the length of the unknown vector, which is generally **shorter** than
the state vector. Only conductivity is unknown here, so the vector has six
entries even though the state has twelve.

`spans()` tells you where each unknown lives inside the packed state:

```python
for name, free, state in calibration.spans():
    print(name, free, state)
```

## Describe the observations

An `ObservationSet` binds measured values to state positions. Every observation
carries a `weight`; a trusted observation gets a larger one.

```python
from flopy_surrogate import Observation, ObservationSet

observations = ObservationSet(space, [
    Observation("head", [0, 1, 2], [2.5, 2.5, 2.5], name="upstream"),
    Observation("head", [4, 5], [0.5, 0.5], weight=2.0, name="downstream"),
])

print(observations.variables)
print(observations.n_observations)
print(observations.offsets.tolist())
print(observations.weights.tolist())
```

`offsets` are **packed-state** indices, not field-local ones, so they line up
directly with a flat state vector.

## Calibrate

`calibrate` is the one-call form. It builds a `Calibrator`, runs it and returns
a `CalibrationResult`.

```python
import torch
from flopy_surrogate import calibrate

class Coupled(torch.nn.Module):
    """Toy surrogate: head is conductivity plus a constant offset."""

    def forward(self, x):
        k = x[:, 6:]
        return torch.cat([k + 1.0, k], dim=1)

base_state = np.zeros(12, dtype="float32")

result = calibrate(Coupled(), observations, calibration, base_state)

print(result.converged)
print(result.iterations)
print(f"{result.misfit:.6e}")
print(np.round(result.vector, 6).tolist())
```

Use `Calibrator` directly when you also want the sensitivities or the
propagated uncertainty.

```python
from flopy_surrogate import Calibrator

solver = Calibrator(Coupled(), observations, calibration, base_state)
print(solver.jacobian(result.vector).shape)
```

The defaults are `learning_rate=0.05`, `max_iter=200` and `tol=1e-8`.

## Read the calibration result

A `CalibrationResult` reports the fitted vector, the misfit **measured at that
vector**, the per-variable fit and the reason the run stopped.

```python
print(result.parameters())
print(result.per_variable)
print(result.message)
```

`per_variable` splits the fit by observed variable, because one aggregate misfit
is dominated by whichever variable carries the largest residual. Both `rmse` and
`misfit` in that report are measured on the **weighted** residual.

### `converged` is a relative criterion

A run is marked converged when the misfit improvement over the previous step
drops below `tol` **relative to the misfit so far**. It is not an absolute
misfit threshold, so a run can reach a very small misfit and still report
`converged=False`.

The example above is exactly that case: the misfit falls to about `4.1e-09`, yet
`converged` is `False` and the message reads "iteration budget exhausted".
Read `message` alongside `converged` — it is the only field that says *why* the
run stopped.

## Observation weight changes the answer, measurably

The objective is <latex>J = 0.5 \sum (w_i r_i)^2</latex>, so a weight of 2 means
twice the confidence and shrinks the posterior variance of that direction by
about a factor of four. Fitting three otherwise-identical problems that differ
only in one observation's weight:

```python
from flopy_surrogate import CalibrationResult

weight_results = {}
for weight in (1.0, 2.0, 4.0):
    weighted_obs = ObservationSet(
        space, [Observation("head", [0], [2.5], weight=weight, name="o")]
    )
    solver = Calibrator(Coupled(), weighted_obs, calibration, base_state)
    # Linearise at a fixed vector.  Running the optimiser would move it, because
    # the gradient depends on the weight too, and two things would change at once.
    fixed = CalibrationResult(calibration, np.zeros(6), 0.0, {})
    weight_results[weight] = (
        solver.estimate_posterior(fixed)[0, 0],
        solver.propagate(fixed).std[0],
    )

for weight, (variance, spread) in weight_results.items():
    print(f"{weight}  {variance:.8f}  {spread:.8f}")
```

| weight | posterior variance | prediction one-sigma |
|---|---|---|
| 1.0 | 0.99996515 | 0.99999950 |
| 2.0 | 0.24999129 | 0.49999975 |
| 4.0 | 0.06249782 | 0.24999988 |

The variance ratios are 4.0000 and 16.0000, so variance falls as
<latex>1/w^2</latex>; the one-sigma ratios are 2.0000 and 4.0000, so spread
falls as <latex>1/w</latex>. Both follow from the weighted Gauss-Newton Hessian
below.

The tutorial example above shows the same law inside one problem: the downstream
cells carry `weight=2.0` and report a one-sigma of `0.5`, exactly half the
`0.999998` reported for the unweighted upstream cells.

## Sensitivities

`jacobian` takes central finite differences of the model output with respect to
each unknown, at `2 * size + 1` forward passes.

```python
J = solver.jacobian(result.vector)
print(J.shape)
print(np.round(np.diag(J), 6).tolist())
```

The shape is `(len(indices), size)` where `indices` defaults to **every** output
element. Pass `observations.offsets` to get the observation Jacobian instead.

Steps are clipped into the bounds, and when only one side survives the clip a
one-sided difference is taken with the step actually used, so a reported
derivative always matches the perturbation that produced it.

## Parameter covariance and prediction uncertainty

`estimate_posterior` returns the covariance from the Gauss-Newton Hessian
<latex>H = J^T J</latex> at the reported parameters, using the **observation**
Jacobian because that is the data the unknowns are constrained by.

```python
covariance = solver.estimate_posterior(result)
print(covariance.shape)
print(np.round(np.diag(covariance), 6).tolist())
print(bool(np.allclose(covariance, covariance.T)))
```

A relative ridge (default `1e-6` of `max(diag(H))`) keeps a singular Hessian
usable, and `pinv` is used so a rank-deficient problem degrades instead of
raising.

`propagate` pushes that covariance through the sensitivity of the **whole
predicted state**, giving a one-sigma spread per predicted element:

```python
uncertainty = solver.propagate(result)

print(uncertainty.mean.shape, uncertainty.std.shape)
print(uncertainty.per_variable["head"]["std"])
print(uncertainty.per_variable["conductivity"]["std"])
```

Two things to read carefully in that output:

- The unobserved cell reports about `500.0`. That is the ridge speaking,
  <latex>1/\sqrt{10^{-6}/2}</latex>, not a physical spread. Where an unknown is
  genuinely unconstrained the estimate reports the prior width, not a measurement.
- Prediction spread is **not** scaled by how trustworthy an observation is beyond
  the covariance itself. The sensitivity used for the state is the unweighted one,
  so a more trusted observation tightens the parameters and the spread follows.

This is a different quantity from ensemble spread:
`EnsembleSurrogate.predict_with_uncertainty` measures disagreement between
network members, while `propagate` measures how far the prediction moves when the
unknowns move within their posterior covariance.

## Scope

This page implements the calibration machinery for a multi-variable state space:
unknown declaration, weighted observation fitting, finite-difference sensitivities
and linearised uncertainty propagation per variable.

Still open in R8.4, and deliberately not implied by anything above:

- **Multi-objective optimisation.** The roadmap's long-term tier. A single weighted
  objective is what `ObservationSet` expresses today; conflicting objectives are
  left to the caller.
- **Non-linear and global optimisation.** The calibrator is a projected gradient
  descent with backtracking. It is not a global optimiser and offers no guarantee
  against local minima.
- **Coupled-variable uncertainty propagation as a validated result.** The machinery
  propagates across every declared variable, but the roadmap asks for *evidence* on
  unseen configurations, which is R8.5's requirement and does not exist yet.
- **Validation against reference MODFLOW 6 runs.** Every number here is against the
  surrogate's own contract, not against physics.

## See also

- [Ensembles and uncertainty](uncertainty.md) — the other uncertainty estimate, from ensemble disagreement
- [Multi-variable states](multi_variable.md) — the state space the unknowns are declared over
- [Roadmap](../roadmap.md) — the full R8.4 ambition and its open items
