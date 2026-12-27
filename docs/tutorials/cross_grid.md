# Cross-Grid Transfer

**Roadmap R8.2 -- generalisation across MODFLOW 6 models and configurations**

A Fourier neural operator is not a lookup table over grid cells. It learns a
mapping between *functions*, so the same trained weights can be evaluated on a
finer or coarser discretisation of the same physical domain. This page shows how
to use that, and -- just as important -- how to find out whether a given model
can do it at all.

## Which architectures can transfer

Capability is **declared**, not guessed. Each model exposes `field_grid()`,
which returns the grid its output is laid out on, or `None` when the model emits
a dense vector that carries no spatial structure.

```python
import numpy as np
import torch

from flopy_surrogate import FNOHeadPredictor, UNetHeadPredictor, grid_capability

_ = torch.manual_seed(0)

fno = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8, modes=2, layers=1, width=8)
unet = UNetHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8, base_channels=4, depth=2)

print(grid_capability(fno))
print(grid_capability(unet))
print(fno.field_grid(), fno.native_grid(), fno.min_grid())
```

Three capability tiers exist:

| Capability | Meaning |
|---|---|
| `exact` | The network is an operator. It is re-evaluated on the target grid, so the result is a genuine forward pass at that resolution. |
| `resample` | The network only runs on its native grid. The output is interpolated onto the target grid afterwards. |
| `unsupported` | The output carries no spatial field, so no transfer is meaningful. A `ValueError` is raised instead of a plausible-looking answer. |

The distinction is not cosmetic. `CNNHeadPredictor` has a field-sized `out_dim`
and therefore *looks* spatial, but it flattens to a dense vector, so it is
honestly `unsupported` rather than silently resampled.

## Predicting on a different grid

`predict_on_grid` moves a field onto the target grid, runs the model, and returns
a flat vector on that grid.

```python
from flopy_surrogate import predict_on_grid

field = np.sin(np.linspace(0.0, np.pi, 64)).astype("float32")

fine = predict_on_grid(fno, field, (8, 8), (16, 16))
coarse = predict_on_grid(fno, field, (8, 8), (4, 4))

print(fine.shape)
print(coarse.shape)
print(fine.dtype)
```

Two properties are worth knowing about this call:

- It always runs in `eval` mode under `torch.no_grad()`, and it **restores the
  caller's original training mode** afterwards -- even when it raises.
- NumPy in gives NumPy out; a `torch.Tensor` in gives a `torch.Tensor` out.

For the `resample` tier the same function works, but the meaning is different: the
network only ever sees its native grid and the answer is interpolated. Check
`grid_capability(model)` before trusting a transferred result.

```python
from flopy_surrogate import CNNHeadPredictor

cnn = CNNHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8, base_channels=4, depth=2)
print(grid_capability(cnn))

try:
    predict_on_grid(cnn, field, (8, 8), (16, 16))
except ValueError as exc:
    print(exc)
```

## Moving a field between grids

`resample_state` interpolates a flat state vector without touching a network.
Use it to prepare training data on a common grid, or to bring MODFLOW output
onto the discretisation a surrogate expects.

```python
from flopy_surrogate import resample_state

coarse = resample_state(field, (8, 8), (4, 4))
upsampled = resample_state(field, (8, 8), (16, 16))

print(coarse.shape)
print(upsampled.shape)
```

The same function handles 3-D grids, where a leading layer axis is allowed:

```python
volume = np.zeros(2 * 4 * 4, dtype="float32")
print(resample_state(volume, (2, 4, 4), (2, 8, 8)).shape)
```

### Interpolation modes

`mode="linear"` and `mode="cubic"` work on both 2-D and 3-D grids and are the
default. The rank-specific aliases `bilinear`, `trilinear` and friends are
rejected for the wrong rank so a typo cannot silently select a different
interpolator.

```python
for mode in ("linear", "cubic", "nearest", "area"):
    out = resample_state(field, (8, 8), (16, 16), mode=mode)
    print(mode, out.shape, float(np.abs(out).max()))
```

Piecewise modes are conservative: resampling a constant field leaves it constant
under `linear`, `nearest` and `area`, which is the property you want from a
physical state field.

### Round trips

A downsample followed by an upsample of the same grid is **exactly** lossless
for area-weighted resampling, because the fine cells are exact integer
replicas of the coarse ones:

```python
back = resample_state(resample_state(field, (8, 8), (16, 16), mode="nearest"), (16, 16), (8, 8), mode="area")
print(np.allclose(back, field))
```

An up-then-down round trip on a smooth field is *not* exact in general --
interpolation is lossy -- so do not expect to recover the original values there.

## Grid limits and validation

A spectral network retains a fixed number of Fourier modes, so a target grid
cannot be arbitrarily small. `min_grid()` reports the smallest serviceable grid,
and `forward_at_grid` refuses anything below it.

```python
print(fno.min_grid())

try:
    fno.forward_at_grid(torch.zeros(1, 1), 1, 1)
except ValueError as exc:
    print(exc)
```

The input length must already match the target grid, so the length check fires
before the resolution check when the two disagree:

```python
try:
    fno.forward_at_grid(torch.zeros(1, 4), 1, 1)
except ValueError as exc:
    print(exc)
```

`predict_on_grid` validates before doing any work:

```python
try:
    resample_state(np.zeros(8, dtype="float32"), (8, 8), (4, 4))
except ValueError as exc:
    print(exc)

try:
    predict_on_grid(fno, field, (8, 8), (2, 4, 8))
except ValueError as exc:
    print(exc)
```

Mixed dimensionality is rejected rather than coerced. A 2-D head field and a
3-D head field describe different physical quantities, and silently flattening
one into the other would produce numbers with no meaning.

## Scope

This page covers the **discretisation** dimension of roadmap R8.2: geometry of
the output grid, spectral resolution limits, and honest capability reporting.

The remaining R8.2 transferability dimensions -- geometry and structure,
parameter distributions, boundary and initial conditions, and MODFLOW 6 package
combinations -- are open research directions in the roadmap and are **not**
implemented here. Transfer across them needs configurations to be represented
explicitly, which is what roadmap item 3 of the R8.1 architectural direction
describes.

## See also

- [3-D Surrogates](fno3d.md) -- the `FNO3DHeadPredictor` that motivates 3-D grids
- [Architectures](architectures.md) -- choosing a model in the first place
- [API Reference](../api.md) -- full signatures for the functions on this page