# 3-D and Multi-Layer Surrogates

`FNO3DHeadPredictor` extends the Fourier Neural Operator to volumetric head fields, for models with several aquifer layers or an unsaturated zone.

## FNO3DHeadPredictor

```python
import torch

from flopy_surrogate import FNO3DHeadPredictor

nrow = ncol = 16
nlayer = 4
grid = nlayer * nrow * ncol  # 1024 cells

model = FNO3DHeadPredictor(
    in_dim=grid,
    out_dim=grid,
    nlayer=nlayer,
    nrow=nrow,
    ncol=ncol,
    modes=4,
    layers=2,
    width=16,
)

print(model(torch.randn(2, grid)).shape)  # torch.Size([2, 1024])
print(model.architecture_config())
```

| Parameter | Default | Description |
|---|---|---|
| `in_dim` / `out_dim` | – | Flattened grid size; use `nlayer * nrow * ncol` |
| `nlayer` | – | Number of vertical layers |
| `nrow` / `ncol` | – | Horizontal grid dimensions |
| `n_params` | `0` | Number of conditioning input parameters |
| `modes` | `4` | Spectral modes retained per Fourier layer |
| `layers` | `3` | Number of Fourier layers |
| `width` | `32` | Channel width |

`architecture_config()` is a method (call it) returning the resolved configuration as a dictionary, useful for logging and reproducibility records.

Memory grows with `nlayer * nrow * ncol * width`. Reduce `modes` or `width` before reducing `layers` if a large model does not fit.

## Letting the selector choose

`select_surrogate` accepts `dimension=3` and `nlayer`. Its decision is based on the **total** number of cells:

```
total_cells = nlayer * nrow * ncol
```

| Condition | Preferred architecture |
|---|---|
| `total_cells > 4096` | **FNO3D** |
| `nrow * ncol <= 400` | MLP family |
| `nrow * ncol <= 4096` | CNN |
| otherwise | FNO (2-D) |

```python
from flopy_surrogate import select_surrogate

# 5 x 32 x 32 = 5120 cells -> exceeds the 4096 threshold
model = select_surrogate(nrow=32, ncol=32, n_params=1, dimension=3, nlayer=5)
print(type(model).__name__)  # FNO3DHeadPredictor
```

> **Watch the threshold.** Layer count multiplies the cell count, so a small grid with many layers can still select a 2-D architecture: `select_surrogate(nrow=16, ncol=16, n_params=1, dimension=3, nlayer=4)` has 1024 total cells and returns an MLP-family model. Pass a larger grid, or construct `FNO3DHeadPredictor` explicitly when you need the 3-D operator regardless of grid size.

Use `validate=True` to have the selector briefly train each candidate and return the one with the lowest validation MSE; `budget_params` caps the parameter count while it builds candidates.

## Registering custom architectures

Architectures are looked up by name through the registry.

```python
from flopy_surrogate.models.registry import get_arch, list_archs, register_arch

print(list_archs())
# ['cnn', 'fno', 'fno3d', 'lstm', 'mlp', 'residual_mlp', 'unet']

print(get_arch("fno3d").__name__)  # FNO3DHeadPredictor


@register_arch("my_3d")
class MyFNO3D(FNO3DHeadPredictor):
    """Project-specific 3-D variant."""


print("my_3d" in list_archs())  # True
```

`register_arch` raises `ValueError` if the name already exists; `get_arch` raises `KeyError` and lists the available names when a lookup fails.

The registry is a standalone name-to-class lookup exported from `flopy_surrogate.models`. Note that neither the CLI's `--arch` flag nor `select_surrogate` consults it — both map architecture names directly to classes — so register a custom architecture for your own name-based dispatch, or construct it explicitly.

## Next steps

- Compare all architectures → [Architectures](architectures.md)
- Measure prediction spread → [Uncertainty Quantification](uncertainty.md)
- Command-line usage → [Command Line Interface](cli.md)