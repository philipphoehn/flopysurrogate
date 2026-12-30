# Choosing a Surrogate Architecture

FloPySurrogate ships six built-in architectures. The right choice depends on grid size, spatial structure, and compute budget.

## Decision Table

| Grid size (rows × cols) | Cells | Recommended | Why |
|---|---|---|---|
| ≤ 20 × 20 | ≤ 400 | **MLP** / **Residual MLP** | Small grids: a fully-connected network is sufficient and fast |
| 21 × 21 – 64 × 64 | 441 – 4096 | **CNN** | Moderate grids: spatial convolutions capture local head gradients efficiently |
| > 64 × 64 | > 4096 | **FNO** | Large grids: Fourier features model global interactions in O(N log N) |
| Multi-layer (≥ 2 layers) | – | **FNO-3D** | 3D grids: extends FNO to volumetric head fields |
| Long time sequences | – | **LSTM** | Temporal dynamics: sequential head evolution with memory |
| Need uncertainty | any | **UNet** + `EnsembleSurrogate` | Encoder–decoder structure pairs well with ensemble variance |

> **Tip:** When in doubt, call `select_surrogate(nrow, ncol, n_params)` and let the library pick for you.

## Architecture Details

### MLPHeadPredictor

A feed-forward network with configurable hidden layers.

```python
from flopy_surrogate import MLPHeadPredictor

model = MLPHeadPredictor(in_dim=100, out_dim=100, hidden_dims=(256, 512))
```

- **Best for:** small grids (≤ 400 cells), quick prototyping
- **Params:** ~200 k–1 M for typical 10×10 grids

### ResidualMLP

MLP with batch-norm residual blocks; better gradient flow for deeper stacks.

```python
from flopy_surrogate import ResidualMLP

model = ResidualMLP(in_dim=100, out_dim=100, hidden_dims=(128, 256), dropout=0.1)
```

- **Best for:** small–medium grids where a plain MLP underfits

### CNNHeadPredictor

Reshapes the 1-D head vector into a 2-D grid, applies stacked conv blocks with conditional pooling, then projects back.

```python
from flopy_surrogate import CNNHeadPredictor

model = CNNHeadPredictor(in_dim=1024, out_dim=1024, nrow=32, ncol=32, base_channels=32, depth=4)
```

- **Best for:** grids 21×21 through 64×64
- **Advantage:** weight sharing across space → fewer params than MLP at same capacity

### UNetHeadPredictor

Encoder–decoder with skip connections; preserves spatial resolution through bottleneck.

```python
from flopy_surrogate import UNetHeadPredictor

model = UNetHeadPredictor(in_dim=1024, out_dim=1024, nrow=32, ncol=32, base_channels=32, depth=3)
```

- **Best for:** grids with sharp spatial gradients (e.g. near pumping wells)

### FNOHeadPredictor

Fourier Neural Operator: learns in spectral domain, captures long-range interactions globally.

```python
from flopy_surrogate import FNOHeadPredictor

model = FNOHeadPredictor(in_dim=4096, out_dim=4096, nrow=64, ncol=64, modes=4, layers=3, width=32)
```

- **Best for:** grids > 4096 cells; scalable to 128×128 and beyond
- **Advantage:** O(N log N) complexity vs O(N²) for fully-connected

### FNO3DHeadPredictor

3D extension of FNO for multi-layer aquifer systems.

```python
from flopy_surrogate import FNO3DHeadPredictor

model = FNO3DHeadPredictor(
    in_dim=32768, out_dim=32768,
    nlayer=8, nrow=64, ncol=64,
    modes=4, layers=3, width=32,
)
```

- **Best for:** multi-layer models (≥ 2 layers) with > 4096 2D-cells per layer

### LSTMSurrogate

Recurrent model that consumes a sequence of head fields and predicts the next one.

```python
from flopy_surrogate import LSTMSurrogate

model = LSTMSurrogate(input_size=100, hidden_size=128, num_layers=2)
```

- **Best for:** long-horizon simulations where temporal memory matters
- **Note:** use `TimeSeriesSimulator` instead of `SurrogateSimulator` for LSTM workflows

## Using auto-selection

```python
from flopy_surrogate import select_surrogate

# Auto-picks MLP, CNN, or FNO based on grid size
model = select_surrogate(nrow=32, ncol=32, n_params=1)

# Constrain parameter budget (e.g. 500k)
model = select_surrogate(nrow=64, ncol=64, n_params=1, budget_params=500_000)

# Multi-layer
model = select_surrogate(nrow=32, ncol=32, n_params=1, nlayer=4)
```

The selector builds candidate architectures, trains each briefly on synthetic data, and returns the one with the lowest validation MSE.

## Custom architectures

Any `torch.nn.Module` subclass works as long as it implements `forward(x: Tensor) -> Tensor` with shape `(B, in_dim) → (B, out_dim)`.

```python
import torch.nn as nn
from flopy_surrogate.models.base import BaseSurrogateModel

class MyModel(BaseSurrogateModel):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(in_dim, out_dim)
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, out_dim))

    def forward(self, x):
        return self.net(x)
```
