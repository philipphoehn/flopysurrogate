# Uncertainty Quantification with Ensembles

A single surrogate returns one head field per query. An **ensemble** trains several members on the same data and reports how much they disagree — turning member disagreement into a usable uncertainty signal.

FloPySurrogate ships two ensemble containers:

| Class | Members come from | Train with | Uncertainty API |
|---|---|---|---|
| `EnsembleSurrogate` | One `BaseSurrogateModel` subclass | `train_ensemble(...)` | `predict_with_uncertainty(x)` → `(mean, std)` |
| `DeepEnsemble` | A callable factory (any `torch.nn.Module`) | `train_deep(...)` | `predict_uncertainty(x)` → `mean`, `std`, `members`, `p10`, `p90` |

Both are plain `torch.nn.Module` subclasses, so they work with any `torch.optim.Adam`-style workflow you already use.

## EnsembleSurrogate

`model_cls` is instantiated once per member, and every remaining keyword argument is forwarded to that constructor. Each member gets its own seed (`base_seed + i`) so the members diverge.

```python
import torch

from flopy_surrogate import EnsembleSurrogate, MLPHeadPredictor

ensemble = EnsembleSurrogate(
    model_cls=MLPHeadPredictor,
    in_dim=100,
    out_dim=100,
    n_models=5,
    hidden_dims=(128, 128),  # forwarded to every member
)

print(ensemble.per_model_params)  # parameters of a single member
print(ensemble.total_params)      # parameters across all members

X = torch.randn(64, 100)
Y = torch.randn(64, 100)

member_losses = ensemble.train_ensemble(X, Y, epochs=20, batch_size=8)
print(len(member_losses))  # one final loss per member
```

`train_ensemble` trains the members sequentially, each with its own optimizer, and returns one final full-batch loss per member — spread across those values is itself a cheap diversity check.

### Reading the prediction spread

```python
x = torch.randn(8, 100)
mean, std = ensemble.predict_with_uncertainty(x)

print(mean.shape, std.shape)  # both (8, 100)
```

| Value | Meaning |
|---|---|
| `mean` | Average over ensemble members |
| `std` | Standard deviation across members (`unbiased=False`), per output cell |

Calling the ensemble directly (`ensemble(x)`) returns the member mean only — the same tensor as `mean` — without the spread.

> **Interpretation:** `std` measures *epistemic* disagreement between members, not measurement or parameter error. Small `std` with a wrong answer is still possible if all members were trained on the same narrow data distribution.

## DeepEnsemble

`DeepEnsemble` takes a factory instead of a class, so any module can be a member. The factory is required:

```python
import torch

from flopy_surrogate import MLPHeadPredictor
from flopy_surrogate.core.ensemble import DeepEnsemble


def factory():
    return MLPHeadPredictor(in_dim=100, out_dim=100, hidden_dims=(128, 128))


deep = DeepEnsemble(n_members=5, model_factory=factory)
deep.train_deep(X, Y, epochs=20, batch_size=8)

x = torch.randn(8, 100)
result = deep.predict_uncertainty(x)
print(sorted(result))  # ['mean', 'members', 'p10', 'p90', 'std']

print(result["mean"].shape, result["p10"].shape, result["p90"].shape)
```

| Key | Content |
|---|---|
| `mean` | Member average, shape `(B, out_dim)` |
| `std` | Member standard deviation |
| `members` | Stacked per-member predictions |
| `p10` / `p90` | Empirical 10th / 90th percentile bounds across members |

`deep.predict(x)` returns just `(mean, std)` when percentiles are not needed.

## Choosing an uncertainty source

| Situation | Use |
|---|---|
| Model derives from `BaseSurrogateModel` and you want a drop-in spread | `EnsembleSurrogate` |
| Members are heterogeneous or built by custom code | `DeepEnsemble` |
| You only need a cheap per-step signal during a rollout | `AdaptiveRebaseSimulator` with an ensemble model |
| You need percentiles or per-member predictions for plotting | `DeepEnsemble.predict_uncertainty` |

## Feeding uncertainty into adaptive rebase

`AdaptiveRebaseSimulator` checks whether its model exposes `predict_with_uncertainty`. When it does, the ensemble variance is used directly and **no extra forward passes** are spent estimating uncertainty. Otherwise the simulator falls back to perturbed-input sampling with `n_samples_for_uncertainty` extra passes per step.

```python
from flopy_surrogate import AdaptiveRebaseSimulator, EnsembleSurrogate, MLPHeadPredictor

ensemble = EnsembleSurrogate(
    model_cls=MLPHeadPredictor,
    in_dim=100,
    out_dim=100,
    n_models=5,
    hidden_dims=(128, 128),
)

sim = AdaptiveRebaseSimulator(
    model=ensemble,
    env=env,  # your MODFLOW environment
    threshold=0.3,
    max_rebase_interval=20,
)
```

See [Adaptive Rebase](adaptive_rebase.md) for the full rebase workflow and threshold tuning.

## Cost

| Aspect | Effect |
|---|---|
| Training | One optimizer per member, run sequentially — roughly `n_models` × single-model cost |
| Prediction | `n_models` forward passes per query |
| Memory | `n_models` × member size |

Start with `n_models=5`; beyond that the standard deviation estimate rarely improves enough to justify the cost.

## Next steps

- Rebase on uncertainty → [Adaptive Rebase](adaptive_rebase.md)
- Pick a member architecture → [Architectures](architectures.md)
- Full signatures → [API Reference](../api.md)
