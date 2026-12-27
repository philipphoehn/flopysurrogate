# Time-Series Surrogates with LSTM

The MLP, CNN and FNO architectures map one input state to one output state. **`LSTMSurrogate`** instead consumes a window of past head fields and predicts several future steps at once, which suits long rollouts where temporal memory matters.

Use it together with **`TimeSeriesSimulator`**, not `SurrogateSimulator`.

## LSTMSurrogate

```python
from flopy_surrogate import LSTMSurrogate

model = LSTMSurrogate(
    input_size=100,     # flattened head field per timestep
    hidden_size=128,
    num_layers=2,
    horizon=10,         # steps predicted per call
    dropout=0.1,
)

print(model.horizon)  # 10
```

| Parameter | Default | Description |
|---|---|---|
| `input_size` | – | Flattened state size per timestep (e.g. 100 for a 10×10 grid) |
| `hidden_size` | `128` | LSTM hidden width |
| `num_layers` | `2` | Stacked LSTM layers |
| `horizon` | `10` | Number of future steps predicted per call |
| `dropout` | `0.1` | Dropout between stacked layers |

**Shapes:** input `(B, seq_len, input_size)` → output `(B, horizon, input_size)`.

The network is called once to encode the context window, then the hidden state is carried through an autoregressive decode loop where each predicted step is fed back as the next input.

## TimeSeriesSimulator

The simulator owns the rollout loop and optionally rebases against the environment.

```python
from flopy_surrogate import LSTMSurrogate, TimeSeriesSimulator

model = LSTMSurrogate(input_size=100, hidden_size=128, num_layers=2, horizon=10)
sim = TimeSeriesSimulator(model=model, seq_len=10)
```

| Parameter | Default | Description |
|---|---|---|
| `model` | – | A `LSTMSurrogate` instance |
| `env` | `None` | Optional environment used for rebasing during `run` |
| `seq_len` | `10` | Length of the context window fed to the model |
| `device` | `None` | Defaults to CUDA when available, otherwise CPU |

`sim.horizon` is taken from `model.horizon`.

## Training on trajectories

Training data is a list of arrays, each shaped `(T, state_dim)`.

```python
import numpy as np

trajectories = [np.random.randn(60, 100).astype(np.float32) for _ in range(8)]

history = sim.train(
    trajectories,
    epochs=100,
    batch_size=8,
    lr=1e-3,
    patience=10,
    save_path="lstm_best.pt",  # optional: keep best weights
)
print(history["train_loss"][-1])
```

Internally `TimeSeriesDataset` slices each trajectory into `(seq_len → horizon)` pairs.

> **Note:** `train()` returns a dictionary containing the **`train_loss`** list only. Early stopping (`patience`) is driven by that same training loss, so there is no held-out validation curve — reserve some trajectories and evaluate them separately with `run()`.

## Running a rollout

```python
initial_window = trajectories[0][:10]        # shape (seq_len, state_dim)
trajectory = sim.run(initial_window, total_steps=50)

print(len(trajectory))   # 10 initial states + 50 predicted steps
print(trajectory[-1].shape)  # (100,)
```

The returned list contains the initial states followed by every predicted step. Each model call contributes `horizon` steps, so the rollout advances in blocks.

### Rebasing during a rollout

If `env` was supplied, the last step of each block is replaced by the environment's ground-truth state and the substitution is recorded:

```python
sim.run(initial_window, total_steps=50)

print(sim.total_rebases)     # number of environment corrections
print(sim.rebase_log[:3])    # [{"step": ..., "rebased": True}, ...]
```

Unlike `AdaptiveRebaseSimulator`, `TimeSeriesSimulator` has no uncertainty threshold: it rebases on **every** block. Use a larger `horizon` to trade rebase frequency against drift.

## When to use which simulator

| Need | Use |
|---|---|
| Single-step state→state mapping | `SurrogateSimulator` |
| Uncertainty-triggered rebasing | `AdaptiveRebaseSimulator` |
| Multi-step prediction with temporal memory | `TimeSeriesSimulator` |

## Next steps

- Quantify prediction spread → [Uncertainty Quantification](uncertainty.md)
- Compare architectures → [Architectures](architectures.md)
- Full signatures → [API Reference](../api.md)