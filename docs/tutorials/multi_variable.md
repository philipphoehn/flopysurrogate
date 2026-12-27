# Multi-variable states (roadmap R8.1)

The pipeline up to v0.5 is head-shaped: every environment returns one flat `float32` vector taken from `*.hds`, every model is built from a scalar `in_dim`/`out_dim` pair, and nothing records *which* physical quantity a vector element stands for.

Roadmap item **R8.1** asks for a generalised multi-variable representation. This page documents the near-term stage that now exists: describe several state variables, carry them in one validated container, train one sub-network per variable, and measure accuracy **per variable** instead of as a single blended number.

---

## Declare the state space

`StateSpace` holds one `VariableSpec` per variable, in a fixed layout order. Names and units are supplied by you — the library deliberately hard-codes no MODFLOW 6 package names, because which variables exist depends on the active models, packages and output configuration of a simulation.

```python
from flopy_surrogate import StateSpace, VariableSpec

space = StateSpace(
    [
        VariableSpec("head", 12, shape=(1, 3, 4), units="m", model="gwf0"),
        VariableSpec("concentration", 12, shape=(1, 3, 4), units="mg/l", model="gwt0"),
    ],
    name="gwf0+gwt0",
)

space.names        # ('head', 'concentration')
space.total_size   # 24
space.slice_of("concentration")   # slice(12, 24, None)
```

`domain="state"` marks a predicted physical quantity; `domain="parameter"` marks an input such as a pumping rate. `state_specs` and `state_size` give the predicted subset.

---

## Carry a validated snapshot

`MultiVariableState` validates every array against the declared size and stores a defensive copy, so mutating one state cannot corrupt another.

```python
import numpy as np
from flopy_surrogate import MultiVariableState

state = MultiVariableState(
    space,
    {
        "head": np.arange(12, dtype="float32"),
        "concentration": np.zeros(12, dtype="float32"),
    },
)

state.vector.shape        # (24,)  -- packed, same contract as a head vector
state.field("head").shape  # (1, 3, 4) -- back in the declared shape
```

`pack()` and `unpack()` are exact inverses, so a packed vector can be handed to any existing head-only component through a one-variable space.

---

## Train one sub-network per variable

`MultiVariablePredictor` is an ordinary `BaseSurrogateModel`: `in_dim` and `out_dim` both equal `total_size`, so it drops into `Trainer`, `SurrogateSimulator`, the checkpoint format and the CLI unchanged. Each variable gets its own head over the shared input, held in a `ModuleDict`, so checkpoint keys carry the variable name and cannot silently swap meaning.

```python
from flopy_surrogate import MultiVariablePredictor

model = MultiVariablePredictor(
    space,
    arch="mlp",
    per_variable={
        "head": {"arch": "mlp", "hidden_dims": (32,)},
        "concentration": {"arch": "cnn", "nrow": 3, "ncol": 4},
    },
)

model.in_dim, model.out_dim   # (24, 24)
model.vars                    # ModuleDict: head, concentration
```

> **Architecture overrides are registered names, never class objects.** They are stored in `architecture_config()`, which must stay JSON-serialisable so a checkpoint can be rebuilt. Passing a class raises `TypeError`.
>
> **`arch_kwargs` apply to every variable.** Because they are merged into each override, they must be valid for all architectures in use — `hidden_dims` is not a `cnn` argument. A mismatch raises `TypeError` naming the variable, the architecture, the offending keys and the real signature. Put architecture-specific arguments in the per-variable override instead.
>
> `lstm` is rejected explicitly: it is a sequence model and does not implement the `(in_dim, out_dim)` state-vector contract.

### Predicting per variable

```python
x = np.random.RandomState(0).rand(4, 24).astype("float32")
pred = model.predict(x)

sorted(pred)          # ['concentration', 'head']
pred["head"].shape    # (4, 12)
```

`predict_state()` returns the same result as a validated `MultiVariableState` instead of a plain mapping. `architecture_config()` / `from_config()` round-trip the whole layout, including the space description.

> A spatial architecture such as `cnn` expects `nrow * ncol` features. When the packed width differs it inserts a linear input projection onto its grid, so a `cnn` sub-network over a 24-wide packed vector with `nrow=3, ncol=4` sees the full packed state, projected.

---

## Measure accuracy per variable

A single RMSE over the packed vector is dominated by whichever variable has the largest magnitude, so it cannot answer *how good is the head prediction*. `per_variable_metrics` reports MAE, RMSE, maximum absolute error and Nash–Sutcliffe efficiency separately — measured, never an invented threshold.

```python
from flopy_surrogate import per_variable_metrics

metrics = per_variable_metrics(pred, pred)

sorted(metrics["head"])   # ['mae', 'max_abs', 'nse', 'rmse']
metrics["head"]["nse"]    # 1.0 for an exact match
```

`nse` is `nan` when the target has near-zero variance, because the efficiency score is undefined there. Flat packed vectors are accepted when `space` is given; they are unpacked first.

---

## The head-only special case

`head_state_space()` builds the single-variable space, which is the bridge to the environments that exist today: both `FloPyGroundwaterEnv.get_state()` and `MF6FileEnv.get_state()` return one flat head vector, and `space.pack({"head": vector})` reproduces it exactly.

```python
from flopy_surrogate import head_state_space

space = head_state_space(1, 3, 4)
space.names, space.total_size   # (('head',), 12)
```

A one-variable space therefore reproduces exactly the head-only behaviour that already works, which is what keeps this change backward compatible.

---

## Training data

`MultiVariableDataset` validates its arrays against the declared space and can build consecutive `(state_t, state_t+1)` pairs from a trajectory with `from_states()`.

```python
from flopy_surrogate import MultiVariableDataset

X = np.random.RandomState(2).rand(6, 24).astype("float32")
Y = np.random.RandomState(3).rand(6, 24).astype("float32")
ds = MultiVariableDataset(X, Y, space=space)

len(ds)            # 6
len(ds[0][0])      # 24
```

---

## Scope

This is the **near-term** stage of R8.1: a generalised multi-variable data and metadata representation, per-variable modelling and per-variable accuracy reporting.

Still open in R8.1 and tracked in [ROADMAP.md](https://github.com/philipphoehn/FloPySurrogate/blob/main/ROADMAP.md):

- coupled multi-physics prediction and multiple chemical species (medium-term),
- package-aware configuration support — deriving available variables from the active MODFLOW 6 models and packages,
- flux and budget prediction with conservation diagnostics (R8.5).

No variable inventory is hard-coded, so nothing here claims a variable exists in a simulation where it was not configured.
