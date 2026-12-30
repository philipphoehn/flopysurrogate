# Transient Models and State Injection

> **Scope note:** this page records a measured constraint on state injection and
> on any claim of *transient* surrogate behaviour. It applies to
> `MF6FileEnv` and `FloPyGroundwaterEnv` as currently built.

## The constraint

**State injection is only meaningful for a genuinely transient model — one that
writes a MODFLOW 6 `STO` package.** Without specific storage, head is
algebraically slaved to the boundary conditions, and an injected initial
condition is discarded by the solver within the first time step.

This is not a tuning issue and not a convergence issue. With <latex>S_s = 0</latex>
there is no storage term in the flow equation, so the initial condition enters
only through a term that is multiplied by zero.

## Measured evidence

Model: 1 layer, 4×5, <latex>\Delta x = \Delta y = 100</latex> m, <latex>K = 10</latex> m/d,
CHD 40.0 m (col 1) / 30.0 m (col 5), WEL −500 m³/d,
flopy 3.10.0, MODFLOW 6 6.8.2. Built entirely with flopy writers.

Injection at an interior time <latex>t^* = 0.006001</latex> d, then a <latex>10^{-9}</latex> d
probe step so a taken seed barely evolves:

| Configuration | Seed survives? | max deviation from seed (m) |
|---|---|---|
| `STO`, `iconvert=0`, <latex>S_s = 10^{-4}</latex> | **yes** | <latex>9.07\times10^{-8}</latex> |
| no `STO`, injected seed | **no** | <latex>7.81\times10^{0}</latex> |
| no `STO`, IC = 777.7777 | **no** | <latex>7.81\times10^{0}</latex> |

The last two rows differ from each other by only <latex>1.09\times10^{-7}</latex> m.
A 737-metre change to the initial condition moved the answer by
<latex>10^{-7}</latex> m: the initial condition is not merely weak, it is **ignored**.

Injection equivalence with storage present:

| Test | Result (max cell diff) |
|---|---|
| Injected tail vs reference tail, interior-time cut | <latex>3.99\times10^{-9}</latex> m |
| Injected tail vs reference tail, boundary-time cut | <latex>1.25\times10^{-9}</latex> m |
| No-injection control (same grid, IC = 40) | <latex>5.16\times10^{-1}</latex> m |
| Wrong-source control (inject <latex>S_s = 0</latex> steady field) | metres off |

The controls establish that the agreement is not coincidental.

## Injection is not a restart

MODFLOW 6 6.8.2 has **no restart mechanism**. Verified across the flopy API,
the MF6 `.dfn` definitions, the MF6 source tree, the MF6 documentation, the
`mf6` CLI, and the `libmf6.so` BMI library. `MFSimulation(continue_=...)` means
"continue even if solutions do not converge" and is unrelated to state restore.
The `FMI` package is a *particle-tracking input* package, not a flow-model state
restore.

The only externally reachable state is the **head field**.

| State | Persists through injection? |
|---|---|
| Head <latex>h(x,y,z)</latex> | Yes, via `IC6` |
| Solver iteration / residual state | No |
| Pseudo-transient continuation state | No |
| Adaptive time-step memory | No |
| Dry / wet cell flags | No |
| Concentration (if transport were coupled) | No |

Equivalence was demonstrated for a **confined, single-layer model with constant
<latex>S_s</latex>, one injection, and no state-dependent properties**. Repeated-injection
drift, unconfined behaviour with <latex>S_y</latex>, wettable layers, and multi-layer models
were **not tested**.

## Prerequisites

`MF6FileEnv` does not currently satisfy either prerequisite.

1. **The model must write an `STO` package.** `_write_gwf0_nam` emits `DIS6`,
   `NPF6`, `IC6`, optional `CHD6` / `WEL6`, and `OC6`. There is no `STO6`, and
   `_write_npf` emits only `icelltype`, `k` and `k33` — storage is not an NPF
   array in MF6. Adding storage requires a new package file, a new line in
   `gwf0.nam`, and an <latex>S_s</latex> parameter.
2. **The environment must be able to stop re-solving from period 1.** `step(n)`
   advances `_period_cursor`, rewrites `wel`, and calls `solve()`, which
   re-executes the **entire** model. There is currently no cut point to inject
   into.

The flopy writer that carries an injected field is `ModflowGwfic(strt=<array>)`,
which emits an `INTERNAL FACTOR 1.0` griddata block. `MODFLOW 6` requires a
solution package: without `ModflowIms` flopy omits the `SOLUTIONGROUP` block and
`mf6` exits with a required-block error.

```python
import numpy as np
from flopy.mf6 import (
    MFSimulation,
    ModflowGwf,
    ModflowGwfchd,
    ModflowGwfdis,
    ModflowGwfic,
    ModflowGwfnpf,
    ModflowGwfoc,
    ModflowGwfsto,
    ModflowGwfwel,
    ModflowIms,
    ModflowTdis,
)

h_star = np.load("state_at_cut.npy")        # (nlay, nrow, ncol)
tail_durations = [86400.0] * 5              # clock restarts at zero automatically

sim = MFSimulation(sim_name="tail", sim_ws="tail", version="mf6")
ModflowTdis(
    sim,
    nper=len(tail_durations),
    time_units="SECONDS",
    perioddata=[[d, 1, 1.0] for d in tail_durations],
)
gwf = ModflowGwf(sim, modelname="tail")
ModflowGwfdis(
    gwf,
    nlay=1,
    nrow=4,
    ncol=5,
    delr=100.0,
    delc=100.0,
    top=10.0,
    botm=[0.0],
    length_units="METERS",
)
ModflowGwfic(gwf, strt=h_star)
ModflowGwfnpf(gwf, icelltype=0, k=10.0, k33=1.0)
ModflowGwfsto(gwf, iconvert=0, ss=1.0e-4)
ModflowGwfchd(gwf, stress_period_data=[[(0, 0, 0), 40.0]])
ModflowGwfwel(gwf, stress_period_data=[[(0, 1, 2), -500.0]])
ModflowGwfoc(gwf, head_filerecord="tail.hds", saverecord=[("HEAD", "ALL")])
ModflowIms(sim, print_option="summary")
sim.write_simulation()
```

Because `TDIS` stores **durations**, not absolute times, a fresh simulation
always begins at <latex>t = 0</latex>. There is no clock offset to unset. The wrapper
must track the offset itself for reported times and must re-index the stress
schedule from the cut period.

## What injection buys, and what it does not

Injection **does not** let the solver skip time. MODFLOW is a time-marching
method: to obtain the physical state at <latex>t_m</latex> it must integrate every step
from the injection time up to <latex>t_m</latex>. No amount of state transfer removes that
requirement.

What injection removes is **re-solving the past**. See
[Adaptive Rebase](tutorials/adaptive_rebase.md) for how the two operations
relate: rebasing corrects the surrogate **toward truth**, whereas injection
seeds the solver **forward**. They act on different objects — a PyTorch state
tensor versus the MODFLOW initial condition — and in opposite directions.

A second, independent reason injection cannot skip physics: if the solver is
asked for the state at the injection time itself, it returns the injected
field. Physics contributes no information *at* the cut, only *after* it. A
corrected state seeded into MODFLOW is therefore *physics-consistent evolution
from a corrected point*, not a physics-derived value.

## See also

- [Adaptive Rebase](tutorials/adaptive_rebase.md) — uncertainty-triggered rebasing
- [Roadmap](roadmap.md) — R8.3 scenario-based transient simulation
