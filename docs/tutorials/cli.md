# Command Line Interface

The package installs a `flopy-surrogate` console command, also reachable as `python -m flopy_surrogate`.

```bash
flopy-surrogate --help
flopy-surrogate info
```

| Global flag | Effect |
|---|---|
| `--version` | Print the package version |
| `-v`, `--verbose` | Enable debug logging |

## Subcommands

| Subcommand | Purpose |
|---|---|
| `info` | Print version and environment details as JSON |
| `train` | Generate a dataset and train a surrogate checkpoint |
| `run` | Load a checkpoint and roll out a trajectory |
| `compare` | Report the grid and steps for a surrogate-vs-MODFLOW comparison |

## info

```bash
flopy-surrogate info
```

```json
{
  "version": "0.5.1",
  "python": "3.13.14",
  "torch": "2.15.0+cu132",
  "cuda_available": false,
  "architectures": ["MLPHeadPredictor", "ResidualMLP", "CNNHeadPredictor", "..."],
  "simulators": ["SurrogateSimulator (fixed-interval rebase)", "AdaptiveRebaseSimulator (...)"]
}
```

Versions will differ on your machine. Use this to confirm which torch build and CUDA state the CLI sees.

## train

```bash
flopy-surrogate train --grid 10x10 --arch auto --n-params 1 --n-samples 200 \n    --epochs 50 --out model.pt
```

```
Generating synthetic dataset (200 samples)...
Dataset: torch.Size([200, 100]) -> torch.Size([200, 100])
Model saved to model.pt
```

| Option | Default | Description |
|---|---|---|
| `--grid` | `10x10` | Grid size, e.g. `10x10` or `100` |
| `--arch` | *(none)* | One of `mlp`, `residual`, `cnn`, `unet`, `fno`, `auto` |
| `--n-params` | `2` | Number of input parameters |
| `--n-samples` | `100` | Training samples |
| `--epochs` | `50` | Training epochs |
| `--lr` | `1e-3` | Learning rate |
| `--batch-size` | `16` | Mini-batch size |
| `--seed` | `42` | Random seed |
| `--data` | `None` | Path to a pre-generated dataset (torch file) |
| `--out` | `model.pt` | Checkpoint path |

> **Important — synthetic data.** Without `--data`, `train` builds its dataset from random tensors (`torch.randn`) purely to exercise the pipeline. The resulting checkpoint learns nothing about groundwater physics. To train on real reference results, generate them first with `env.generate_dataset(...)` in Python, save them with `torch.save`, and pass that file via `--data`.

With `--arch auto` the selector picks an architecture from the grid size and logs the decision:

```
Selected ResidualMLP: grid 10x10 (100 cells) <= MLP threshold 400; params=200,364
```

The CLI `--arch` choices cover the 2-D architectures plus `auto`; build `FNO3D` and `LSTM` models from Python.

## run

```bash
flopy-surrogate run --model model.pt --steps 20 --rebase fixed --rebase-every 10 \n    --out traj.json
```

```
Loaded ResidualMLP (10x10) from model.pt
Running 20 steps (rebase=fixed)...
Trajectory saved to traj.json
```

| Option | Default | Description |
|---|---|---|
| `--model` | – | **Required.** Checkpoint file |
| `--steps` | `100` | Number of time steps |
| `--rebase` | *(none)* | `adaptive` or `fixed` |
| `--threshold` | `0.5` | Adaptive uncertainty threshold |
| `--max-interval` | `50` | Maximum steps between rebases |
| `--rebase-every` | `10` | Fixed rebase interval |
| `--out` | `None` | Write the trajectory to a JSON file |

## compare

```bash
flopy-surrogate compare --model model.pt --steps 5
```

```
Comparison grid: 10x10 (100 cells)
Steps: 5
(For a real comparison, integrate with your MODFLOW environment.)
See examples/example_phase6_adaptive.py for the full workflow.
```

`compare` reports the resolved grid and step count and points to the worked examples; it does **not** execute a MODFLOW solve or compute error metrics. Run real comparisons from Python with `env.solve()` and `env.get_state()` — see [Quickstart](quickstart.md) and [Adaptive Rebase](adaptive_rebase.md).

## Scripting the CLI

`main(argv)` is importable, so the entry point can be driven from a test or a pipeline:

```python
from flopy_surrogate.cli import main

raise SystemExit(main(["info"]))
```

The end-to-end CLI behaviour — entry point, subcommand help, and checkpoint round-trip — is covered by `tests/test_cli_e2e.py`.

## Next steps

- Train against real physics in Python → [Quickstart](quickstart.md)
- Rebase strategies → [Adaptive Rebase](adaptive_rebase.md)
- Full API → [API Reference](../api.md)