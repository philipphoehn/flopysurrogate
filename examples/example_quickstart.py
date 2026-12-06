#!/usr/bin/env python3
"""Quick-start example: train and run a surrogate on a small MODFLOW model.

The script builds a minimal confined 2-D MODFLOW-2005 model (LPF package, one
constant-head boundary, one pumping well), generates training data by sweeping
the pumping rate, trains an MLP surrogate on the parameter -> head mapping and
finally runs a multi-step simulation with periodic rebasing.

MODFLOW-2005 executable resolution
----------------------------------
``--exe-name``, the ``FLOPY_SURROGATE_MF2005`` environment variable,
``mf2005`` on ``PATH``, then a few well-known development locations.

Usage
-----
    python examples/example_quickstart.py
    python examples/example_quickstart.py --exe-name /usr/local/bin/mf2005 \
        --samples 400 --epochs 200
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import numpy as np
from flopy.modflow import (
    Modflow,
    ModflowBas,
    ModflowChd,
    ModflowDis,
    ModflowLpf,
    ModflowOc,
    ModflowPcg,
    ModflowWel,
)

from flopy_surrogate import MLPHeadPredictor, SurrogateSimulator
from flopy_surrogate.env import FloPyGroundwaterEnv
from flopy_surrogate.env.flopy_env import find_mf2005_binary
from flopy_surrogate.utils import plot_head_comparison, set_global_seed

logger = logging.getLogger("flopy_surrogate.examples.quickstart")

# 1-based grid description; well keys in this library are 1-based "row,col".
NROW, NCOL, NLAY, NPER = 10, 10, 1, 1
WELL_ROW, WELL_COL = 5, 5
WELL_KEY = f"{WELL_ROW},{WELL_COL}"


def build_model(model_ws: Path, exe_name: str) -> Modflow:
    """Create a small confined MODFLOW-2005 model with one pumping well."""
    mf = Modflow(
        modelname="quickstart",
        exe_name=exe_name,
        model_ws=str(model_ws),
    )

    ModflowDis(
        mf,
        nlay=NLAY,
        nrow=NROW,
        ncol=NCOL,
        nper=NPER,
        delr=100.0,
        delc=100.0,
        top=np.full((NLAY, NROW, NCOL), 1.0),
        botm=np.zeros((NLAY, NROW, NCOL)),
        perlen=np.full(NPER, 1.0),
        nstp=np.full(NPER, 1),
        steady=True,
    )
    # MODFLOW-2005 refuses to solve without a BAS package (initial heads and
    # cell state); omitting it leaves an empty head file and a failed run.
    ModflowBas(mf, ibound=np.ones((NLAY, NROW, NCOL)), strt=np.full((NLAY, NROW, NCOL), 1.0))
    ModflowLpf(mf, hk=1e-3, vka=1e-3, ss=1e-5)

    # one constant-head cell on the left edge gives the model a sink;
    # flopy stress-period rows are [layer, row, col, ...] with 0-based indices
    ModflowChd(mf, stress_period_data={0: [[0, 0, 0, 1.0, 1.0]]})

    # the well package is written by the environment whenever a rate is set
    ModflowWel(mf, stress_period_data={0: [[0, WELL_ROW - 1, WELL_COL - 1, -1.0]]})

    ModflowOc(mf, ihedfm=5, stress_period_data={(0, 0): ["save head"]})
    ModflowPcg(mf, mxiter=200)

    mf.write_input()
    return mf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--exe-name",
        default=None,
        help="path to the mf2005 executable (default: resolve automatically)",
    )
    parser.add_argument("--samples", type=int, default=200, help="training samples")
    parser.add_argument("--epochs", type=int, default=80, help="training epochs")
    parser.add_argument("--steps", type=int, default=50, help="simulation steps")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("example_quickstart_result.png"),
        help="path of the comparison figure",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    set_global_seed(args.seed)

    exe_name = find_mf2005_binary(args.exe_name)
    print(f"Using MODFLOW executable: {exe_name}")

    # ------------------------------------------------------------------ #
    # 1. build and solve a small MODFLOW model
    # ------------------------------------------------------------------ #
    with tempfile.TemporaryDirectory(prefix="flopy_surrogate_quickstart_") as workdir:
        mf = build_model(Path(workdir), exe_name)
        env = FloPyGroundwaterEnv(model=mf, nsteps_per_rebase=1, verify=True)
        state0 = env.reset()
        print(f"MODFLOW solved.  Heads range: {state0.min():.3f} to {state0.max():.3f}")

        # ---------------------------------------------------------------- #
        # 2. generate training data by sweeping the pumping rate
        # ---------------------------------------------------------------- #
        print(f"\nGenerating {args.samples} training samples ...")
        X, Y = env.generate_dataset(
            param_ranges={f"well_{WELL_KEY}": (-5.0, -0.5)},
            n_samples=args.samples,
            seed=args.seed,
        )
        print(f"X shape {X.shape}, Y shape {Y.shape}")

        # ---------------------------------------------------------------- #
        # 3. train the surrogate on the parameter -> head mapping
        # ---------------------------------------------------------------- #
        model = MLPHeadPredictor(
            in_dim=X.shape[1],
            out_dim=Y.shape[1],
            hidden_dims=(128, 256, 512),
        )
        sim = SurrogateSimulator(model=model, env=env, rebase_every=10)
        hist = sim.train(X, Y, epochs=args.epochs, batch_size=32, lr=1e-3, patience=10)
        print(f"Final train loss: {hist['train_loss'][-1]:.6f}")

        # ---------------------------------------------------------------- #
        # 4. run a surrogate trajectory; x_init is a *parameter* vector
        # ---------------------------------------------------------------- #
        q_target = float(np.median(X[:, 0]))
        x_init = np.full(X.shape[1], q_target, dtype=np.float32)
        trajectory = sim.run(x_init, total_steps=args.steps)
        print(f"\nTrajectory length: {len(trajectory)} ({args.steps} steps + initial)")

        # ---------------------------------------------------------------- #
        # 5. compare the surrogate against one real MODFLOW solve
        # ---------------------------------------------------------------- #
        env.set_wells({WELL_KEY: q_target})
        truth = env.get_state()
        print(f"Pumping rate used for the comparison: {q_target:.3f}")
        print(
            f"Max abs error surrogate vs MODFLOW: "
            f"{np.abs(trajectory[-1] - truth).max():.4f}"
        )
        plot_head_comparison(
            heads_surrogate=trajectory[-1],
            heads_truth=truth,
            nrow=NROW,
            ncol=NCOL,
            title="Step {}: surrogate vs MODFLOW".format(args.steps),
            save_path=str(args.output),
        )
        print(f"\nFigure written to {args.output}")

    print("\nQuick-start example complete.")


if __name__ == "__main__":
    main()
