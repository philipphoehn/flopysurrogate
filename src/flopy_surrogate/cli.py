"""Command-line interface for flopy-surrogate.

Usage::

    flopy-surrogate info
    flopy-surrogate train --grid 10x10 --arch fno --epochs 100 --out model.pt
    flopy-surrogate run --model model.pt --steps 200 --rebase adaptive
    flopy-surrogate compare --model model.pt --steps 50
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch

from flopy_surrogate import __version__

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# subcommand handlers
# ------------------------------------------------------------------ #


def _cmd_info(args: argparse.Namespace) -> int:
    """Print version, available architectures, and system info."""
    info = {
        "version": __version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "architectures": [
            "MLPHeadPredictor",
            "ResidualMLP",
            "CNNHeadPredictor",
            "UNetHeadPredictor",
            "FNOHeadPredictor",
            "EnsembleSurrogate",
        ],
        "simulators": [
            "SurrogateSimulator (fixed-interval rebase)",
            "AdaptiveRebaseSimulator (uncertainty-triggered rebase)",
        ],
    }
    print(json.dumps(info, indent=2))
    return 0


def _parse_grid(s: str) -> tuple[int, int]:
    """Parse 'NxM' or 'N' (square) grid spec."""
    parts = s.lower().split("x")
    if len(parts) == 1:
        n = int(parts[0])
        return n, n
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    raise ValueError(f"Invalid grid spec: {s!r} (expected 'N' or 'NxM')")


def _cmd_train(args: argparse.Namespace) -> int:
    """Generate dataset and train a surrogate model."""
    nrow, ncol = _parse_grid(args.grid)
    out_dim = nrow * ncol
    # For rebase-based simulation, in_dim must equal out_dim (output feeds back as input)
    in_dim = out_dim

    # Select architecture
    arch = args.arch.lower()
    model_kwargs: dict = {"nrow": nrow, "ncol": ncol}

    model: Any
    if arch == "mlp":
        from flopy_surrogate import MLPHeadPredictor
        model = MLPHeadPredictor(in_dim=in_dim, out_dim=out_dim, hidden_dims=(256, 512))
    elif arch == "residual":
        from flopy_surrogate import ResidualMLP
        model = ResidualMLP(in_dim=in_dim, out_dim=out_dim, hidden_dims=(256, 256, 256))
    elif arch == "cnn":
        from flopy_surrogate import CNNHeadPredictor
        model = CNNHeadPredictor(in_dim=in_dim, out_dim=out_dim, **model_kwargs)
    elif arch == "unet":
        from flopy_surrogate import UNetHeadPredictor
        model = UNetHeadPredictor(in_dim=in_dim, out_dim=out_dim, **model_kwargs)
    elif arch == "fno":
        from flopy_surrogate import FNOHeadPredictor
        model = FNOHeadPredictor(in_dim=in_dim, out_dim=out_dim, **model_kwargs)
    elif arch == "auto":
        from flopy_surrogate import select_surrogate
        model = select_surrogate(nrow=nrow, ncol=ncol, n_params=args.n_params or 2)
    else:
        print(f"Unknown architecture: {arch}", file=sys.stderr)
        return 1

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Architecture: {type(model).__name__} ({n_params:,} params)")
    print(f"Grid: {nrow}x{ncol}, in_dim={in_dim}, out_dim={out_dim}")

    # Generate synthetic dataset (or load from file)
    if args.data:
        print(f"Loading data from {args.data}")
        data = torch.load(args.data, map_location="cpu")
        X, Y = data["params"], data["heads"]
    else:
        print(f"Generating synthetic dataset ({args.n_samples} samples)...")
        torch.manual_seed(args.seed)
        X = torch.randn(args.n_samples, in_dim)
        Y = torch.randn(args.n_samples, out_dim) * 0.5
        print(f"Dataset: {X.shape} -> {Y.shape}")

    # Train
    from flopy_surrogate.train.trainer import Trainer

    class _TensorDataset(torch.utils.data.Dataset):
        def __init__(self, x, y):
            self.x = x
            self.y = y
        def __len__(self):
            return len(self.x)
        def __getitem__(self, idx):
            return self.x[idx], self.y[idx]

    train_ds = _TensorDataset(X, Y)
    trainer = Trainer(model, train_ds, lr=args.lr, seed=args.seed)
    trainer.fit(epochs=args.epochs, batch_size=args.batch_size)

    # Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Determine hidden_dims for checkpoint (must match what was used to build)
    hd_save = None
    if hasattr(model, "net"):
        # MLP/ResidualMLP: extract from the Sequential layers
        layers = list(model.net.children())
        linear_dims = [layer.in_features for layer in layers if isinstance(layer, torch.nn.Linear)]
        if len(linear_dims) > 2:
            hd_save = tuple(linear_dims[1:])
    torch.save({
        "model_state": model.state_dict(),
        "arch": type(model).__name__,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "nrow": nrow,
        "ncol": ncol,
        "hidden_dims": hd_save,
        "version": __version__,
    }, out_path)
    print(f"Model saved to {out_path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Load a trained model and run a simulation."""
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    arch_name = ckpt.get("arch", "MLPHeadPredictor")
    in_dim = ckpt["in_dim"]
    out_dim = ckpt["out_dim"]
    nrow = ckpt["nrow"]
    ncol = ckpt["ncol"]

    # Rebuild model
    model_kwargs = {"nrow": nrow, "ncol": ncol}
    arch_map = {
        "MLPHeadPredictor": "mlp",
        "ResidualMLP": "residual",
        "CNNHeadPredictor": "cnn",
        "UNetHeadPredictor": "unet",
        "FNOHeadPredictor": "fno",
    }
    arch_key = arch_map.get(arch_name, "mlp")

    saved_hd = ckpt.get("hidden_dims")
    hd = tuple(saved_hd) if saved_hd else None

    model: Any
    if arch_key == "mlp":
        from flopy_surrogate import MLPHeadPredictor
        if hd:
            model = MLPHeadPredictor(in_dim=in_dim, out_dim=out_dim, hidden_dims=hd)
        else:
            model = MLPHeadPredictor(in_dim=in_dim, out_dim=out_dim)
    elif arch_key == "residual":
        from flopy_surrogate import ResidualMLP
        if hd:
            model = ResidualMLP(in_dim=in_dim, out_dim=out_dim, hidden_dims=hd)
        else:
            model = ResidualMLP(in_dim=in_dim, out_dim=out_dim, hidden_dims=(256, 256, 256))
    elif arch_key == "cnn":
        from flopy_surrogate import CNNHeadPredictor
        model = CNNHeadPredictor(in_dim=in_dim, out_dim=out_dim, **model_kwargs)
    elif arch_key == "unet":
        from flopy_surrogate import UNetHeadPredictor
        model = UNetHeadPredictor(in_dim=in_dim, out_dim=out_dim, **model_kwargs)
    else:
        from flopy_surrogate import FNOHeadPredictor
        model = FNOHeadPredictor(in_dim=in_dim, out_dim=out_dim, **model_kwargs)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded {arch_name} ({nrow}x{ncol}) from {args.model}")

    # Mock env for CLI demo (real usage would pass a MODFLOW env path)
    class _DemoEnv:
        def __init__(self, dim: int):
            self._dim = dim
            self._t = 0

        def step(self, *a, **kw):
            self._t += 1
            return torch.randn(self._dim) * 0.1

    env = _DemoEnv(out_dim)

    sim: Any
    if args.rebase == "adaptive":
        from flopy_surrogate import AdaptiveRebaseSimulator
        sim = AdaptiveRebaseSimulator(
            model=model, env=env,
            threshold=args.threshold,
            max_rebase_interval=args.max_interval,
        )
    else:
        from flopy_surrogate import SurrogateSimulator
        sim = SurrogateSimulator(
            model=model, env=env, rebase_every=args.rebase_every,
        )

    print(f"Running {args.steps} steps (rebase={args.rebase})...")
    x_init = torch.randn(in_dim)
    trajectory = sim.run(x_init, total_steps=args.steps)

    if hasattr(sim, "total_rebases"):
        print(f"Rebases: {sim.total_rebases}/{args.steps}")

    # Save trajectory
    if args.out:
        torch.save(trajectory, args.out)
        print(f"Trajectory saved to {args.out}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Compare surrogate trajectory vs MODFLOW (or demo)."""
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    nrow = ckpt["nrow"]
    ncol = ckpt["ncol"]
    out_dim = ckpt["out_dim"]

    print(f"Comparison grid: {nrow}x{ncol} ({out_dim} cells)")
    print(f"Steps: {args.steps}")
    print("(For a real comparison, integrate with your MODFLOW environment.)")
    print("See examples/example_phase6_adaptive.py for the full workflow.")
    return 0


# ------------------------------------------------------------------ #
# argument parser
# ------------------------------------------------------------------ #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flopy-surrogate",
        description="Surrogate simulators for MODFLOW-based groundwater models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    # info
    sub.add_parser("info", help="Show version, architectures, and system info")

    # train
    p_train = sub.add_parser("train", help="Generate dataset and train a surrogate model")
    p_train.add_argument("--grid", default="10x10", help="Grid size (e.g. 10x10 or 100)")
    p_train.add_argument("--arch", default="auto",
                         choices=["mlp", "residual", "cnn", "unet", "fno", "auto"],
                         help="Surrogate architecture")
    p_train.add_argument("--n-params", type=int, default=2, help="Number of input parameters")
    p_train.add_argument("--n-samples", type=int, default=100, help="Training samples")
    p_train.add_argument("--epochs", type=int, default=50, help="Training epochs")
    p_train.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    p_train.add_argument("--batch-size", type=int, default=16, help="Batch size")
    p_train.add_argument("--seed", type=int, default=42, help="Random seed")
    p_train.add_argument("--data", default=None, help="Path to pre-generated dataset (torch file)")
    p_train.add_argument("--out", default="model.pt", help="Output checkpoint path")

    # run
    p_run = sub.add_parser("run", help="Load model and run simulation")
    p_run.add_argument("--model", required=True, help="Checkpoint file")
    p_run.add_argument("--steps", type=int, default=100, help="Number of time steps")
    p_run.add_argument("--rebase", default="adaptive",
                       choices=["adaptive", "fixed"],
                       help="Rebase strategy")
    p_run.add_argument("--threshold", type=float, default=0.5, help="Adaptive rebase threshold")
    p_run.add_argument("--max-interval", type=int, default=50, help="Max rebase interval")
    p_run.add_argument("--rebase-every", type=int, default=10, help="Fixed rebase interval")
    p_run.add_argument("--out", default=None, help="Save trajectory to file")

    # compare
    p_cmp = sub.add_parser("compare", help="Compare surrogate vs MODFLOW")
    p_cmp.add_argument("--model", required=True, help="Checkpoint file")
    p_cmp.add_argument("--steps", type=int, default=50, help="Number of time steps")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    handlers = {
        "info": _cmd_info,
        "train": _cmd_train,
        "run": _cmd_run,
        "compare": _cmd_compare,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
