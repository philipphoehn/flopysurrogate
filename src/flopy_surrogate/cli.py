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
from flopy_surrogate.models.fno import FNOHeadPredictor
from flopy_surrogate.models.fno3d import FNO3DHeadPredictor
from flopy_surrogate.models.mlp import MLPHeadPredictor
from flopy_surrogate.models.spatial import CNNHeadPredictor, ResidualMLP, UNetHeadPredictor

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #


def _safe_torch_load(path: str | Path, **kwargs: Any) -> Any:
    """Load a torch file with safe defaults.

    Prefers ``weights_only=True`` (PyTorch >= 2.6) to prevent arbitrary code
    execution from untrusted checkpoints.

    The unsafe fallback is reached **only** when the installed PyTorch does not
    understand the ``weights_only`` keyword: PyTorch < 2.6 raises ``TypeError``,
    a stripped build raises ``AttributeError``. Every other failure propagates.
    Retrying a corrupt file, an unpickling error or an out-of-memory condition
    with ``weights_only=False`` would defeat the safety guarantee *and* mask the
    real error behind a misleading second attempt.

    Measured: this project's own checkpoints (including the legacy schema without
    ``arch_config``) load with ``weights_only=True`` on torch 2.16, so the
    fallback is not on the project's own path.

    Bandit B614 - see ``project_management/SECURITY_AUDIT.md`` section 3.1.
    """
    path = str(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=True, **kwargs)
    except (TypeError, AttributeError) as exc:
        # Only "this PyTorch has no weights_only support" reaches here.
        logger.warning(
            "Installed PyTorch does not support weights_only=True "
            "(%s: %s); falling back to unsafe mode. Only load files you trust.",
            type(exc).__name__,
            exc,
        )
        # Unreachable on torch>=2.6; the narrow handler above is the only way in.
        return torch.load(path, map_location="cpu", weights_only=False, **kwargs)  # nosec B614


_ARCH_REGISTRY: dict[str, str] = {
    "mlp": "MLPHeadPredictor",
    "residual": "ResidualMLP",
    "cnn": "CNNHeadPredictor",
    "unet": "UNetHeadPredictor",
    "fno": "FNOHeadPredictor",
}

# Reverse map for checkpoint loading
_CLASS_TO_KEY: dict[str, str] = {v: k for k, v in _ARCH_REGISTRY.items()}


def _build_model(
    arch_key: str,
    in_dim: int,
    out_dim: int,
    nrow: int,
    ncol: int,
    hidden_dims: tuple[int, ...] | None = None,
    n_params: int = 2,
) -> Any:
    """Instantiate a surrogate model by architecture key.

    Single source of truth for model construction – used by both
    ``train`` and ``run`` subcommands to avoid duplicated dispatch logic.
    """
    spatial_kwargs: dict[str, Any] = {"nrow": nrow, "ncol": ncol}

    if arch_key == "mlp":
        from flopy_surrogate import MLPHeadPredictor

        return MLPHeadPredictor(
            in_dim=in_dim,
            out_dim=out_dim,
            hidden_dims=hidden_dims or (256, 512),
        )
    if arch_key == "residual":
        from flopy_surrogate import ResidualMLP

        return ResidualMLP(
            in_dim=in_dim,
            out_dim=out_dim,
            hidden_dims=hidden_dims or (256, 256, 256),
        )
    if arch_key == "cnn":
        from flopy_surrogate import CNNHeadPredictor

        return CNNHeadPredictor(in_dim=in_dim, out_dim=out_dim, **spatial_kwargs)
    if arch_key == "unet":
        from flopy_surrogate import UNetHeadPredictor

        return UNetHeadPredictor(in_dim=in_dim, out_dim=out_dim, **spatial_kwargs)
    if arch_key == "fno":
        from flopy_surrogate import FNOHeadPredictor

        return FNOHeadPredictor(in_dim=in_dim, out_dim=out_dim, **spatial_kwargs)
    if arch_key == "auto":
        from flopy_surrogate import select_surrogate

        return select_surrogate(nrow=nrow, ncol=ncol, n_params=n_params)

    raise ValueError(f"Unknown architecture key: {arch_key!r}")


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
        "architectures": list(_ARCH_REGISTRY.values()) + ["EnsembleSurrogate"],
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

    arch_key = args.arch.lower()
    model = _build_model(
        arch_key=arch_key,
        in_dim=in_dim,
        out_dim=out_dim,
        nrow=nrow,
        ncol=ncol,
        n_params=args.n_params or 2,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Architecture: {type(model).__name__} ({n_params:,} params)")
    print(f"Grid: {nrow}x{ncol}, in_dim={in_dim}, out_dim={out_dim}")

    # Generate synthetic dataset (or load from file)
    if args.data:
        print(f"Loading data from {args.data}")
        data = _safe_torch_load(args.data)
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

    arch_config = model.architecture_config()

    torch.save(
        {
            "model_state": model.state_dict(),
            "arch": type(model).__name__,
            "in_dim": in_dim,
            "out_dim": out_dim,
            "nrow": nrow,
            "ncol": ncol,
            "arch_config": arch_config,
            "version": __version__,
            "schema_version": 2,
        },
        out_path,
    )
    print(f"Model saved to {out_path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Load a trained model and run a simulation."""
    ckpt = _safe_torch_load(args.model)
    arch_name = ckpt.get("arch", "MLPHeadPredictor")
    in_dim = ckpt["in_dim"]
    out_dim = ckpt["out_dim"]
    nrow = ckpt["nrow"]
    ncol = ckpt["ncol"]

    # Prefer arch_config (schema v2) for lossless reconstruction;
    # fall back to legacy _build_model for schema v1 checkpoints.
    arch_config = ckpt.get("arch_config")
    if arch_config:
        # Map class name to class object
        _CLASS_MAP = {
            "MLPHeadPredictor": MLPHeadPredictor,
            "ResidualMLP": ResidualMLP,
            "CNNHeadPredictor": CNNHeadPredictor,
            "UNetHeadPredictor": UNetHeadPredictor,
            "FNOHeadPredictor": FNOHeadPredictor,
            "FNO3DHeadPredictor": FNO3DHeadPredictor,
        }
        cls = _CLASS_MAP.get(arch_name)
        if cls is None:
            raise ValueError(f"Unknown architecture '{arch_name}' in checkpoint")
        model = cls(**arch_config)
    else:
        arch_key = _CLASS_TO_KEY.get(arch_name, "mlp")
        saved_hd = ckpt.get("hidden_dims")
        hd = tuple(saved_hd) if saved_hd else None
        model = _build_model(
            arch_key=arch_key,
            in_dim=in_dim,
            out_dim=out_dim,
            nrow=nrow,
            ncol=ncol,
            hidden_dims=hd,
        )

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
            model=model,
            env=env,
            threshold=args.threshold,
            max_rebase_interval=args.max_interval,
        )
    else:
        from flopy_surrogate import SurrogateSimulator

        sim = SurrogateSimulator(
            model=model,
            env=env,
            rebase_every=args.rebase_every,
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
    ckpt = _safe_torch_load(args.model)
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
    p_train.add_argument(
        "--arch",
        default="auto",
        choices=["mlp", "residual", "cnn", "unet", "fno", "auto"],
        help="Surrogate architecture",
    )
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
    p_run.add_argument(
        "--rebase",
        default="adaptive",
        choices=["adaptive", "fixed"],
        help="Rebase strategy",
    )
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
