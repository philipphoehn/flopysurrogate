"""Performance profiling script for surrogate architectures.

Profiles model construction, forward-pass latency, throughput, and a single
training step.  Intended as a developer tool - not a test.

Usage:
    python scripts/profile_surrogate.py [--grid 50] [--arch fno] [--samples 100]
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from flopy_surrogate.models.fno import FNOHeadPredictor
from flopy_surrogate.models.mlp import MLPHeadPredictor
from flopy_surrogate.models.spatial import CNNHeadPredictor, ResidualMLP, UNetHeadPredictor

ARCH_MAP: dict[str, type] = {
    "mlp": MLPHeadPredictor,
    "residual": ResidualMLP,
    "cnn": CNNHeadPredictor,
    "unet": UNetHeadPredictor,
    "fno": FNOHeadPredictor,
}


def build_model(arch: str, in_dim: int, out_dim: int, nrow: int, ncol: int) -> Any:
    """Instantiate a model by architecture key."""
    cls = ARCH_MAP[arch]
    spatial: dict[str, Any] = {"nrow": nrow, "ncol": ncol}

    if cls in (MLPHeadPredictor, ResidualMLP):
        return cls(in_dim=in_dim, out_dim=out_dim, hidden_dims=(128, 256))
    if cls is CNNHeadPredictor:
        return cls(in_dim=in_dim, out_dim=out_dim, base_channels=16, depth=3, **spatial)
    if cls is UNetHeadPredictor:
        return cls(in_dim=in_dim, out_dim=out_dim, base_channels=16, depth=2, **spatial)
    if cls is FNOHeadPredictor:
        return cls(in_dim=in_dim, out_dim=out_dim, modes=2, layers=2, width=16, **spatial)
    raise ValueError(f"Unsupported arch: {arch}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile surrogate model performance")
    parser.add_argument("--grid", type=int, default=50, help="Square grid size (default 50)")
    parser.add_argument("--arch", default="fno", choices=list(ARCH_MAP), help="Architecture")
    parser.add_argument("--samples", type=int, default=100, help="Number of synthetic samples")
    args = parser.parse_args()

    nrow = ncol = args.grid
    in_dim = out_dim = nrow * ncol
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'=' * 60}")
    print("  Surrogate Performance Profile")
    print(f"{'=' * 60}")
    print(f"  Architecture : {args.arch}")
    print(f"  Grid         : {nrow}x{ncol} ({in_dim} cells)")
    print(f"  Samples      : {args.samples}")
    print(f"  Device       : {device}")
    print(f"{'=' * 60}\n")

    # --- Model construction ---
    torch.manual_seed(42)
    t0 = time.perf_counter()
    model = build_model(args.arch, in_dim, out_dim, nrow, ncol).to(device)
    t_construct = time.perf_counter() - t0

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters       : {n_params:>12,}")
    print(f"  Construction     : {t_construct * 1000:>10.2f} ms")

    # --- Synthetic data ---
    X = torch.randn(args.samples, in_dim, device=device)
    Y = torch.randn(args.samples, out_dim, device=device) * 0.5

    # --- Single forward pass ---
    model.eval()
    with torch.no_grad():
        _ = model(X[:1])
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(X[:1])
        if device == "cuda":
            torch.cuda.synchronize()
        t_single = time.perf_counter() - t0

    print(f"  Forward (1 batch): {t_single * 1000:>10.2f} ms")

    # --- 100 forward passes (throughput) ---
    n_fw = min(100, args.samples)
    with torch.no_grad():
        t0 = time.perf_counter()
        for i in range(n_fw):
            _ = model(X[i : i + 1])
        if device == "cuda":
            torch.cuda.synchronize()
        t_total = time.perf_counter() - t0

    throughput = n_fw / t_total
    print(f"  Forward (100x)   : {t_total * 1000:>10.2f} ms total")
    print(f"  Throughput       : {throughput:>10.1f} samples/s")

    # --- Single training step ---
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    ds = TensorDataset(X, Y)
    dl = DataLoader(ds, batch_size=16, shuffle=True)
    xb, yb = next(iter(dl))

    t0 = time.perf_counter()
    opt.zero_grad()
    crit(model(xb), yb).backward()
    opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    t_step = time.perf_counter() - t0

    print(f"  Train step (1)   : {t_step * 1000:>10.2f} ms")

    # --- Memory ---
    if device == "cuda":
        mem_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        mem_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"  GPU memory       : {mem_mb:>10.1f} MB (peak {mem_peak_mb:.1f} MB)")

    # --- Ops estimate ---
    est_flops = n_params * 2
    ops_per_sec = est_flops / t_single if t_single > 0 else 0
    print(f"  Est. ops/sec     : {ops_per_sec:>12,.0f}")

    print(f"\n{'=' * 60}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
