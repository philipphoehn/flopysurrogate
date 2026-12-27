"""2-Layer MODFLOW 6 Surrogate — Real-Inspired Example.

Confined aquifer (layer 0) + semi-confining unit (layer 1), 50×50 grid,
3 pumping wells on layer 0, uniform K per layer (no vertical coupling
package — inter-layer flow is governed solely by NPF vertical
conductivity K33).

Trains an MLP and a Fourier Neural Operator (FNO) surrogate to predict
steady-state head fields from well pumping rates.  Compares surrogate
predictions against MODFLOW 6 reference solutions and performs a mass-
balance check on the budget file.

Requires: mf6 binary (MF6_BIN env var, ``mf6`` on PATH, or the
hardcoded fallback).  flopy 3.10+ for output reading.

Units: metres, days.  Well rates in m³/d (negative = pumping).

Usage::

    /opt/venv/bin/python examples/example_2layer_realsite.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Project FNO import
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from flopy_surrogate.models.fno import FNOHeadPredictor  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NROW, NCOL, NLAY = 50, 50, 2
CELLS = NROW * NCOL  # 2500 per layer
TOTAL_CELLS = NLAY * CELLS  # 5000
WELLS = [(15, 20), (25, 35), (35, 45)]  # 0-based (row, col) on layer 0
DELRC = 10.0  # metres (500 m domain)

# Layer geometry
top = np.array([50.0, 30.0])
bot = np.array([30.0, 0.0])
botm = top - bot  # [20.0, 30.0]

# Hydraulic conductivity
K_L0, K33_L0 = 10.0, 5.0
K_L1, K33_L1 = 2.0, 1.0

# CHD boundary heads
CHD_L0_LEFT, CHD_L0_RIGHT = 48.0, 32.0
CHD_L1_LEFT, CHD_L1_RIGHT = 25.0, 15.0

_FALLBACK_MF6 = "/tmp/mf6_extract/mf6.8.2_linux/bin/mf6"
MF6_BIN = os.environ.get("MF6_BIN") or shutil.which("mf6") or _FALLBACK_MF6


# ---------------------------------------------------------------------------
# Model building (raw MF6 input files — format verified for MF6 6.8.2)
# ---------------------------------------------------------------------------
def write_model_files(ws: str, well_rates: list[float]) -> None:
    """Write a complete MF6 simulation into *ws* with the given well rates.

    File layout (matches project mf6_env.py convention):
      ws/
        mfsim.nam
        tdis/tdis
        ims/ims
        gwf0/gwf0.nam
        gwf0/dis
        gwf0/npf
        gwf0/ic
        gwf0/chd
        gwf0/wel
        gwf0/oc
    """
    os.makedirs(os.path.join(ws, "gwf0"), exist_ok=True)
    os.makedirs(os.path.join(ws, "tdis"), exist_ok=True)
    os.makedirs(os.path.join(ws, "ims"), exist_ok=True)

    # --- mfsim.nam ---
    with open(os.path.join(ws, "mfsim.nam"), "w") as f:
        f.write(
            "BEGIN options\nEND options\n\n"
            "BEGIN timing\n"
            "  TDIS6  tdis/tdis\n"
            "END timing\n\n"
            "BEGIN models\n"
            "  gwf6  gwf0/gwf0.nam  gwf0\n"
            "END models\n\n"
            "BEGIN exchanges\nEND exchanges\n\n"
            "BEGIN solutiongroup  1\n"
            "  ims6  ims/ims  gwf0\n"
            "END solutiongroup  1\n"
        )

    # --- tdis/tdis ---
    with open(os.path.join(ws, "tdis", "tdis"), "w") as f:
        f.write(
            "BEGIN options\n  TIME_UNITS  days\nEND options\n\n"
            "BEGIN dimensions\n  NPER  1\nEND dimensions\n\n"
            "BEGIN perioddata\n"
            "  86400.0  1  1.0\n"
            "END perioddata\n"
        )

    # --- ims/ims ---
    with open(os.path.join(ws, "ims", "ims"), "w") as f:
        f.write(
            "BEGIN options\nEND options\n\n"
            "BEGIN nonlinear\n"
            "  OUTER_DVCLOSE  1.0e-7\n"
            "  OUTER_MAXIMUM  100\n"
            "END nonlinear\n\n"
            "BEGIN linear\n"
            "  INNER_MAXIMUM  2000\n"
            "  INNER_DVCLOSE  1.0e-7\n"
            "  INNER_RCLOSE  1.0e-7\n"
            "END linear\n"
        )

    # --- gwf0/gwf0.nam ---
    with open(os.path.join(ws, "gwf0", "gwf0.nam"), "w") as f:
        f.write(
            "BEGIN options\nEND options\n\n"
            "BEGIN packages\n"
            "  DIS6  gwf0/dis\n"
            "  NPF6  gwf0/npf\n"
            "  IC6   gwf0/ic\n"
            "  CHD6  gwf0/chd\n"
            "  WEL6  gwf0/wel\n"
            "  OC6   gwf0/oc\n"
            "END packages\n"
        )

    # --- gwf0/dis ---
    with open(os.path.join(ws, "gwf0", "dis"), "w") as f:
        f.write(
            "BEGIN options\n  LENGTH_UNITS  meters\nEND options\n\n"
            "BEGIN dimensions\n"
            "  NLAY  2\n"
            "  NROW  50\n"
            "  NCOL  50\n"
            "END dimensions\n\n"
            "BEGIN griddata\n"
            "  delr\n    CONSTANT  10.0\n"
            "  delc\n    CONSTANT  10.0\n"
            "  top\n    CONSTANT  50.0\n"
            "  botm  LAYERED\n"
            "    CONSTANT  30.0\n"
            "    CONSTANT  0.0\n"
            "END griddata\n"
        )

    # --- gwf0/npf ---
    with open(os.path.join(ws, "gwf0", "npf"), "w") as f:
        f.write(
            "BEGIN options\nEND options\n\n"
            "BEGIN griddata\n"
            "  icelltype  LAYERED\n"
            "    CONSTANT  0\n"
            "    CONSTANT  0\n"
            "  k  LAYERED\n"
            "    CONSTANT  10.0\n"
            "    CONSTANT  2.0\n"
            "  k33  LAYERED\n"
            "    CONSTANT  5.0\n"
            "    CONSTANT  1.0\n"
            "END griddata\n"
        )

    # --- gwf0/ic ---
    with open(os.path.join(ws, "gwf0", "ic"), "w") as f:
        f.write(
            "BEGIN options\nEND options\n\n"
            "BEGIN griddata\n"
            "  strt\n    CONSTANT  40.0\n"
            "END griddata\n"
        )

    # --- gwf0/chd ---
    # 4 boundaries × 50 rows = 200 entries
    n_chd = 4 * NROW
    chd_lines = []
    for r in range(1, NROW + 1):
        chd_lines.append(f"  1  {r}  1  {CHD_L0_LEFT}")
        chd_lines.append(f"  1  {r}  {NCOL}  {CHD_L0_RIGHT}")
        chd_lines.append(f"  2  {r}  1  {CHD_L1_LEFT}")
        chd_lines.append(f"  2  {r}  {NCOL}  {CHD_L1_RIGHT}")
    with open(os.path.join(ws, "gwf0", "chd"), "w") as f:
        f.write(
            "BEGIN options\n  SAVE_FLOWS\nEND options\n\n"
            f"BEGIN dimensions\n  MAXBOUND  {n_chd}\nEND dimensions\n\n"
            "BEGIN period  1\n"
            + "\n".join(chd_lines) + "\n"
            "END period  1\n"
        )

    # --- gwf0/wel ---
    wel_lines = [f"  1  {r}  {c}  {q:.4f}" for (r, c), q in zip(WELLS, well_rates)]
    with open(os.path.join(ws, "gwf0", "wel"), "w") as f:
        f.write(
            "BEGIN options\n  SAVE_FLOWS\nEND options\n\n"
            f"BEGIN dimensions\n  MAXBOUND  {len(WELLS)}\nEND dimensions\n\n"
            "BEGIN period  1\n"
            + "\n".join(wel_lines) + "\n"
            "END period  1\n"
        )

    # --- gwf0/oc ---
    with open(os.path.join(ws, "gwf0", "oc"), "w") as f:
        f.write(
            "BEGIN options\n"
            "  HEAD  FILEOUT  gwf0/head.hds\n"
            "  BUDGET  FILEOUT  gwf0/budget.bud\n"
            "END options\n\n"
            "BEGIN period  1\n"
            "  SAVE  HEAD  ALL\n"
            "  SAVE  BUDGET  ALL\n"
            "END period  1\n"
        )


# ---------------------------------------------------------------------------
# Head reading (flopy.utils.HeadFile)
# ---------------------------------------------------------------------------
def read_heads(hds_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read 2-layer head file via flopy's HeadFile utility.

    Returns (head_layer0, head_layer1) as float32 arrays of shape (50, 50).
    """
    from flopy.utils import HeadFile

    hf = HeadFile(hds_path)
    data = hf.get_alldata()  # shape (nper, nlayers, nrow, ncol) = (1, 2, 50, 50)
    h0 = data[0][0].astype(np.float32)  # period 0, layer 0
    h1 = data[0][1].astype(np.float32)  # period 0, layer 1
    return h0, h1


# ---------------------------------------------------------------------------
# Budget / mass-balance reading
# ---------------------------------------------------------------------------
def check_mass_balance(bud_path: str) -> tuple[float, float, bool]:
    """Read budget.bud and verify total in ≈ total out within 5 %.

    Returns (total_in, total_out, passed).
    """
    from flopy.utils import CellBudgetFile

    bf = CellBudgetFile(bud_path)
    ksp = bf.get_kstpkper()[0]  # first (and only) period
    records = bf.get_data(kstpkper=ksp)  # list of structured arrays, one per package
    pkg_names = [n.decode().strip() for n in bf.get_unique_record_names()]

    total_in = 0.0
    total_out = 0.0
    for name, rec in zip(pkg_names, records):
        q = rec["q"]
        if "WEL" in name.upper():
            # Wells: negative q = pumping out of aquifer
            total_out += float(np.sum(np.abs(q[q < 0])))
            total_in += float(np.sum(q[q > 0]))
        elif "CHD" in name.upper():
            # CHD: positive q = inflow from boundary, negative = outflow
            total_in += float(np.sum(q[q > 0]))
            total_out += float(np.sum(np.abs(q[q < 0])))
        else:
            # Generic: positive = in, negative = out
            total_in += float(np.sum(q[q > 0]))
            total_out += float(np.sum(np.abs(q[q < 0])))

    ratio = total_in / total_out if total_out > 0 else float("inf")
    passed = 0.95 <= ratio <= 1.05
    return total_in, total_out, passed


# ---------------------------------------------------------------------------
# Single solve
# ---------------------------------------------------------------------------
def solve_one(rates: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
    """Build model in a fresh tempdir, run MF6, read heads. Returns (h0, h1) or None."""
    ws = tempfile.mkdtemp(prefix="mf6_2l_")
    try:
        write_model_files(ws, rates)
        hds = os.path.join(ws, "gwf0", "head.hds")

        result = subprocess.run(
            [MF6_BIN, "mfsim.nam"],
            cwd=ws, capture_output=True, timeout=60,
        )
        if result.returncode != 0:
            return None

        if not os.path.exists(hds) or os.path.getsize(hds) < 40000:
            return None

        h0, h1 = read_heads(hds)
        return h0, h1
    finally:
        shutil.rmtree(ws, ignore_errors=True)


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
def make_dataset(n: int = 40, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate n samples by sweeping well rates uniformly in [-10, -50] m³/d."""
    rng = np.random.default_rng(seed)
    X, Y0, Y1 = [], [], []
    t0 = time.time()

    for i in range(n):
        rates = rng.uniform(-50.0, -10.0, 3).tolist()
        result = solve_one(rates)
        if result is None:
            print(f"    [warn] sample {i} failed, skipping")
            continue
        h0, h1 = result
        X.append(np.array(rates, dtype=np.float32))
        Y0.append(h0.ravel().astype(np.float32))
        Y1.append(h1.ravel().astype(np.float32))

    elapsed = time.time() - t0
    print(f"    {len(X)}/{n} samples generated in {elapsed:.1f}s")

    return np.array(X), np.array(Y0), np.array(Y1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_mlp() -> nn.Module:
    """MLP: 3 → 256 → 512 → 256 → 5000 (GELU activation)."""
    return nn.Sequential(
        nn.Linear(3, 256), nn.GELU(),
        nn.Linear(256, 512), nn.GELU(),
        nn.Linear(512, 256), nn.GELU(),
        nn.Linear(256, TOTAL_CELLS),
    )


def build_fno() -> FNOHeadPredictor:
    """Small FNO: in_dim=3, out_dim=5000, 50×50, width=8, modes=4, layers=2."""
    return FNOHeadPredictor(
        in_dim=3,
        out_dim=TOTAL_CELLS,
        nrow=NROW,
        ncol=NCOL,
        n_params=0,
        modes=4,
        layers=2,
        width=8,
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(
    model: nn.Module,
    X: np.ndarray, Y0: np.ndarray, Y1: np.ndarray,
    epochs: int = 80, lr: float = 1e-3, label: str = "",
) -> None:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    Xt = torch.tensor(X, dtype=torch.float32)
    Y0t = torch.tensor(Y0, dtype=torch.float32)
    Y1t = torch.tensor(Y1, dtype=torch.float32)

    for ep in range(epochs):
        opt.zero_grad()
        pred = model(Xt)  # (B, 5000)
        loss = loss_fn(pred[:, :CELLS], Y0t) + loss_fn(pred[:, CELLS:], Y1t)
        loss.backward()
        opt.step()
        if (ep + 1) % 20 == 0:
            print(f"      {label} ep{ep+1:3d}: loss={loss.item():.6f}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(model: nn.Module, X: np.ndarray, Y0: np.ndarray, Y1: np.ndarray) -> dict:
    """Evaluate on all test samples; return mean±std L2 per layer."""
    model.eval()
    with torch.no_grad():
        Xt = torch.tensor(X, dtype=torch.float32)
        pred = model(Xt).numpy()

    pred0 = pred[:, :CELLS]
    pred1 = pred[:, CELLS:]

    err0 = np.sqrt(np.mean((pred0 - Y0) ** 2, axis=1))  # per-sample L2
    err1 = np.sqrt(np.mean((pred1 - Y1) ** 2, axis=1))

    return {
        "l0_mean": float(err0.mean()),
        "l0_std": float(err0.std()),
        "l1_mean": float(err1.mean()),
        "l1_std": float(err1.std()),
        "pred0": pred0,
        "pred1": pred1,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_results(
    h0_mf: np.ndarray, h1_mf: np.ndarray,
    h0_sur: np.ndarray, h1_sur: np.ndarray,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    panels = [
        (axes[0, 0], h0_mf, "Layer 0 — MODFLOW 6"),
        (axes[0, 1], h0_sur, "Layer 0 — Surrogate"),
        (axes[1, 0], h1_mf, "Layer 1 — MODFLOW 6"),
        (axes[1, 1], h1_sur, "Layer 1 — Surrogate"),
    ]

    vmin = min(h0_mf.min(), h1_mf.min())
    vmax = max(h0_mf.max(), h1_mf.max())

    for ax, data, title in panels:
        im = ax.imshow(data, cmap="terrain", origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        # Well markers (layer 0 positions shown on all panels for reference)
        for r, c in WELLS:
            ax.plot(c, r, "r*", markersize=14, zorder=5, markeredgecolor="black")

    fig.suptitle("2-Layer MODFLOW 6 Surrogate — Head Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    print("=" * 70)
    print("2-Layer MODFLOW 6 Surrogate — Real-Inspired Example")
    print("=" * 70)
    print(f"  Grid: {NROW}×{NCOL}, {NLAY} layers, {DELRC} m cells ({NROW*DELRC:.0f} m domain)")
    print(f"  Layer 0 (confined):    K={K_L0}, K33={K33_L0}, top={top[0]}, bot={bot[0]}")
    print(f"  Layer 1 (semi-conf.):  K={K_L1}, K33={K33_L1}, top={top[1]}, bot={bot[1]}")
    chd_desc = (f"  CHD L0: L={CHD_L0_LEFT}m, R={CHD_L0_RIGHT}m\n"
                f"       L1: L={CHD_L1_LEFT}m, R={CHD_L1_RIGHT}m")
    print(chd_desc)
    print(f"  Wells (layer 0): {WELLS}, rates ∈ [-50, -10] m³/d")
    print(f"  MF6 binary: {MF6_BIN}")
    print()

    # --- [1] Dataset ---
    print("[1] Generating training dataset (40 MF6 solves) ...")
    X, Y0, Y1 = make_dataset(40, seed=42)
    n = X.shape[0]

    if n < 40:
        print(f"    WARNING: only {n} samples generated (target 40)")

    # Shuffle and split 32/8
    perm = np.random.default_rng(42).permutation(n)
    X, Y0, Y1 = X[perm], Y0[perm], Y1[perm]

    n_train = min(32, n - 1)  # ensure at least 1 test sample
    n_test = n - n_train
    Xtr, Xte = X[:n_train], X[n_train:]
    Y0tr, Y0te = Y0[:n_train], Y0[n_train:]
    Y1tr, Y1te = Y1[:n_train], Y1[n_train:]
    print(f"    Split: {n_train} train / {n_test} test")
    print()

    # --- [2] Train MLP ---
    print("[2] Training MLP (3→256→512→256→5000) ...")
    torch.manual_seed(42)
    mlp = build_mlp()
    n_params_mlp = sum(p.numel() for p in mlp.parameters())
    print(f"    Parameters: {n_params_mlp:,}")
    t0 = time.time()
    train_model(mlp, Xtr, Y0tr, Y1tr, epochs=80, lr=1e-3, label="MLP  ")
    mlp_time = time.time() - t0
    mlp_res = evaluate(mlp, Xte, Y0te, Y1te)
    print(f"    L2 error: L0={mlp_res['l0_mean']:.4f}±{mlp_res['l0_std']:.4f} m, "
          f"L1={mlp_res['l1_mean']:.4f}±{mlp_res['l1_std']:.4f} m")
    print(f"    Training time: {mlp_time:.1f}s")
    print()

    # --- [3] Train FNO ---
    print("[3] Training FNO (width=8, modes=4, layers=2, 50×50) ...")
    torch.manual_seed(42)
    fno = build_fno()
    n_params_fno = sum(p.numel() for p in fno.parameters())
    print(f"    Parameters: {n_params_fno:,}")
    print("    Note: FNO with 50×50 grid; using small width=8 for speed.")
    t0 = time.time()
    train_model(fno, Xtr, Y0tr, Y1tr, epochs=60, lr=5e-4, label="FNO  ")
    fno_time = time.time() - t0
    fno_res = evaluate(fno, Xte, Y0te, Y1te)
    print(f"    L2 error: L0={fno_res['l0_mean']:.4f}±{fno_res['l0_std']:.4f} m, "
          f"L1={fno_res['l1_mean']:.4f}±{fno_res['l1_std']:.4f} m")
    print(f"    Training time: {fno_time:.1f}s")
    print()

    # --- [4] Mass balance check ---
    print("[4] Mass balance verification (one test sample) ...")
    ws_mb = tempfile.mkdtemp(prefix="mf6_mb_")
    try:
        rates = Xte[0].tolist()
        write_model_files(ws_mb, rates)
        subprocess.run([MF6_BIN, "mfsim.nam"], cwd=ws_mb, capture_output=True, timeout=60)
        bud_path = os.path.join(ws_mb, "gwf0", "budget.bud")
        if os.path.exists(bud_path) and os.path.getsize(bud_path) > 100:
            t_in, t_out, ok = check_mass_balance(bud_path)
            print(f"    Total in:  {t_in:.4f} m³/d")
            print(f"    Total out: {t_out:.4f} m³/d")
            if t_out > 0:
                print(f"    Ratio:     {t_in/t_out:.6f}")
            print(f"    {'PASS ✓' if ok else 'FAIL ✗'} (within 5% tolerance)")
            if not ok:
                print("    [WARNING] Mass balance not satisfied within 5%")
        else:
            print("    [warn] budget.bud not found, skipping")
    finally:
        shutil.rmtree(ws_mb, ignore_errors=True)
    print()

    # --- [5] Visualization ---
    print("[5] Generating visualization ...")
    mlp_score = mlp_res["l0_mean"] + mlp_res["l1_mean"]
    fno_score = fno_res["l0_mean"] + fno_res["l1_mean"]
    best = mlp if mlp_score < fno_score else fno
    best_name = "MLP" if best is mlp else "FNO"
    print(f"    Using {best_name} for visualization (lower combined L2)")

    h0_mf = Y0te[0].reshape(NROW, NCOL)
    h1_mf = Y1te[0].reshape(NROW, NCOL)
    best_pred = mlp_res if best is mlp else fno_res
    h0_sur = best_pred["pred0"][0].reshape(NROW, NCOL)
    h1_sur = best_pred["pred1"][0].reshape(NROW, NCOL)

    _script_dir = os.path.dirname(os.path.abspath(__file__))
    out_png = os.path.join(_script_dir, "2layer_realsite_results.png")
    plot_results(h0_mf, h1_mf, h0_sur, h1_sur, out_png)
    print()

    # --- [6] Summary table ---
    print("[6] Summary")
    print("=" * 70)
    print(f"{'Model':<10} {'Params':>10} {'L0 err (m)':>16} {'L1 err (m)':>16} {'Time (s)':>10}")
    print(f"{'-'*10} {'-'*10} {'-'*16} {'-'*16} {'-'*10}")
    print(f"{'MLP':<10} {n_params_mlp:>10,} "
          f"{mlp_res['l0_mean']:.4f}±{mlp_res['l0_std']:.4f} "
          f"{mlp_res['l1_mean']:.4f}±{mlp_res['l1_std']:.4f} "
          f"{mlp_time:>8.1f}")
    print(f"{'FNO':<10} {n_params_fno:>10,} "
          f"{fno_res['l0_mean']:.4f}±{fno_res['l0_std']:.4f} "
          f"{fno_res['l1_mean']:.4f}±{fno_res['l1_std']:.4f} "
          f"{fno_time:>8.1f}")
    print("=" * 70)
    print(f"\n  PNG saved to: {out_png}")
    print("  DONE ✓")


if __name__ == "__main__":
    main()
