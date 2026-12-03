"""Plotting helpers for surrogate vs. MODFLOW comparison."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_head_comparison(
    heads_surrogate: np.ndarray,
    heads_truth: np.ndarray,
    nrow: int,
    ncol: int,
    title: str = "Surrogate vs MODFLOW",
    save_path: str | None = None,
) -> plt.Figure:
    """Side-by-side contour plots of surrogate and MODFLOW head fields.

    Parameters
    ----------
    heads_surrogate, heads_truth : np.ndarray
        Flat or 2-D head arrays.
    nrow, ncol : int
        Grid dimensions.
    title : str
    save_path : str, optional

    Returns
    -------
    matplotlib.Figure
    """
    def _reshape(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a).flatten()
        return a[: nrow * ncol].reshape(nrow, ncol)

    hs = _reshape(heads_surrogate)
    ht = _reshape(heads_truth)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, label in [
        (axes[0], hs, "Surrogate"),
        (axes[1], ht, "MODFLOW"),
    ]:
        im = ax.contourf(np.arange(ncol), np.arange(nrow), data, levels=20, cmap="viridis")
        ax.set_title(label)
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        fig.colorbar(im, ax=ax, label="Head (m)")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"saved → {save_path}")
    return fig
