"""Jupyter notebook utilities for interactive surrogate inspection."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from flopy_surrogate.train.trainer import Trainer

logger = logging.getLogger(__name__)


def display_surrogate(model: nn.Module, nrow: int, ncol: int) -> str:
    """Render model architecture summary as an HTML table.

    Parameters
    ----------
    model : nn.Module
        Any PyTorch module.
    nrow : int
        Grid rows (for context).
    ncol : int
        Grid columns (for context).

    Returns
    -------
    str
        HTML string with a table of layers, parameters, and shapes.
    """
    rows: list[str] = []
    for name, module in model.named_children():
        n_params = sum(p.numel() for p in module.parameters())
        rows.append(
            f"<tr><td>{name}</td><td>{module.__class__.__name__}</td>"
            f"<td>{n_params:,}</td></tr>"
        )

    total_params = sum(p.numel() for p in model.parameters())
    body = "\n".join(rows) if rows else "<tr><td colspan='3'>No sub-layers</td></tr>"
    html = (
        f"<h3>{model.__class__.__name__} \u2014 {nrow}\u00d7{ncol} grid</h3>\n"
        '<table border="1" cellpadding="4" style="border-collapse:collapse;">\n'
        "  <thead><tr><th>Layer</th><th>Type</th><th>Params</th></tr></thead>\n"
        f"  <tbody>{body}</tbody>\n"
        f'  <tfoot><tr><td colspan="2"><b>Total</b></td>'
        f"<td><b>{total_params:,}</b></td></tr></tfoot>\n"
        "</table>"
    )
    return html


def animate_prediction(
    model: nn.Module,
    X_batch: np.ndarray,
    Y_batch: np.ndarray,
    nrow: int,
    ncol: int,
) -> str:
    """Generate a static HTML comparison table of predictions vs targets.

    Parameters
    ----------
    model : nn.Module
        Trained model in eval mode.
    X_batch : np.ndarray
        Input batch, shape ``(B, in_dim)``.
    Y_batch : np.ndarray
        Target batch, shape ``(B, out_dim)``.
    nrow : int
        Grid rows.
    ncol : int
        Grid columns.

    Returns
    -------
    str
        HTML table comparing a few sample predictions with targets.
    """
    model.eval()
    n_show = min(5, X_batch.shape[0])
    with torch.no_grad():
        X_t = torch.from_numpy(X_batch[:n_show].astype(np.float32))
        preds = model(X_t).numpy()

    rows = ""
    for i in range(n_show):
        p_flat = preds[i].flatten()[:nrow * ncol]
        t_flat = Y_batch[i].flatten()[:nrow * ncol]
        mse = float(np.mean((p_flat - t_flat) ** 2))
        rows += (
            f"<tr><td>{i}</td>"
            f"<td>{p_flat[:4].tolist()}...</td>"
            f"<td>{t_flat[:4].tolist()}...</td>"
            f"<td>{mse:.6f}</td></tr>\n"
        )

    html = (
        "<h3>Prediction vs Target (first 5 samples)</h3>\n"
        '<table border="1" cellpadding="4" style="border-collapse:collapse;">\n'
        "  <thead><tr><th>#</th><th>Pred (first 4)</th><th>Target (first 4)</th>"
        "<th>MSE</th></tr></thead>\n"
        f"  <tbody>{rows}</tbody>\n"
        "</table>"
    )
    return html


def train_interactive(
    env: Any,
    model: nn.Module,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a model and return a dict suitable for notebook plotting.

    Parameters
    ----------
    env : Any
        An environment object that provides ``X_train``, ``Y_train``
        and optionally ``X_val``, ``Y_val``.
    model : nn.Module
        The model to train.
    epochs : int
        Number of training epochs.
    batch_size : int
    lr : float
    seed : int

    Returns
    -------
    dict
        Keys: ``"model"``, ``"history"``, ``"epochs"``, ``"final_loss"``.
    """
    X_train = np.asarray(env.X_train)
    Y_train = np.asarray(env.Y_train)

    X_val: np.ndarray | None = None
    Y_val: np.ndarray | None = None
    if hasattr(env, "X_val"):
        X_val = np.asarray(env.X_val)
        Y_val = np.asarray(env.Y_val)

    from flopy_surrogate.core.dataset import SurrogateDataset

    ds_train = SurrogateDataset(X_train, Y_train)
    ds_val = SurrogateDataset(X_val, Y_val) if X_val is not None and Y_val is not None else None

    trainer = Trainer(
        model=model,
        train_ds=ds_train,
        val_ds=ds_val,
        lr=lr,
        seed=seed,
    )
    history = trainer.fit(epochs=epochs, batch_size=batch_size)

    return {
        "model": model,
        "history": history,
        "epochs": epochs,
        "final_loss": history["train_loss"][-1] if history["train_loss"] else float("nan"),
    }
