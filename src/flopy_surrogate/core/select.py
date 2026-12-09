"""Intelligent surrogate architecture selection based on grid size and budget.

Selects the most appropriate neural-network architecture for a given
spatial grid, respecting optional parameter-count budgets.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.fno import FNOHeadPredictor
from flopy_surrogate.models.fno3d import FNO3DHeadPredictor
from flopy_surrogate.models.spatial import CNNHeadPredictor, ResidualMLP

logger = logging.getLogger(__name__)

_CNN_THRESHOLD = 4096
_MLP_THRESHOLD = 400


def _count_params(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters())


def _build_mlp(nrow: int, ncol: int, budget: int | None = None) -> BaseSurrogateModel | None:
    """Build a ResidualMLP, trying reduced configs if budget is tight."""
    grid = nrow * ncol
    configs: list[tuple[int, ...]] = [
        (128, 256),
        (64, 128),
        (32, 64),
    ]
    if budget is None:
        return ResidualMLP(in_dim=grid, out_dim=grid, hidden_dims=configs[0])
    for dims in configs:
        m = ResidualMLP(in_dim=grid, out_dim=grid, hidden_dims=dims)
        if _count_params(m) <= budget:
            return m
    return None


def _build_cnn(nrow: int, ncol: int, budget: int | None = None) -> BaseSurrogateModel | None:
    """Build a CNNHeadPredictor, trying reduced configs if budget is tight."""
    grid = nrow * ncol
    configs: list[tuple[int, int]] = [
        (32, 4),
        (16, 3),
        (8, 2),
    ]
    if budget is None:
        return CNNHeadPredictor(
            in_dim=grid, out_dim=grid, nrow=nrow, ncol=ncol,
            base_channels=configs[0][0], depth=configs[0][1],
        )
    for channels, depth in configs:
        m = CNNHeadPredictor(
            in_dim=grid, out_dim=grid, nrow=nrow, ncol=ncol,
            base_channels=channels, depth=depth,
        )
        if _count_params(m) <= budget:
            return m
    return None


def _build_fno(nrow: int, ncol: int, budget: int | None = None) -> BaseSurrogateModel | None:
    """Build an FNOHeadPredictor, trying reduced configs if budget is tight."""
    grid = nrow * ncol
    configs: list[tuple[int, int, int]] = [
        (4, 3, 32),
        (4, 2, 16),
        (2, 1, 8),
    ]
    if budget is None:
        return FNOHeadPredictor(
            in_dim=grid, out_dim=grid, nrow=nrow, ncol=ncol,
            modes=configs[0][0], layers=configs[0][1], width=configs[0][2],
        )
    for modes, layers, width in configs:
        m = FNOHeadPredictor(
            in_dim=grid, out_dim=grid, nrow=nrow, ncol=ncol,
            modes=modes, layers=layers, width=width,
        )
        if _count_params(m) <= budget:
            return m
    return None


def _build_fno3d(
    nrow: int, ncol: int, nlayer: int, budget: int | None = None
) -> BaseSurrogateModel | None:
    """Build an FNO3DHeadPredictor, trying reduced configs if budget is tight."""
    grid = nlayer * nrow * ncol
    configs: list[tuple[int, int, int]] = [
        (4, 3, 32),
        (4, 2, 16),
        (2, 1, 8),
    ]
    if budget is None:
        return FNO3DHeadPredictor(
            in_dim=grid, out_dim=grid, nlayer=nlayer, nrow=nrow, ncol=ncol,
            modes=configs[0][0], layers=configs[0][1], width=configs[0][2],
        )
    for modes, layers, width in configs:
        m = FNO3DHeadPredictor(
            in_dim=grid, out_dim=grid, nlayer=nlayer, nrow=nrow, ncol=ncol,
            modes=modes, layers=layers, width=width,
        )
        if _count_params(m) <= budget:
            return m
    return None


def _log_selection(
    model: BaseSurrogateModel,
    nrow: int,
    ncol: int,
    grid: int,
    budget: int | None,
    preferred: str,
    nlayer: int = 1,
) -> None:
    """Log the selection decision in the expected format."""
    name = type(model).__name__
    params = _count_params(model)
    budget_str = f" < budget {budget:,}" if budget is not None else ""
    if preferred == "fno3d":
        reason = (
            f"3D grid ({grid} 2D cells, {nlayer} layers) "
            f"exceeds CNN threshold {_CNN_THRESHOLD}"
        )
    elif preferred == "fno":
        reason = f"grid {nrow}x{ncol} ({grid} cells) exceeds CNN threshold {_CNN_THRESHOLD}"
    elif preferred == "cnn":
        reason = (
            f"grid {nrow}x{ncol} ({grid} cells) "
            f"in CNN range (>{_MLP_THRESHOLD}, ≤{_CNN_THRESHOLD})"
        )
    else:
        reason = f"grid {nrow}x{ncol} ({grid} cells) ≤ MLP threshold {_MLP_THRESHOLD}"
    logger.info("Selected %s: %s; params=%s%s", name, reason, f"{params:,}", budget_str)


def _validate_select(
    nrow: int,
    ncol: int,
    n_params: int,
    grid: int,
    candidates: list[str],
    device: str | torch.device | None,
    seed: int,
    budget: int | None,
    nlayer: int = 1,
) -> BaseSurrogateModel:
    """Train each candidate briefly and return the one with lowest validation MSE."""
    torch.manual_seed(seed)
    dev = device or torch.device("cpu")

    X = torch.randn(50, grid)
    Y = torch.randn(50, grid)
    X_train, X_val = X[:40], X[40:]
    Y_train, Y_val = Y[:40], Y[40:]

    results: list[tuple[float, BaseSurrogateModel]] = []

    for arch in candidates:
        torch.manual_seed(seed)
        if arch == "mlp":
            model = _build_mlp(nrow, ncol, budget)
        elif arch == "cnn":
            model = _build_cnn(nrow, ncol, budget)
        elif arch == "fno3d":
            model = _build_fno3d(nrow, ncol, nlayer, budget)
        else:
            model = _build_fno(nrow, ncol, budget)

        if model is None:
            logger.debug("validate: %s exceeds budget, skipping", arch)
            continue

        model = model.to(dev)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        for _ in range(20):
            optimizer.zero_grad()
            pred = model(X_train.to(dev))
            loss = torch.nn.functional.mse_loss(pred, Y_train.to(dev))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(X_val.to(dev))
            mse = torch.nn.functional.mse_loss(pred_val, Y_val.to(dev)).item()

        logger.info("validate: %s → MSE=%.6f", type(model).__name__, mse)
        results.append((mse, model))

    if not results:
        raise ValueError(
            f"validate: no architecture fits within budget_params={budget} "
            f"for grid {nrow}x{ncol} ({grid} cells)"
        )

    results.sort(key=lambda x: x[0])
    best_mse, best_model = results[0]
    logger.info(
        "validate: selected %s (MSE=%.6f) over %d candidates",
        type(best_model).__name__, best_mse, len(results),
    )
    return best_model


def select_surrogate(
    nrow: int,
    ncol: int,
    n_params: int,
    n_samples: int = 500,
    n_timesteps: int = 50,
    device: str | torch.device | None = None,
    budget_params: int | None = None,
    validate: bool = False,
    seed: int = 42,
    dimension: int = 2,
    nlayer: int = 1,
) -> BaseSurrogateModel:
    """Intelligently select a surrogate architecture for the given grid.

    Decision table (by grid cell count):
    - ≤ 400 cells (≤ 20×20): ``ResidualMLP``
    - ≤ 4096 cells (≤ 64×64): ``CNNHeadPredictor``
    - > 4096 cells: ``FNOHeadPredictor``

    If ``budget_params`` is set, the function falls back to smaller
    configurations or architectures until the parameter budget is met.
    If no architecture fits, a ``ValueError`` is raised.

    Parameters
    ----------
    nrow, ncol : int
        Spatial grid dimensions.
    n_params : int
        Number of extra scalar parameters (informational).
    n_samples : int
        Typical training sample count (informational for logging).
    n_timesteps : int
        Number of timesteps (informational for logging).
    device : str or torch.device, optional
        Target device for the returned model.
    budget_params : int, optional
        Maximum allowed parameter count.
    validate : bool
        If True, briefly train each candidate and return the best.
    seed : int
        Random seed for reproducibility (validate mode).
    dimension : int
        Spatial dimensionality: 2 (default) or 3 for multi-layer aquifers.
        When 3 and the 3-D cell count exceeds the CNN threshold,
        FNO3DHeadPredictor is preferred.
    nlayer : int
        Number of vertical aquifer layers (used when dimension=3). Default 1.

    Returns
    -------
    BaseSurrogateModel
        The selected (and optionally device-moved) model instance.

    Raises
    ------
    ValueError
        If no architecture satisfies the parameter budget.

    Examples
    --------
    >>> m = select_surrogate(nrow=10, ncol=10, n_params=1)
    >>> type(m).__name__
    'ResidualMLP'
    """
    grid = nrow * ncol

    # Determine preferred architecture
    if dimension == 3:
        total_cells = nlayer * nrow * ncol
        if total_cells > _CNN_THRESHOLD:
            preferred = "fno3d"
        elif grid <= _MLP_THRESHOLD:
            preferred = "mlp"
        elif grid <= _CNN_THRESHOLD:
            preferred = "cnn"
        else:
            preferred = "fno"
    elif grid <= _MLP_THRESHOLD:
        preferred = "mlp"
    elif grid <= _CNN_THRESHOLD:
        preferred = "cnn"
    else:
        preferred = "fno"

    # Ordered candidate list: preferred first, then fall back to smaller
    if preferred == "fno3d":
        candidates = ["fno3d", "fno", "cnn"]
    elif preferred == "mlp":
        candidates = ["mlp"]
    elif preferred == "cnn":
        candidates = ["cnn", "mlp"]
    else:
        candidates = ["fno", "cnn", "mlp"]

    # --- Validate mode: brief training comparison ---
    if validate:
        model = _validate_select(
            nrow, ncol, n_params, grid, candidates, device, seed, budget_params,
            nlayer=nlayer,
        )
        if device is not None:
            model = model.to(device)
        return model

    # --- Heuristic mode: pick first that fits budget ---
    for arch in candidates:
        if arch == "mlp":
            candidate: BaseSurrogateModel | None = _build_mlp(nrow, ncol, budget_params)
        elif arch == "cnn":
            candidate = _build_cnn(nrow, ncol, budget_params)
        elif arch == "fno3d":
            candidate = _build_fno3d(nrow, ncol, nlayer, budget_params)
        else:
            candidate = _build_fno(nrow, ncol, budget_params)

        if candidate is not None:
            _log_selection(candidate, nrow, ncol, grid, budget_params, preferred, nlayer=nlayer)
            if device is not None:
                candidate = candidate.to(device)
            return candidate

    raise ValueError(
        f"No architecture fits within budget_params={budget_params:,} "
        f"for grid {nrow}x{ncol} ({grid} cells). "
        f"Tried architectures: {', '.join(candidates)}. "
        f"Increase the budget or reduce the grid size."
    )
