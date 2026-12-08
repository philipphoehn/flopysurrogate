"""Tests for the PINN loss."""

from __future__ import annotations

import torch

from flopy_surrogate.train.pinn_loss import PINNHeadLoss


def test_linear_field_pde_residual_near_zero() -> None:
    """A linear gradient has zero Laplacian, so PDE residual ~ 0."""
    H, W = 16, 16
    # h = x + y (linear, Laplacian = 0)
    x = torch.linspace(0, 1, W)
    y = torch.linspace(0, 1, H)
    H_grid, W_grid = torch.meshgrid(y, x, indexing="ij")
    linear = (H_grid + W_grid).unsqueeze(0)  # (1, H, W)

    loss_fn = PINNHeadLoss(w_data=0.0, w_pde=1.0, w_well=0.0)
    loss = loss_fn(linear, linear)
    assert loss.item() < 1e-2, f"PDE residual for linear field should be small, got {loss.item()}"


def test_random_field_pde_residual_positive() -> None:
    """A random field has non-zero Laplacian, so PDE residual > 0."""
    torch.manual_seed(42)
    random_field = torch.randn(1, 16, 16)

    loss_fn = PINNHeadLoss(w_data=0.0, w_pde=1.0, w_well=0.0)
    loss = loss_fn(random_field, random_field)
    assert loss.item() > 0, "PDE residual for random field should be > 0"


def test_data_loss_component() -> None:
    """MSE data loss should be zero when pred == target."""
    field = torch.randn(2, 8, 8)
    loss_fn = PINNHeadLoss(w_data=1.0, w_pde=0.0, w_well=0.0)
    loss = loss_fn(field, field)
    assert loss.item() < 1e-6
