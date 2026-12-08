"""Tests for 3-D FNO model (SpectralConv3d + FNO3DHeadPredictor)."""

from __future__ import annotations

import torch
import torch.nn as nn

from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.fno3d import FNO3DHeadPredictor, SpectralConv3d

# ---------------------------------------------------------------------------
# SpectralConv3d unit tests
# ---------------------------------------------------------------------------


def test_spectral_conv3d_shape() -> None:
    """Output shape matches input spatial dims with correct out_ch."""
    conv = SpectralConv3d(in_ch=4, out_ch=8, modes1=2, modes2=2, modes3=2)
    x = torch.randn(2, 4, 6, 8, 10)
    out = conv(x)
    assert out.shape == (2, 8, 6, 8, 10)


def test_spectral_conv3d_gradient() -> None:
    """Backward pass produces non-zero gradients on all weight tensors."""
    # modes=2 ensures non-DC bins exist where irfftn uses both real & imag parts
    conv = SpectralConv3d(in_ch=2, out_ch=3, modes1=2, modes2=2, modes3=2)
    x = torch.randn(1, 2, 6, 8, 10)
    out = conv(x)
    target = torch.randn_like(out)
    (out * target).sum().backward()
    for name in ("w1_real", "w1_imag", "w2_real", "w2_imag"):
        param: nn.Parameter = getattr(conv, name)
        assert param.grad is not None
        assert param.grad.abs().sum() > 0, f"{name} gradient is zero"


# ---------------------------------------------------------------------------
# FNO3DHeadPredictor shape & interface tests
# ---------------------------------------------------------------------------


def test_fno3d_forward_shape() -> None:
    """Forward on (B, in_dim) gives (B, out_dim)."""
    model = FNO3DHeadPredictor(
        in_dim=120, out_dim=120, nlayer=3, nrow=5, ncol=8,
        modes=2, layers=2, width=16,
    )
    x = torch.randn(2, 120)
    out = model(x)
    assert out.shape == (2, 120)


def test_fno3d_inherits_base() -> None:
    """FNO3DHeadPredictor is a BaseSurrogateModel."""
    model = FNO3DHeadPredictor(
        in_dim=24, out_dim=24, nlayer=2, nrow=3, ncol=4,
        modes=1, layers=1, width=8,
    )
    assert isinstance(model, BaseSurrogateModel)
    assert model.state_size() == (24, 24)


def test_fno3d_multiple_layers_param() -> None:
    """in_dim > nlayer*nrow*ncol (extra params) works via Linear lift."""
    nlayer, nrow, ncol = 2, 3, 4
    base = nlayer * nrow * ncol  # 24
    in_dim = base + 5  # 29 (5 extra params)
    model = FNO3DHeadPredictor(
        in_dim=in_dim, out_dim=base, nlayer=nlayer, nrow=nrow, ncol=ncol,
        n_params=5, modes=1, layers=1, width=8,
    )
    x = torch.randn(2, in_dim)
    out = model(x)
    assert out.shape == (2, base)


# ---------------------------------------------------------------------------
# Parameter-count sanity
# ---------------------------------------------------------------------------


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_fno3d_param_count_small() -> None:
    """3x5x8 grid with default config stays under 1M params."""
    model = FNO3DHeadPredictor(
        in_dim=3 * 5 * 8, out_dim=3 * 5 * 8,
        nlayer=3, nrow=5, ncol=8,
        modes=4, layers=3, width=32,
    )
    n = _count_params(model)
    assert n < 1_000_000, f"Param count {n} exceeds 1M"


def test_fno3d_param_count_large() -> None:
    """5x20x20 grid with default config stays under 1M params."""
    model = FNO3DHeadPredictor(
        in_dim=5 * 20 * 20, out_dim=5 * 20 * 20,
        nlayer=5, nrow=20, ncol=20,
        modes=4, layers=3, width=32,
    )
    n = _count_params(model)
    assert n < 1_000_000, f"Param count {n} exceeds 1M"


# ---------------------------------------------------------------------------
# Resolution independence (critical)
# ---------------------------------------------------------------------------


def test_fno3d_resolution_independent() -> None:
    """state_dict from 2x4x4 model loads into 2x8x8 model (modes=2 fits both)."""
    common = dict(modes=2, layers=2, width=16)

    model_small = FNO3DHeadPredictor(
        in_dim=2 * 4 * 4, out_dim=2 * 4 * 4,
        nlayer=2, nrow=4, ncol=4, **common,
    )
    model_large = FNO3DHeadPredictor(
        in_dim=2 * 8 * 8, out_dim=2 * 8 * 8,
        nlayer=2, nrow=8, ncol=8, **common,
    )

    sd = model_small.state_dict()
    model_large.load_state_dict(sd)  # must not raise

    # Verify forward works on both
    x_small = torch.randn(1, 32)
    x_large = torch.randn(1, 128)
    assert model_small(x_small).shape == (1, 32)
    assert model_large(x_large).shape == (1, 128)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_fno3d_deterministic() -> None:
    """Same input gives same output in eval mode."""
    model = FNO3DHeadPredictor(
        in_dim=24, out_dim=24, nlayer=2, nrow=3, ncol=4,
        modes=1, layers=2, width=8,
    )
    model.eval()
    x = torch.randn(1, 24)
    with torch.no_grad():
        o1 = model(x)
        o2 = model(x)
    assert torch.equal(o1, o2)


# ---------------------------------------------------------------------------
# Training convergence
# ---------------------------------------------------------------------------


def test_fno3d_training_converges() -> None:
    """Loss decreases when training on a simple constant-per-layer target."""
    nlayer, nrow, ncol = 3, 4, 4
    dim = nlayer * nrow * ncol  # 48

    # Target: layer 0 = 0, layer 1 = 1, layer 2 = 2
    target = torch.zeros(1, dim)
    target[0, 0 : nrow * ncol] = 0.0
    target[0, nrow * ncol : 2 * nrow * ncol] = 1.0
    target[0, 2 * nrow * ncol :] = 2.0

    # Input: same constant field (identity-like task)
    x_input = target.clone()

    model = FNO3DHeadPredictor(
        in_dim=dim, out_dim=dim, nlayer=nlayer, nrow=nrow, ncol=ncol,
        modes=1, layers=2, width=16,
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    first_loss = None
    for epoch in range(60):
        opt.zero_grad()
        pred = model(x_input)
        loss = loss_fn(pred, target)
        loss.backward()
        opt.step()
        if epoch == 0:
            first_loss = loss.item()

    assert first_loss is not None
    assert loss.item() < first_loss, (
        f"Loss did not decrease: first={first_loss:.4f}, last={loss.item():.4f}"
    )
