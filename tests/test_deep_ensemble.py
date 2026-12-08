"""Tests for DeepEnsemble."""

from __future__ import annotations

import numpy as np
import torch

from flopy_surrogate.core.ensemble import DeepEnsemble
from flopy_surrogate.models import MLPHeadPredictor


def test_deep_ensemble_mean_and_std() -> None:
    """Train 3 members of tiny MLP; assert mean is valid and std > 0."""
    torch.manual_seed(0)
    dim = 10
    n = 64
    X = np.random.randn(n, dim).astype(np.float32)
    Y = (X * 2.0).astype(np.float32)
    X_t = torch.from_numpy(X)
    Y_t = torch.from_numpy(Y)

    def factory() -> MLPHeadPredictor:
        return MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=[32])

    ens = DeepEnsemble(n_members=3, model_factory=factory)
    ens.train_deep(X_t, Y_t, epochs=3, batch_size=16)

    x_test = torch.randn(1, dim)
    mean, std = ens.predict(x_test)

    assert mean.shape == (1, dim)
    assert std.shape == (1, dim)
    assert torch.all(std >= 0), "std must be non-negative"
    # with different seeds, members should differ slightly
    assert std.max() > 0, "std should be > 0 for different-seed members"


def test_deep_ensemble_predict_uncertainty() -> None:
    torch.manual_seed(0)
    dim = 8
    X = torch.randn(16, dim)
    Y = X * 1.5

    def factory() -> MLPHeadPredictor:
        return MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=[16])

    ens = DeepEnsemble(n_members=2, model_factory=factory)
    ens.train_deep(X, Y, epochs=2, batch_size=8)

    result = ens.predict_uncertainty(torch.randn(1, dim))
    assert "mean" in result
    assert "std" in result
    assert "members" in result
    assert len(result["members"]) == 2
    assert "p10" in result
    assert "p90" in result
