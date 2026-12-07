"""Tests for R6.3: intelligent architecture selection."""

import pytest
import torch

from flopy_surrogate import select_surrogate
from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.fno import FNOHeadPredictor
from flopy_surrogate.models.spatial import CNNHeadPredictor, ResidualMLP


class TestSelectSurrogate:
    def test_small_grid_returns_residual_mlp(self):
        m = select_surrogate(nrow=10, ncol=10, n_params=1)
        assert isinstance(m, ResidualMLP)
        assert m.in_dim == 100 and m.out_dim == 100

    def test_medium_grid_returns_cnn(self):
        m = select_surrogate(nrow=32, ncol=32, n_params=2)
        assert isinstance(m, CNNHeadPredictor)

    def test_large_grid_returns_fno(self):
        m = select_surrogate(nrow=100, ncol=100, n_params=2)
        assert isinstance(m, FNOHeadPredictor)

    def test_budget_params_respected(self):
        # Tiny budget should force fallback to a smaller config
        m = select_surrogate(nrow=10, ncol=10, n_params=1, budget_params=100000)
        assert sum(p.numel() for p in m.parameters()) <= 100000

    def test_budget_too_small_raises(self):
        with pytest.raises(ValueError, match="budget"):
            select_surrogate(nrow=100, ncol=100, n_params=1, budget_params=10)

    def test_returns_base_model(self):
        m = select_surrogate(nrow=20, ncol=20, n_params=1)
        assert isinstance(m, BaseSurrogateModel)

    def test_forward_works(self):
        m = select_surrogate(nrow=10, ncol=10, n_params=1)
        x = torch.randn(2, 100)
        y = m(x)
        assert y.shape == (2, 100)

    def test_forward_works_cnn(self):
        m = select_surrogate(nrow=32, ncol=32, n_params=1)
        x = torch.randn(2, 1024)
        y = m(x)
        assert y.shape == (2, 1024)

    def test_forward_works_fno(self):
        m = select_surrogate(nrow=100, ncol=100, n_params=1)
        x = torch.randn(1, 10000)
        y = m(x)
        assert y.shape == (1, 10000)
