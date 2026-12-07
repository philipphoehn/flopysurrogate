"""Unit tests for spatial models: ResidualMLP, CNNHeadPredictor, UNetHeadPredictor."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from flopy_surrogate import (
    BaseSurrogateModel,
    CNNHeadPredictor,
    MLPHeadPredictor,
    ResidualMLP,
    SurrogateSimulator,
    UNetHeadPredictor,
)


# ================================================================== #
# ResidualMLP
# ================================================================== #
class TestResidualMLP:
    def test_forward_shape(self):
        m = ResidualMLP(in_dim=100, out_dim=50, hidden_dims=(64, 128))
        x = torch.randn(2, 100)
        y = m(x)
        assert y.shape == (2, 50)

    def test_is_base(self):
        m = ResidualMLP(in_dim=10, out_dim=5)
        assert isinstance(m, BaseSurrogateModel)
        assert m.state_size() == (10, 5)

    def test_gradient_flow(self):
        m = ResidualMLP(in_dim=20, out_dim=10, hidden_dims=(32,))
        x = torch.randn(4, 20, requires_grad=True)
        y = m(x)
        y.sum().backward()
        for p in m.parameters():
            if p.requires_grad:
                assert not torch.isnan(p.grad).any(), f"NaN grad in {p.shape}"

    @pytest.mark.parametrize("hidden_dims", [(16,), (16, 32, 64)])
    def test_different_hidden_dims(self, hidden_dims):
        m = ResidualMLP(in_dim=30, out_dim=10, hidden_dims=hidden_dims)
        x = torch.randn(3, 30)
        y = m(x)
        assert y.shape == (3, 10)
        assert not torch.isnan(y).any()

    def test_dropout_mode(self):
        m = ResidualMLP(in_dim=20, out_dim=10, hidden_dims=(32, 32), dropout=0.5)
        x = torch.randn(4, 20)

        m.train()
        y_train = m(x)
        assert y_train.shape == (4, 10)
        assert not torch.isnan(y_train).any()

        m.eval()
        y_eval = m(x)
        assert y_eval.shape == (4, 10)
        assert not torch.isnan(y_eval).any()


# ================================================================== #
# CNNHeadPredictor
# ================================================================== #
class TestCNNHeadPredictor:
    def test_forward_shape_10x10(self):
        m = CNNHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        x = torch.randn(2, 100)
        y = m(x)
        assert y.shape == (2, 100)

    def test_forward_shape_20x20(self):
        m = CNNHeadPredictor(in_dim=400, out_dim=400, nrow=20, ncol=20)
        x = torch.randn(2, 400)
        y = m(x)
        assert y.shape == (2, 400)

    def test_forward_shape_mismatch(self):
        # in_dim != nrow*ncol → input projection is used
        m = CNNHeadPredictor(in_dim=50, out_dim=200, nrow=10, ncol=10)
        x = torch.randn(2, 50)
        y = m(x)
        assert y.shape == (2, 200)

    def test_is_base(self):
        m = CNNHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        assert isinstance(m, BaseSurrogateModel)
        assert m.state_size() == (100, 100)
        assert m.nrow == 10
        assert m.ncol == 10

    def test_gradient_flow(self):
        m = CNNHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        x = torch.randn(2, 100, requires_grad=True)
        y = m(x)
        y.sum().backward()
        for p in m.parameters():
            if p.requires_grad:
                assert not torch.isnan(p.grad).any(), f"NaN grad in {p.shape}"

    def test_param_count_less_than_mlp(self):
        cnn = CNNHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        mlp = MLPHeadPredictor(in_dim=100, out_dim=100, hidden_dims=(256, 512, 1024))
        cnn_params = sum(p.numel() for p in cnn.parameters())
        mlp_params = sum(p.numel() for p in mlp.parameters())
        assert cnn_params < mlp_params, f"CNN {cnn_params} >= MLP {mlp_params}"

    def test_depth_1(self):
        m = CNNHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10, depth=1)
        x = torch.randn(2, 100)
        y = m(x)
        assert y.shape == (2, 100)
        assert not torch.isnan(y).any()


# ================================================================== #
# UNetHeadPredictor
# ================================================================== #
class TestUNetHeadPredictor:
    def test_forward_shape_10x10(self):
        m = UNetHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        x = torch.randn(2, 100)
        y = m(x)
        assert y.shape == (2, 100)

    def test_forward_shape_20x20(self):
        m = UNetHeadPredictor(in_dim=400, out_dim=400, nrow=20, ncol=20)
        x = torch.randn(2, 400)
        y = m(x)
        assert y.shape == (2, 400)

    def test_is_base(self):
        m = UNetHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        assert isinstance(m, BaseSurrogateModel)
        assert m.state_size() == (100, 100)
        assert m.nrow == 10
        assert m.ncol == 10

    def test_gradient_flow(self):
        m = UNetHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        x = torch.randn(2, 100, requires_grad=True)
        y = m(x)
        y.sum().backward()
        for p in m.parameters():
            if p.requires_grad:
                assert not torch.isnan(p.grad).any(), f"NaN grad in {p.shape}"

    def test_depth_2(self):
        m = UNetHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10, depth=2)
        x = torch.randn(2, 100)
        y = m(x)
        assert y.shape == (2, 100)
        assert not torch.isnan(y).any()

    def test_param_count_less_than_mlp(self):
        unet = UNetHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        mlp = MLPHeadPredictor(in_dim=100, out_dim=100, hidden_dims=(256, 512, 1024))
        unet_params = sum(p.numel() for p in unet.parameters())
        mlp_params = sum(p.numel() for p in mlp.parameters())
        assert unet_params < mlp_params, f"U-Net {unet_params} >= MLP {mlp_params}"


# ================================================================== #
# Integration with SurrogateSimulator
# ================================================================== #
class TestSpatialModelIntegration:
    def test_surrogate_simulator_with_cnn(self):
        m = CNNHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        sim = SurrogateSimulator(model=m, env=None, device="cpu")
        x = np.random.randn(100).astype(np.float32)
        pred = sim.predict(x)
        assert pred.shape == (100,)
        assert not np.isnan(pred).any()

    def test_surrogate_simulator_with_unet(self):
        m = UNetHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        sim = SurrogateSimulator(model=m, env=None, device="cpu")
        x = np.random.randn(100).astype(np.float32)
        pred = sim.predict(x)
        assert pred.shape == (100,)
        assert not np.isnan(pred).any()

    def test_surrogate_simulator_with_residual_mlp(self):
        m = ResidualMLP(in_dim=100, out_dim=50, hidden_dims=(64, 128))
        sim = SurrogateSimulator(model=m, env=None, device="cpu")
        x = np.random.randn(100).astype(np.float32)
        pred = sim.predict(x)
        assert pred.shape == (50,)
        assert not np.isnan(pred).any()

    def test_save_load_roundtrip_cnn(self):
        m = CNNHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
        sim = SurrogateSimulator(model=m, env=None, device="cpu")
        x = np.random.randn(100).astype(np.float32)
        pred_before = sim.predict(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cnn_model.pt"
            sim.save(path)

            m2 = CNNHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10)
            sim2 = SurrogateSimulator(model=m2, env=None, device="cpu")
            sim2.load(path)

            pred_after = sim2.predict(x)

        assert pred_before.shape == pred_after.shape
        assert np.allclose(pred_before, pred_after, atol=1e-5)


class TestSpatialParamCountLargeGrid:
    """R6.1 acceptance: spatial models must be smaller than MLP at 100x100."""

    def test_cnn_params_less_than_mlp_100x100(self):
        from flopy_surrogate.models.mlp import MLPHeadPredictor
        from flopy_surrogate.models.spatial import CNNHeadPredictor

        mlp = MLPHeadPredictor(in_dim=10000, out_dim=10000, hidden_dims=(256, 512, 1024))
        cnn = CNNHeadPredictor(in_dim=10000, out_dim=10000, nrow=100, ncol=100)
        mlp_params = sum(p.numel() for p in mlp.parameters())
        cnn_params = sum(p.numel() for p in cnn.parameters())
        assert cnn_params < mlp_params, f"CNN {cnn_params:,} >= MLP {mlp_params:,}"

    def test_unet_params_less_than_mlp_100x100(self):
        from flopy_surrogate.models.mlp import MLPHeadPredictor
        from flopy_surrogate.models.spatial import UNetHeadPredictor

        mlp = MLPHeadPredictor(in_dim=10000, out_dim=10000, hidden_dims=(256, 512, 1024))
        unet = UNetHeadPredictor(in_dim=10000, out_dim=10000, nrow=100, ncol=100)
        mlp_params = sum(p.numel() for p in mlp.parameters())
        unet_params = sum(p.numel() for p in unet.parameters())
        assert unet_params < mlp_params, f"UNet {unet_params:,} >= MLP {mlp_params:,}"
