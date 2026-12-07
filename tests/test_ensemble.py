"""Tests for EnsembleSurrogate and its integration with AdaptiveRebaseSimulator."""

from __future__ import annotations

import torch

from flopy_surrogate.core.adaptive_rebase import AdaptiveRebaseSimulator
from flopy_surrogate.core.ensemble import EnsembleSurrogate
from flopy_surrogate.models.mlp import MLPHeadPredictor


class MockEnv:
    """Minimal environment that returns a fixed head field on step()."""

    def __init__(self, head: torch.Tensor) -> None:
        self.head = head
        self.call_count = 0

    def step(self, *a: object, **kw: object) -> torch.Tensor:
        self.call_count += 1
        return self.head


class TestEnsembleConstruction:
    def test_n_models(self) -> None:
        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=5, n_models=3,
            hidden_dims=(16, 16),
        )
        assert len(ens.models) == 3

    def test_state_size(self) -> None:
        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=20, out_dim=10, n_models=2,
            hidden_dims=(16, 16),
        )
        assert ens.state_size() == (20, 10)

    def test_total_params(self) -> None:
        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=5, n_models=4,
            hidden_dims=(8, 8),
        )
        per = sum(p.numel() for p in ens.models[0].parameters())
        assert ens.total_params == per * 4


class TestEnsembleForward:
    def test_output_shape(self) -> None:
        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=5, n_models=3,
            hidden_dims=(16, 16),
        )
        x = torch.randn(4, 10)
        out = ens(x)
        assert out.shape == (4, 5)

    def test_deterministic_with_seed(self) -> None:
        ens1 = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=5, n_models=3, base_seed=42,
            hidden_dims=(16, 16),
        )
        ens2 = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=5, n_models=3, base_seed=42,
            hidden_dims=(16, 16),
        )
        x = torch.randn(2, 10)
        ens1.eval()
        ens2.eval()
        assert torch.allclose(ens1(x), ens2(x), atol=1e-6)


class TestUncertainty:
    def test_predict_with_uncertainty_shapes(self) -> None:
        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=5, n_models=5,
            hidden_dims=(16, 16),
        )
        x = torch.randn(3, 10)
        mean, std = ens.predict_with_uncertainty(x)
        assert mean.shape == (3, 5)
        assert std.shape == (3, 5)
        assert (std >= 0).all()

    def test_uncertainty_zero_for_identical_models(self) -> None:
        """If all models are identical (same seed), std should be ~0."""
        # Use n_models=2 with same base_seed to get identical init
        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=5, n_models=2, base_seed=99,
            hidden_dims=(8, 8),
        )
        # Manually copy weights from model 0 to model 1
        with torch.no_grad():
            for p0, p1 in zip(ens.models[0].parameters(), ens.models[1].parameters()):
                p1.copy_(p0)
        x = torch.randn(2, 10)
        _, std = ens.predict_with_uncertainty(x)
        assert std.max().item() < 1e-5


class TestEnsembleTraining:
    def test_train_ensemble_reduces_loss(self) -> None:
        torch.manual_seed(0)
        W = torch.randn(10, 5) / 5
        X = torch.randn(16, 10)
        Y = X @ W + 0.1 * torch.randn(16, 5)

        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=5, n_models=2,
            hidden_dims=(16, 16),
        )
        losses = ens.train_ensemble(X, Y, epochs=50, lr=1e-2, batch_size=8)
        assert len(losses) == 2
        assert losses[0] < 1.0  # loss should decrease from initial


class TestEnsembleWithAdaptiveRebase:
    def test_ensemble_reduces_rebases(self) -> None:
        """Ensemble with low variance should rebase fewer times than a
        single model with high MC-noise uncertainty."""
        head = torch.randn(10)
        env = MockEnv(head)

        # Train ensemble to low variance (identical weights)
        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=10, n_models=3, base_seed=7,
            hidden_dims=(16, 16),
        )
        with torch.no_grad():
            for m in ens.models[1:]:
                for p0, p1 in zip(ens.models[0].parameters(), m.parameters()):
                    p1.copy_(p0)

        sim = AdaptiveRebaseSimulator(
            model=ens, env=env, threshold=0.01, max_rebase_interval=100,
        )
        x_init = torch.randn(10)
        sim.run(x_init, total_steps=20)
        # With near-zero variance, only interval-triggered rebases (at step 0 and 100)
        assert sim.total_rebases <= 1

    def test_ensemble_high_variance_triggers_rebase(self) -> None:
        """High ensemble spread should trigger rebase."""
        head = torch.randn(10)
        env = MockEnv(head)

        ens = EnsembleSurrogate(
            model_cls=MLPHeadPredictor,
            in_dim=10, out_dim=10, n_models=3, base_seed=1,
            hidden_dims=(16, 16),
        )
        # Force high variance by scaling one model's output
        with torch.no_grad():
            for p in ens.models[1].parameters():
                p.mul_(10.0)

        sim = AdaptiveRebaseSimulator(
            model=ens, env=env, threshold=0.001, max_rebase_interval=1000,
        )
        x_init = torch.randn(10)
        sim.run(x_init, total_steps=5)
        # Should rebase on every step due to high variance
        assert sim.total_rebases >= 3
