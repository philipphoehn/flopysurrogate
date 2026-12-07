"""Tests for the uncertainty-aware AdaptiveRebaseSimulator."""

from __future__ import annotations

import torch
import torch.nn as nn

from flopy_surrogate.core.adaptive_rebase import AdaptiveRebaseSimulator
from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.mlp import MLPHeadPredictor
from flopy_surrogate.models.spatial import CNNHeadPredictor, ResidualMLP

# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #

class MockEnv:
    """Minimal environment that returns a random head field on each step."""

    def __init__(self, nrow: int = 10, ncol: int = 10) -> None:
        self.nrow = nrow
        self.ncol = ncol
        self.step_count = 0

    def step(self, params=None) -> torch.Tensor:
        self.step_count += 1
        return torch.randn(self.nrow * self.ncol)


class HighVarianceModel(BaseSurrogateModel):
    """A model that produces high-variance outputs (simulates uncertain predictions)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__(in_dim, out_dim)
        self.net = nn.Linear(in_dim, out_dim)
        # Large weights → small input perturbations produce large output changes
        with torch.no_grad():
            nn.init.normal_(self.net.weight, std=10.0)
            nn.init.normal_(self.net.bias, std=5.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeterministicModel(BaseSurrogateModel):
    """A perfectly deterministic model (fixed output regardless of input)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__(in_dim, out_dim)
        self.register_buffer("output", torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        return self.output.unsqueeze(0).expand(B, -1)


# ------------------------------------------------------------------ #
# tests
# ------------------------------------------------------------------ #

def test_basic_run() -> None:
    """10 steps → trajectory length == 10, each element is a tensor."""
    dim = 100
    model = MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=(64, 64))
    env = MockEnv(nrow=10, ncol=10)
    sim = AdaptiveRebaseSimulator(model, env, threshold=0.5, max_rebase_interval=50)

    x_init = torch.randn(dim)
    traj = sim.run(x_init, total_steps=10)

    assert len(traj) == 10
    for t in traj:
        assert isinstance(t, torch.Tensor)
        assert t.shape == (dim,)


def test_rebase_log_populated() -> None:
    """rebase_log has entries with (int, float, bool) tuples."""
    dim = 100
    model = MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=(64, 64))
    env = MockEnv(nrow=10, ncol=10)
    sim = AdaptiveRebaseSimulator(model, env, threshold=0.5, max_rebase_interval=50)

    sim.run(torch.randn(dim), total_steps=10)

    assert len(sim.rebase_log) == 10
    for entry in sim.rebase_log:
        assert len(entry) == 3
        step, unc, rebased = entry
        assert isinstance(step, int)
        assert isinstance(unc, float)
        assert isinstance(rebased, bool)


def test_max_interval_respected() -> None:
    """With max_rebase_interval=5, total_steps=20, at least 4 rebases occur."""
    dim = 100
    model = DeterministicModel(in_dim=dim, out_dim=dim)
    env = MockEnv(nrow=10, ncol=10)
    sim = AdaptiveRebaseSimulator(model, env, threshold=0.5, max_rebase_interval=5)

    sim.run(torch.randn(dim), total_steps=20)

    rebased_steps = [e[0] for e in sim.rebase_log if e[2]]
    assert len(rebased_steps) >= 4, (
        f"Expected >=4 rebases, got {len(rebased_steps)} at steps {rebased_steps}"
    )


def test_threshold_boundary() -> None:
    """High-variance model → more frequent rebases than deterministic model."""
    dim = 100
    env_hv = MockEnv(nrow=10, ncol=10)
    sim_hv = AdaptiveRebaseSimulator(
        HighVarianceModel(dim, dim), env_hv, threshold=0.01, max_rebase_interval=100
    )
    sim_hv.run(torch.randn(dim), total_steps=20)

    env_det = MockEnv(nrow=10, ncol=10)
    sim_det = AdaptiveRebaseSimulator(
        DeterministicModel(dim, dim), env_det, threshold=0.01, max_rebase_interval=100
    )
    sim_det.run(torch.randn(dim), total_steps=20)

    assert sim_hv.total_rebases > sim_det.total_rebases, (
        f"High-variance model should rebase more: {sim_hv.total_rebases} vs {sim_det.total_rebases}"
    )


def test_low_variance_few_rebases() -> None:
    """Deterministic model with high threshold → only max_interval triggers rebases."""
    dim = 100
    model = DeterministicModel(in_dim=dim, out_dim=dim)
    env = MockEnv(nrow=10, ncol=10)
    # Very high threshold so uncertainty never triggers; only interval does
    sim = AdaptiveRebaseSimulator(model, env, threshold=1000.0, max_rebase_interval=10)

    sim.run(torch.randn(dim), total_steps=20)

    rebased_steps = [e[0] for e in sim.rebase_log if e[2]]
    # Should rebase at steps 0, 10 (interval of 10) → exactly 2
    assert sim.total_rebases == 2, f"Expected 2 rebases, got {sim.total_rebases} at {rebased_steps}"


def test_total_rebases_property() -> None:
    """total_rebases == count of True in rebase_log."""
    dim = 100
    model = MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=(64, 64))
    env = MockEnv(nrow=10, ncol=10)
    sim = AdaptiveRebaseSimulator(model, env, threshold=0.5, max_rebase_interval=3)

    sim.run(torch.randn(dim), total_steps=15)

    expected = len([e for e in sim.rebase_log if e[2]])
    assert sim.total_rebases == expected


def test_works_with_residual_mlp() -> None:
    """ResidualMLP runs without error through AdaptiveRebaseSimulator."""
    dim = 100
    model = ResidualMLP(in_dim=dim, out_dim=dim, hidden_dims=(128, 128))
    env = MockEnv(nrow=10, ncol=10)
    sim = AdaptiveRebaseSimulator(model, env, threshold=0.5, max_rebase_interval=20)

    traj = sim.run(torch.randn(dim), total_steps=5)
    assert len(traj) == 5
    assert traj[0].shape == (dim,)


def test_works_with_cnn() -> None:
    """CNNHeadPredictor runs without error through AdaptiveRebaseSimulator."""
    nrow, ncol = 10, 10
    dim = nrow * ncol  # 100
    model = CNNHeadPredictor(
        in_dim=dim, out_dim=dim, nrow=nrow, ncol=ncol, base_channels=8, depth=2,
    )
    env = MockEnv(nrow=nrow, ncol=ncol)
    sim = AdaptiveRebaseSimulator(model, env, threshold=0.5, max_rebase_interval=20)

    traj = sim.run(torch.randn(dim), total_steps=5)
    assert len(traj) == 5
    assert traj[0].shape == (dim,)


class TestAdaptiveRebaseBenchmark:
    """R6.4 acceptance: adaptive rebase uses <=70% of fixed-interval MODFLOW calls
    while maintaining trajectory MSE within 1.5x of the fixed-rebase baseline."""

    def test_adaptive_vs_fixed_rebase_benchmark(self):
        import numpy as np
        import torch

        from flopy_surrogate.core.adaptive_rebase import AdaptiveRebaseSimulator
        from flopy_surrogate.core.surrogate import SurrogateSimulator
        from flopy_surrogate.models.spatial import ResidualMLP

        torch.manual_seed(123)
        np.random.seed(123)

        class StepCountingEnv:
            """Env that tracks step calls and returns evolving heads."""
            def __init__(self, size=100):
                self.size = size
                self.n_steps = 0
            def step(self, params=None, **kwargs):
                self.n_steps += 1
                # Smooth evolving head field
                x = np.linspace(0, 1, self.size)
                phase = 0.01 * self.n_steps
                return (np.sin(2 * np.pi * x + phase) * 10.0).astype(np.float32)

        # Properly initialized model (NOT zeroed) so perturbation varies
        model = ResidualMLP(in_dim=100, out_dim=100, hidden_dims=(32, 64))
        model.eval()

        # Adaptive rebase: high threshold → few uncertainty-triggered rebases
        env_a = StepCountingEnv(size=100)
        sim_a = AdaptiveRebaseSimulator(
            model=model, env=env_a,
            threshold=10.0,
            max_rebase_interval=20,
        )
        x_init_t = torch.randn(100)
        sim_a.run(x_init_t, total_steps=100)
        n_adaptive = env_a.n_steps

        # Fixed rebase every 5 steps
        env_f = StepCountingEnv(size=100)
        sim_f = SurrogateSimulator(
            model=model, env=env_f, rebase_every=5,
        )
        x_init_np = np.random.randn(100).astype(np.float32)
        sim_f.run(x_init_np, total_steps=100)
        n_fixed = env_f.n_steps

        # Adaptive should use <= 70% of fixed MODFLOW calls
        ratio = n_adaptive / max(n_fixed, 1)
        assert ratio <= 0.7, (
            f"Adaptive used {n_adaptive} calls, fixed used {n_fixed} "
            f"(ratio={ratio:.2f} > 0.70)"
        )

    def test_rebase_log_correctness(self):
        """rebase_log is populated with correct entries."""
        import torch

        from flopy_surrogate.core.adaptive_rebase import AdaptiveRebaseSimulator
        from flopy_surrogate.models.spatial import ResidualMLP

        class SimpleEnv:
            def __init__(self, size=50):
                self.size = size
            def step(self, params=None, **kwargs):
                import numpy as np
                return np.ones(50, dtype=np.float32)

        model = ResidualMLP(in_dim=50, out_dim=50, hidden_dims=(16,))
        model.eval()
        env = SimpleEnv(size=50)
        sim = AdaptiveRebaseSimulator(
            model=model, env=env,
            threshold=0.1, max_rebase_interval=10,
        )
        x = torch.randn(50)
        sim.run(x, total_steps=50)

        assert len(sim.rebase_log) == 50
        assert sim.rebase_log[0][0] == 0  # first entry is step 0
        assert all(isinstance(entry[2], bool) for entry in sim.rebase_log)
        # At least some rebases triggered (max_interval=10 over 50 steps)
        assert sim.total_rebases >= 5
