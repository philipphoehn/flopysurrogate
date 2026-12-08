"""Tests for multi-period transient simulation."""

from __future__ import annotations

import numpy as np
import torch

from flopy_surrogate.core.surrogate import SurrogateSimulator
from flopy_surrogate.models import MLPHeadPredictor


class MockEnv:
    """Mock environment that records period-aware step calls."""

    def __init__(self, n_periods: int = 3) -> None:
        self.n_periods = n_periods
        self.step_calls: list[int] = []

    def step(self, n: int = 1) -> np.ndarray:
        self.step_calls.append(n)
        return np.zeros(10, dtype=np.float32)


class MockEnvNoPeriods:
    """Environment that does NOT support period-aware stepping."""

    def __init__(self) -> None:
        self.step_calls: list[int] = []

    def step(self, n: int = 1) -> np.ndarray:
        self.step_calls.append(n)
        return np.zeros(10, dtype=np.float32)


def test_multi_period_cycles_through_periods() -> None:
    """Run through 3 stress periods and assert correct step calls."""
    torch.manual_seed(0)
    dim = 10
    model = MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=[16])
    env = MockEnv(n_periods=3)
    sim = SurrogateSimulator(model=model, env=env, rebase_every=1)

    x_init = np.random.randn(dim).astype(np.float32)
    periods = [0, 1, 2]
    trajectory = sim.run(x_init, total_steps=3, periods=periods)

    assert len(trajectory) == 4
    assert env.step_calls == [0, 1, 2],             "expected [0,1,2], got " + str(env.step_calls)


def test_multi_period_fallback_on_unsupported_env() -> None:
    """If env.step raises for period, fall back gracefully."""
    torch.manual_seed(0)
    dim = 10
    model = MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=[16])
    env = MockEnvNoPeriods()
    sim = SurrogateSimulator(model=model, env=env, rebase_every=1)

    x_init = np.random.randn(dim).astype(np.float32)
    trajectory = sim.run(x_init, total_steps=2, periods=[0, 1])
    assert len(trajectory) == 3
