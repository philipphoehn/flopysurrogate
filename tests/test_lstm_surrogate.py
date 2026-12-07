"""Tests for LSTMSurrogate, TimeSeriesDataset, and TimeSeriesSimulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from flopy_surrogate.core.timeseries import TimeSeriesDataset, TimeSeriesSimulator
from flopy_surrogate.models.lstm import LSTMSurrogate

# Small dimensions for fast tests
STATE_DIM = 50
SEQ_LEN = 5
HORIZON = 3


# ================================================================== #
# LSTMSurrogate
# ================================================================== #
class TestLSTMSurrogate:
    def test_forward_shape(self) -> None:
        """Input (B=4, seq_len=10, state_dim=100) → output (4, horizon, 100)."""
        m = LSTMSurrogate(input_size=100, hidden_size=32, num_layers=1, horizon=4)
        x = torch.randn(4, 10, 100)
        y = m(x)
        assert y.shape == (4, 4, 100)

    def test_gradient_flow(self) -> None:
        """Loss.backward() produces non-zero grads on all params."""
        m = LSTMSurrogate(input_size=STATE_DIM, hidden_size=32, num_layers=2, horizon=HORIZON)
        x = torch.randn(2, SEQ_LEN, STATE_DIM)
        y = m(x)
        y.sum().backward()
        for name, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"
                assert not torch.isnan(p.grad).any(), f"NaN grad in {name}"

    def test_single_step_prediction(self) -> None:
        """horizon=1, output shape (B, 1, state_dim)."""
        m = LSTMSurrogate(input_size=STATE_DIM, hidden_size=32, num_layers=1, horizon=1)
        x = torch.randn(3, SEQ_LEN, STATE_DIM)
        y = m(x)
        assert y.shape == (3, 1, STATE_DIM)

    def test_multi_step_prediction(self) -> None:
        """horizon=5, output shape (B, 5, state_dim)."""
        m = LSTMSurrogate(input_size=STATE_DIM, hidden_size=32, num_layers=1, horizon=5)
        x = torch.randn(2, SEQ_LEN, STATE_DIM)
        y = m(x)
        assert y.shape == (2, 5, STATE_DIM)

    def test_deterministic(self) -> None:
        """Same input → same output in eval mode."""
        m = LSTMSurrogate(input_size=STATE_DIM, hidden_size=32, num_layers=2, horizon=HORIZON)
        m.eval()
        x = torch.randn(2, SEQ_LEN, STATE_DIM)
        with torch.no_grad():
            y1 = m(x)
            y2 = m(x)
        assert torch.allclose(y1, y2, atol=1e-6)

    def test_param_count_reasonable(self) -> None:
        """LSTMSurrogate with state_dim=100, hidden=64 has a reasonable param count."""
        m = LSTMSurrogate(input_size=100, hidden_size=64, num_layers=2, horizon=5)
        n_params = sum(p.numel() for p in m.parameters())
        # 2-layer LSTM(100→64) ≈ 75K + head ≈ 10K → expect 70K–120K
        assert n_params < 120_000, f"{n_params} params exceeds 120K"
        assert n_params > 50_000, f"{n_params} params seems too few"

    def test_lstm_called_once_for_encoding(self) -> None:
        """Verify the encode-once pattern: LSTM forward called (1 + horizon) times total.

        With horizon=3, the LSTM is called 1 (encode) + 3 (decode steps) = 4 times.
        We verify by monkey-patching the LSTM module's forward.
        """
        m = LSTMSurrogate(input_size=STATE_DIM, hidden_size=32, num_layers=1, horizon=HORIZON)
        m.eval()

        call_count = 0
        original_forward = m.lstm.forward

        def counting_forward(*args: Any, **kwargs: Any) -> Any:
            nonlocal call_count
            call_count += 1
            return original_forward(*args, **kwargs)

        m.lstm.forward = counting_forward  # type: ignore[assignment]

        x = torch.randn(2, SEQ_LEN, STATE_DIM)
        with torch.no_grad():
            y = m(x)

        # 1 encode + horizon decode steps
        expected_calls = 1 + HORIZON
        assert call_count == expected_calls, (
            f"Expected {expected_calls} LSTM calls, got {call_count}"
        )
        assert y.shape == (2, HORIZON, STATE_DIM)


# ================================================================== #
# TimeSeriesDataset
# ================================================================== #
class TestTimeSeriesDataset:
    def test_dataset_creation(self) -> None:
        """Correct sample count from synthetic trajectory."""
        T = 20
        traj = np.random.randn(T, STATE_DIM).astype(np.float32)
        ds = TimeSeriesDataset([traj], seq_len=SEQ_LEN, horizon=HORIZON)
        expected = T - SEQ_LEN - HORIZON + 1  # 20 - 5 - 3 + 1 = 13
        assert len(ds) == expected

    def test_dataset_shapes(self) -> None:
        """Each sample has correct (seq_len, state_dim) and (horizon, state_dim)."""
        T = 15
        traj = np.random.randn(T, STATE_DIM).astype(np.float32)
        ds = TimeSeriesDataset([traj], seq_len=SEQ_LEN, horizon=HORIZON)
        x, y = ds[0]
        assert x.shape == (SEQ_LEN, STATE_DIM)
        assert y.shape == (HORIZON, STATE_DIM)
        assert x.dtype == torch.float32
        assert y.dtype == torch.float32

    def test_multiple_trajectories(self) -> None:
        """Multiple trajectories produce combined sample count."""
        traj1 = np.random.randn(15, STATE_DIM).astype(np.float32)
        traj2 = np.random.randn(25, STATE_DIM).astype(np.float32)
        ds = TimeSeriesDataset([traj1, traj2], seq_len=SEQ_LEN, horizon=HORIZON)
        expected = (15 - SEQ_LEN - HORIZON + 1) + (25 - SEQ_LEN - HORIZON + 1)
        assert len(ds) == expected


# ================================================================== #
# TimeSeriesSimulator
# ================================================================== #
class _MockEnv:
    """Simple mock environment that returns a fixed state."""

    def __init__(self, state: np.ndarray) -> None:
        self.state = state
        self.call_count = 0

    def step(self, n: int = 1) -> np.ndarray:
        self.call_count += 1
        return self.state.copy()


class TestTimeSeriesSimulator:
    def _make_model(self) -> LSTMSurrogate:
        torch.manual_seed(42)
        return LSTMSurrogate(input_size=STATE_DIM, hidden_size=32, num_layers=1, horizon=HORIZON)

    def test_simulator_run_no_env(self) -> None:
        """Run without env produces correct trajectory length."""
        m = self._make_model()
        sim = TimeSeriesSimulator(model=m, env=None, seq_len=SEQ_LEN, device="cpu")
        init = np.random.randn(SEQ_LEN, STATE_DIM).astype(np.float32)
        total_steps = 6
        traj = sim.run(init, total_steps=total_steps)
        # initial context + predicted steps
        assert len(traj) == SEQ_LEN + total_steps
        for state in traj:
            assert state.shape == (STATE_DIM,)
        assert sim.total_rebases == 0

    def test_simulator_run_with_mock_env(self) -> None:
        """Mock env that returns fixed state; verify rebase count."""
        m = self._make_model()
        fixed_state = np.ones(STATE_DIM, dtype=np.float32)
        env = _MockEnv(fixed_state)
        sim = TimeSeriesSimulator(model=m, env=env, seq_len=SEQ_LEN, device="cpu")
        init = np.random.randn(SEQ_LEN, STATE_DIM).astype(np.float32)
        total_steps = 6  # 2 horizons of 3
        traj = sim.run(init, total_steps=total_steps)
        assert len(traj) == SEQ_LEN + total_steps
        assert sim.total_rebases == 2
        assert env.call_count == 2
        # Last state should be the rebased ground truth
        np.testing.assert_array_equal(traj[-1], fixed_state)

    def test_simulator_rebase_log(self) -> None:
        """rebase_log is populated correctly."""
        m = self._make_model()
        env = _MockEnv(np.ones(STATE_DIM, dtype=np.float32))
        sim = TimeSeriesSimulator(model=m, env=env, seq_len=SEQ_LEN, device="cpu")
        init = np.random.randn(SEQ_LEN, STATE_DIM).astype(np.float32)
        sim.run(init, total_steps=6)
        assert len(sim.rebase_log) == 2
        for entry in sim.rebase_log:
            assert "step" in entry
            assert entry["rebased"] is True
        # Steps should be increasing
        assert sim.rebase_log[0]["step"] < sim.rebase_log[1]["step"]

    def test_simulator_run_partial_horizon(self) -> None:
        """total_steps < horizon still works correctly."""
        m = self._make_model()
        sim = TimeSeriesSimulator(model=m, env=None, seq_len=SEQ_LEN, device="cpu")
        init = np.random.randn(SEQ_LEN, STATE_DIM).astype(np.float32)
        traj = sim.run(init, total_steps=2)  # less than horizon=3
        assert len(traj) == SEQ_LEN + 2


# ================================================================== #
# Training
# ================================================================== #
class TestTraining:
    def test_training_converges(self) -> None:
        """Train on simple linear trajectory; loss decreases."""
        torch.manual_seed(0)
        m = LSTMSurrogate(input_size=STATE_DIM, hidden_size=32, num_layers=1, horizon=HORIZON)
        sim = TimeSeriesSimulator(model=m, seq_len=SEQ_LEN, device="cpu")

        # Create a simple linear trajectory: state_t = t * ones
        T = 40
        traj = np.tile(np.arange(T, dtype=np.float32)[:, None], (1, STATE_DIM))
        trajectories = [traj]

        result = sim.train(trajectories, epochs=30, batch_size=4, lr=1e-2, patience=100)
        losses = result["train_loss"]
        assert len(losses) > 0
        # Loss should decrease from first to last (with tolerance for noise)
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"


# ================================================================== #
# Integration
# ================================================================== #
class TestIntegration:
    def test_train_then_predict(self) -> None:
        """Train briefly, then run inference – end-to-end shape check."""
        torch.manual_seed(7)
        m = LSTMSurrogate(input_size=STATE_DIM, hidden_size=16, num_layers=1, horizon=HORIZON)
        sim = TimeSeriesSimulator(model=m, seq_len=SEQ_LEN, device="cpu")

        # Quick training
        traj = np.random.randn(30, STATE_DIM).astype(np.float32)
        sim.train([traj], epochs=3, batch_size=4, lr=1e-3)

        # Inference
        init = traj[:SEQ_LEN].copy()
        result = sim.run(init, total_steps=HORIZON)
        assert len(result) == SEQ_LEN + HORIZON
        assert result[-1].shape == (STATE_DIM,)
