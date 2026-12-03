"""Full-coverage tests for flopy_surrogate – targets 100%."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

# ---- imports to cover __init__ files ----
import flopy_surrogate.env  # noqa: F401
import flopy_surrogate.utils  # noqa: F401

from flopy_surrogate import (
    BaseSurrogateModel,
    MLPHeadPredictor,
    SurrogateDataset,
    SurrogateSimulator,
)
from flopy_surrogate.env.flopy_env import FloPyGroundwaterEnv
from flopy_surrogate.models.base import BaseSurrogateModel as BS
from flopy_surrogate.models.mlp import MLPHeadPredictor as MLP
from flopy_surrogate.train.trainer import Trainer
from flopy_surrogate.utils.plotting import plot_head_comparison


# ================================================================== #
# models/base.py – forward must raise NotImplementedError
# ================================================================== #
class TestBaseSurrogateModel:
    def test_forward_raises(self):
        b = BS(in_dim=3, out_dim=5)
        with pytest.raises(NotImplementedError):
            b(torch.randn(1, 3))

    def test_state_size(self):
        b = BS(in_dim=7, out_dim=9)
        assert b.state_size() == (7, 9)
        assert b.in_dim == 7
        assert b.out_dim == 9


# ================================================================== #
# models/mlp.py – all activations + unknown raises ValueError
# ================================================================== #
class TestMLPActivations:
    @pytest.mark.parametrize("act", ["relu", "gelu", "tanh", "sigmoid", "leaky_relu", "elu"])
    def test_supported_activations(self, act):
        m = MLP(in_dim=4, out_dim=10, hidden_dims=(16,), activation=act)
        y = m(torch.randn(2, 4))
        assert y.shape == (2, 10)

    def test_unknown_activation(self):
        with pytest.raises(ValueError, match="Unknown activation"):
            MLP(in_dim=2, out_dim=2, hidden_dims=(8,), activation="bogus")


# ================================================================== #
# env/flopy_env.py – use mock flopy model objects
# ================================================================== #
class MockQ:
    def __init__(self):
        self.array = np.zeros((1, 1, 1), dtype=np.float32)


class MockWel:
    def __init__(self):
        self.q = MockQ()


class MockDis:
    def __init__(self):
        self.horizontalhydraulicconductivity = np.array([1e-3], dtype=np.float32)


class MockHead:
    def __init__(self, shape=(1, 4, 4)):
        self._shape = shape
        self._arr = np.ones(shape, dtype=np.float32) * 2.0

    @property
    def array(self):
        return self._arr

    @array.setter
    def array(self, v):
        self._arr = np.asarray(v, dtype=np.float32).reshape(self._shape)

    @property
    def shape(self):
        return self._shape

    def copy(self):
        return self._arr.copy()


class MockModel:
    def __init__(self, nrow=4, ncol=4, nlay=1):
        self.head = MockHead((nlay, nrow, ncol))
        self.nrow = nrow
        self.ncol = ncol
        self.nlay = nlay
        self.wel = [MockWel()]
        self.dis = MockDis()
        self._solved = 0

    def solve(self, silent=True):
        self._solved += 1
        self.head._arr[:] += 0.01

    def reset(self):
        self.head._arr[:] = 2.0
        self._solved = 0


class TestFloPyGroundwaterEnv:
    def setup_method(self):
        self.mock = MockModel()
        self.env = FloPyGroundwaterEnv(model=self.mock, nsteps_per_rebase=2)

    def test_get_state(self):
        s = self.env.get_state()
        assert s.shape == (16,)
        assert s.dtype == np.float32

    def test_set_state(self):
        new = np.arange(16, dtype=np.float32) * 0.1
        self.env.set_state(new)
        assert np.allclose(self.env.get_state(), new)

    def test_step_default(self):
        s0 = self.env.get_state().copy()
        s1 = self.env.step()
        assert not np.allclose(s0, s1)

    def test_step_n(self):
        self.env.step(n=3)
        assert self.mock._solved == 3

    def test_reset(self):
        self.env.step(n=2)
        s = self.env.reset()
        # mock.solve() adds 0.01 after reset, so expected is 2.01
        assert np.allclose(s, 2.01)

    def test_generate_dataset(self):
        X, Y = self.env.generate_dataset(
            param_ranges={"Q_well": (-5.0, -0.5)},
            n_samples=5,
            seed=42,
        )
        assert X.shape == (5, 1)
        assert Y.shape == (5, 16)

    def test_apply_params_q(self):
        self.env._apply_params({"Q_well": -3.0})
        assert self.mock.wel[0].q.array[0, 0, 0] == -3.0

    def test_apply_params_k(self):
        self.env._apply_params({"K": 2e-3})
        assert self.mock.dis.horizontalhydraulicconductivity[0] == 2e-3

    def test_apply_params_unknown_key(self):
        self.env._apply_params({"foo": 1.0})

    def test_apply_params_bad_q(self, caplog):
        self.mock.wel[0].q = None
        with caplog.at_level(logging.WARNING):
            self.env._apply_params({"Q_well": -3.0})
        assert "Could not set pumping rate" in caplog.text

    def test_apply_params_bad_k(self, caplog):
        self.mock.dis.horizontalhydraulicconductivity = None
        with caplog.at_level(logging.WARNING):
            self.env._apply_params({"K": 2e-3})
        assert "Could not set K" in caplog.text


# ================================================================== #
# train/trainer.py – validation, early stopping, save, custom loss
# ================================================================== #
class TestTrainerExtended:
    def test_with_validation(self):
        m = MLP(in_dim=4, out_dim=10, hidden_dims=(16,))
        X = np.random.randn(32, 4).astype(np.float32)
        Y = np.random.randn(32, 10).astype(np.float32)
        Xv = np.random.randn(8, 4).astype(np.float32)
        Yv = np.random.randn(8, 10).astype(np.float32)
        ds = SurrogateDataset(X, Y)
        dsv = SurrogateDataset(Xv, Yv)
        tr = Trainer(model=m, train_ds=ds, val_ds=dsv, device=torch.device("cpu"), patience=10)
        hist = tr.fit(epochs=5, batch_size=8)
        assert len(hist["train_loss"]) == 5
        assert len(hist["val_loss"]) == 5

    def test_early_stopping(self):
        m = MLP(in_dim=2, out_dim=5, hidden_dims=(8,))
        X = np.random.randn(16, 2).astype(np.float32)
        Y = np.random.randn(16, 5).astype(np.float32)
        Xv = np.random.randn(4, 2).astype(np.float32)
        Yv = np.random.randn(4, 5).astype(np.float32)
        ds = SurrogateDataset(X, Y)
        dsv = SurrogateDataset(Xv, Yv)
        tr = Trainer(model=m, train_ds=ds, val_ds=dsv, device=torch.device("cpu"), patience=2)
        hist = tr.fit(epochs=50, batch_size=4)
        assert len(hist["train_loss"]) < 50

    def test_save_path(self, tmp_path):
        m = MLP(in_dim=2, out_dim=5, hidden_dims=(8,))
        X = np.random.randn(16, 2).astype(np.float32)
        Y = np.random.randn(16, 5).astype(np.float32)
        Xv = np.random.randn(4, 2).astype(np.float32)
        Yv = np.random.randn(4, 5).astype(np.float32)
        ds = SurrogateDataset(X, Y)
        dsv = SurrogateDataset(Xv, Yv)
        tr = Trainer(model=m, train_ds=ds, val_ds=dsv, device=torch.device("cpu"), patience=20)
        sp = tmp_path / "best.pt"
        hist = tr.fit(epochs=3, batch_size=8, save_path=sp)
        assert sp.exists()

    def test_custom_loss(self):
        m = MLP(in_dim=2, out_dim=5, hidden_dims=(8,))
        X = np.random.randn(16, 2).astype(np.float32)
        Y = np.random.randn(16, 5).astype(np.float32)
        ds = SurrogateDataset(X, Y)
        tr = Trainer(model=m, train_ds=ds, device=torch.device("cpu"),
                     loss_fn=torch.nn.L1Loss())
        hist = tr.fit(epochs=1, batch_size=8)
        assert len(hist["train_loss"]) == 1


# ================================================================== #
# utils/plotting.py
# ================================================================== #
class TestPlotting:
    def test_plot_head_comparison(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        hs = np.random.randn(16).astype(np.float32)
        ht = np.random.randn(16).astype(np.float32)
        fig = plot_head_comparison(
            heads_surrogate=hs,
            heads_truth=ht,
            nrow=4,
            ncol=4,
            title="Test",
        )
        assert fig is not None
        plt.close(fig)

    def test_plot_save(self, tmp_path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        hs = np.random.randn(16).astype(np.float32)
        ht = np.random.randn(16).astype(np.float32)
        sp = tmp_path / "out.png"
        fig = plot_head_comparison(
            heads_surrogate=hs,
            heads_truth=ht,
            nrow=4,
            ncol=4,
            save_path=str(sp),
        )
        assert sp.exists()
        plt.close(fig)


# ================================================================== #
# core/surrogate.py – param_schedule, rebase, predict, save/load
# ================================================================== #
class MockEnv:
    """Mock environment that counts step calls."""

    def __init__(self, state_size=10):
        self._state = np.ones(state_size, dtype=np.float32)
        self.step_count = 0

    def step(self, n=None):
        self.step_count += 1
        self._state += 0.01
        return self._state.copy()


class TestSurrogateRebase:
    def test_run_with_rebase(self):
        """Surrogate k steps then 1 MODFLOW step to reground."""
        m = MLP(in_dim=10, out_dim=10, hidden_dims=(16,))
        env = MockEnv(state_size=10)
        sim = SurrogateSimulator(model=m, env=env, rebase_every=5, device="cpu")
        x0 = np.random.randn(10).astype(np.float32)
        traj = sim.run(x0, total_steps=15)
        assert len(traj) == 16
        # rebases at steps 5, 10, 15 -> 3 env.step calls
        assert env.step_count == 3

    def test_run_with_param_schedule(self):
        """param_schedule concatenation path: state(10)+params(2)=12 input, state(10) output."""
        m = MLP(in_dim=12, out_dim=10, hidden_dims=(16,))
        sim = SurrogateSimulator(model=m, env=None, device="cpu")
        x0 = np.random.randn(10).astype(np.float32)
        schedule = [np.array([1.0, 2.0], dtype=np.float32) for _ in range(3)]
        traj = sim.run(x0, total_steps=3, param_schedule=schedule)
        assert len(traj) == 4

    def test_predict_1d(self):
        m = MLP(in_dim=4, out_dim=8, hidden_dims=(16,))
        sim = SurrogateSimulator(model=m, device="cpu")
        x = np.random.randn(4).astype(np.float32)
        y = sim.predict(x)
        assert y.shape == (8,)

    def test_predict_2d_input(self):
        m = MLP(in_dim=4, out_dim=8, hidden_dims=(16,))
        sim = SurrogateSimulator(model=m, device="cpu")
        x = np.random.randn(1, 4).astype(np.float32)
        y = sim.predict(x)
        assert y.shape == (8,)

    def test_save_load_roundtrip(self, tmp_path):
        m = MLP(in_dim=4, out_dim=8, hidden_dims=(16,))
        sim = SurrogateSimulator(model=m, rebase_every=7, device="cpu")
        p = tmp_path / "m.pt"
        sim.save(p)

        m2 = MLP(in_dim=4, out_dim=8, hidden_dims=(16,))
        sim2 = SurrogateSimulator(model=m2, device="cpu")
        sim2.load(p)
        assert sim2.rebase_every == 7
        assert sim2._trained is True

    def test_train_with_save(self, tmp_path):
        m = MLP(in_dim=4, out_dim=10, hidden_dims=(16,))
        sim = SurrogateSimulator(model=m, device="cpu")
        X = np.random.randn(32, 4).astype(np.float32)
        Y = np.random.randn(32, 10).astype(np.float32)
        Xv = np.random.randn(8, 4).astype(np.float32)
        Yv = np.random.randn(8, 10).astype(np.float32)
        sp = tmp_path / "best.pt"
        hist = sim.train(X, Y, X_val=Xv, Y_val=Yv, epochs=3, batch_size=8, patience=10, save_path=str(sp))
        assert len(hist["train_loss"]) == 3
        assert sp.exists()

    def test_train_with_val(self):
        m = MLP(in_dim=4, out_dim=10, hidden_dims=(16,))
        sim = SurrogateSimulator(model=m, device="cpu")
        X = np.random.randn(32, 4).astype(np.float32)
        Y = np.random.randn(32, 10).astype(np.float32)
        Xv = np.random.randn(8, 4).astype(np.float32)
        Yv = np.random.randn(8, 10).astype(np.float32)
        hist = sim.train(X, Y, X_val=Xv, Y_val=Yv, epochs=2, batch_size=8)
        assert "val_loss" in hist
        assert len(hist["val_loss"]) == 2

    def test_default_device(self):
        """device=None should default to cpu or cuda."""
        m = MLP(in_dim=2, out_dim=4, hidden_dims=(8,))
        sim = SurrogateSimulator(model=m, device=None)
        assert sim.device in (torch.device("cpu"), torch.device("cuda"))


class TestSurrogateDatasetEdge:
    def test_empty(self):
        X = np.empty((0, 3), dtype=np.float32)
        Y = np.empty((0, 10), dtype=np.float32)
        ds = SurrogateDataset(X, Y)
        assert len(ds) == 0

    def test_types(self):
        X = np.random.randn(5, 3).astype(np.float32)
        Y = np.random.randn(5, 10).astype(np.float32)
        ds = SurrogateDataset(X, Y)
        xi, yi = ds[2]
        assert isinstance(xi, torch.Tensor)
        assert isinstance(yi, torch.Tensor)
