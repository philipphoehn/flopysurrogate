"""Full-coverage tests for flopy_surrogate – targets 100%."""

from __future__ import annotations

import io
import logging
import pathlib
import shutil
import tempfile

import numpy as np
import pytest
import torch

# ---- imports to cover __init__ files ----
import flopy_surrogate.env  # noqa: F401
import flopy_surrogate.utils  # noqa: F401
from flopy_surrogate import (
    SurrogateDataset,
    SurrogateSimulator,
)
from flopy_surrogate.env.flopy_env import FloPyGroundwaterEnv
from flopy_surrogate.models.base import BaseSurrogateModel as BS
from flopy_surrogate.models.mlp import MLPHeadPredictor as MLP
from flopy_surrogate.models.mlp import MLPHeadPredictor as concrete_model
from flopy_surrogate.train.trainer import Trainer
from flopy_surrogate.utils.plotting import plot_head_comparison
from flopy_surrogate.utils.seeding import set_global_seed


# ================================================================== #
# models/base.py – forward must raise NotImplementedError
# ================================================================== #
class TestBaseSurrogateModel:
    def test_forward_raises(self):
        # BaseSurrogateModel is ABC, cannot instantiate directly
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            BS(in_dim=3, out_dim=5)

    def test_state_size(self):
        b = concrete_model(in_dim=7, out_dim=9)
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
class MockOc:
    def __init__(self):
        self.stress_period_data = None


class MockLpf:
    def __init__(self):
        self.hk = np.array([1e-3], dtype=np.float32)


class MockWel:
    """WEL package stand-in: flopy exposes ``stress_period_data`` as a settable attr."""

    def __init__(self):
        self.stress_period_data = None


class MockDis:
    """Structured DIS stand-in: flopy exposes grid shape as plain attributes."""

    def __init__(self, nlay=1, nrow=4, ncol=4, nper=1):
        self.nlay = nlay
        self.nrow = nrow
        self.ncol = ncol
        self.nper = nper
        self.horizontalhydraulicconductivity = np.array([1e-3], dtype=np.float32)


class FakeHeadFile:
    """Test double for :class:`flopy.utils.HeadFile`.

    ``flopy_env`` imports the reader lazily (``from flopy.utils import HeadFile``
    inside the functions that read output), so replacing the module attribute is a
    sufficient seam: the environment's real write/run/read/clamp path is exercised
    while heads stay deterministic -- no ``mf2005`` binary exists in the test image.
    """

    def __init__(self, filename, **kwargs):
        raw = pathlib.Path(str(filename)).read_bytes()
        with np.load(io.BytesIO(raw)) as data:
            self._heads = np.asarray(data["heads"], dtype=np.float32)
            self._totim = np.asarray(data["totim"], dtype=np.float64)

    def get_times(self):
        return [float(t) for t in self._totim]

    def get_data(self, kstpkper=None, totim=None):
        if kstpkper is not None:
            return self._heads[int(kstpkper[1])][np.newaxis, ...]
        if totim is not None:
            idx = int(np.argmin(np.abs(self._totim - float(totim))))
            return self._heads[idx][np.newaxis, ...]
        return self._heads


_TMP_DIRS: list[str] = []


@pytest.fixture(autouse=True)
def _mock_workspace(monkeypatch):
    """Route head-file reads to :class:`FakeHeadFile` and clean mock workdirs."""
    import flopy.utils

    monkeypatch.setattr(flopy.utils, "HeadFile", FakeHeadFile)
    del _TMP_DIRS[:]
    yield
    for directory in _TMP_DIRS:
        shutil.rmtree(directory, ignore_errors=True)
    del _TMP_DIRS[:]


class MockModel:
    """Stand-in for :class:`flopy.modflow.Modflow`.

    ``FloPyGroundwaterEnv`` drives a flopy model through a narrow contract:
    ``name``, ``model_ws``, ``exe_name``, ``get_package``, ``write_input`` and
    ``run_model``.  This double implements exactly that contract and writes the
    head file the environment reads back.  Its "solve" is a deterministic
    analytic response to the pumping rates the environment installed, so tests
    assert that parameters really reach the model instead of only shapes.
    """

    base_head = 2.0
    drawdown_per_unit_q = 0.1

    def __init__(self, name="mock", nlay=1, nrow=4, ncol=4, nper=1):
        self.name = name
        self.model_ws = tempfile.mkdtemp(prefix="flopy_mock_")
        _TMP_DIRS.append(self.model_ws)
        self.exe_name = "mf2005"
        self.nlay = nlay
        self.nrow = nrow
        self.ncol = ncol
        self.dis = MockDis(nlay=nlay, nrow=nrow, ncol=ncol, nper=nper)
        self.wel = [MockWel()]
        self.lpf = MockLpf()
        self.oc = MockOc()
        self._packages = {
            "dis": self.dis,
            "wel": self.wel[0],
            "lpf": self.lpf,
            "oc": self.oc,
        }
        self._solved = 0
        self._writes = 0

    # ---- flopy surface used by the environment ----
    def get_package(self, name):
        pkg = self._packages.get(str(name).lower())
        if pkg is None:
            raise KeyError(name)
        return pkg

    def write_input(self):
        self._writes += 1

    def run_model(self, silent=True):
        self._solved += 1
        self._write_head_file(self._solve())
        return (True, [])

    # ---- deterministic "physics" ----
    def _total_pumping(self):
        """Absolute total pumping per stress period, read back from the WEL file."""
        spd = self.wel[0].stress_period_data or {}
        totals = []
        for sp in range(self.dis.nper):
            rows = np.asarray(spd.get(sp, []), dtype=np.float64)
            if rows.size:
                rows = rows.reshape(-1, 4)
            totals.append(float(np.abs(rows[:, 3]).sum()) if rows.size else 0.0)
        return totals

    def _solve(self):
        rates = self._total_pumping()
        heads = np.empty((len(rates), self.nlay * self.nrow * self.ncol), dtype=np.float32)
        for sp, total in enumerate(rates):
            heads[sp, :] = self.base_head - self.drawdown_per_unit_q * total
        return heads

    def _write_head_file(self, heads):
        path = pathlib.Path(self.model_ws) / f"{self.name}.hds"
        buf = io.BytesIO()
        np.savez(buf, heads=heads, totim=np.arange(len(heads), dtype=np.float64) + 1.0)
        path.write_bytes(buf.getvalue())


class TestFloPyGroundwaterEnv:
    def setup_method(self):
        self.mock = MockModel(nper=2)
        self.env = FloPyGroundwaterEnv(model=self.mock, nsteps_per_rebase=2)

    def test_get_state(self):
        self.env.set_wells({"1,1": -10.0})
        heads = self.env.step()
        assert heads.shape == (16,)
        assert heads.dtype == np.float32
        assert np.allclose(heads, self.mock.base_head - 0.1 * 10.0)

    def test_set_state(self):
        new = np.arange(16, dtype=np.float32) * 0.1
        with pytest.raises(NotImplementedError, match="cannot accept an injected head field"):
            self.env.set_state(new)

    def test_step_default(self):
        self.env.set_well_schedule({"1,1": [-1.0, -5.0]})
        heads = self.env.step()
        assert self.env.period_cursor == self.mock.dis.nper - 1
        assert np.allclose(heads, self.mock.base_head - 0.1 * 5.0)

    def test_step_n(self):
        # one full solve per step() call; n only advances the period cursor
        self.env.step(n=3)
        assert self.mock._solved == 1
        assert self.env.period_cursor == self.mock.dis.nper - 1

    def test_reset(self):
        self.env.set_well_schedule({"1,1": [-1.0, -5.0]})
        self.env.step(n=2)
        heads = self.env.reset()
        assert self.env.period_cursor == 0
        assert np.allclose(heads, self.mock.base_head - 0.1 * 1.0)

    def test_generate_dataset(self):
        X, Y = self.env.generate_dataset(
            param_ranges={"Q_well": (-5.0, -0.5)},
            n_samples=5,
            seed=42,
        )
        assert X.shape == (5, 1)
        assert Y.shape == (5, 16)

    def test_apply_params_q(self):
        self.env._apply_params({"well_1,1": -3.0})
        assert self.env._rates[(0, 0)][0] == pytest.approx(-3.0)
        self.env._write_inputs()
        spd = np.asarray(self.mock.wel[0].stress_period_data[0], dtype=np.float64)
        assert float(spd.reshape(-1, 4)[-1, 3]) == pytest.approx(-3.0)

    def test_apply_params_k(self):
        self.env._apply_params({"K": 2e-3})
        assert float(self.mock.lpf.hk.ravel()[0]) == pytest.approx(2e-3)

    def test_apply_params_unknown_key(self):
        with pytest.raises(ValueError, match="Unknown parameter keys"):
            self.env._apply_params({"foo": 1.0})

    def test_apply_params_uniform_q_without_wells_warns(self):
        # Set a well first so we have existing rates, then apply uniform_q
        self.env.set_well_schedule({"1,1": [-1.0]})
        # After fix, uniform_q without explicit wells merges into existing rates
        self.env._apply_params({"Q_well": -3.0})
        # Check that the well rate was updated to uniform_q
        assert self.env._rates[(0, 0)][0] == pytest.approx(-3.0)

    def test_apply_params_k_without_lpf_warns(self, caplog):
        del self.mock._packages["lpf"]
        with caplog.at_level(logging.WARNING):
            self.env._apply_params({"K": 2e-3})
        assert "no LPF package" in caplog.text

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

    @staticmethod
    def _learnable_run(seed: int, epochs: int = 50) -> dict:
        """Train an MLP on an exactly linear target and return its history.

        A linear target is learnable, so the validation loss really does plateau
        and early stopping has a chance to fire; on pure noise it cannot.
        """
        set_global_seed(seed)  # fixes weight initialisation
        weights = np.random.randn(2, 5).astype(np.float32)
        X = np.random.randn(16, 2).astype(np.float32)
        Y = (X @ weights).astype(np.float32)
        Xv = np.random.randn(4, 2).astype(np.float32)
        Yv = (Xv @ weights).astype(np.float32)
        model = MLP(in_dim=2, out_dim=5, hidden_dims=(8,))
        trainer = Trainer(
            model=model,
            train_ds=SurrogateDataset(X, Y),
            val_ds=SurrogateDataset(Xv, Yv),
            device=torch.device("cpu"),
            patience=3,
            lr=1e-2,
        )
        return trainer.fit(epochs=epochs, batch_size=4, seed=seed)

    def test_early_stopping(self):
        hist = self._learnable_run(seed=7)
        assert len(hist["train_loss"]) < 50, "validation loss never plateaued"
        assert len(hist["val_loss"]) == len(hist["train_loss"])
        assert hist["val_loss"][-1] <= hist["val_loss"][0]

    def test_seed_makes_training_reproducible(self):
        first = self._learnable_run(seed=11)
        again = self._learnable_run(seed=11)
        other = self._learnable_run(seed=12)
        assert first == again, "same seed must reproduce the whole loss history"
        assert first != other, "different seeds must not produce identical runs"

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
        tr.fit(epochs=3, batch_size=8, save_path=sp)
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
        hist = sim.train(
            X, Y, X_val=Xv, Y_val=Yv, epochs=3, batch_size=8, patience=10, save_path=str(sp)
        )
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
