# Statement-coverage gap tests.
#
# These drive the branches the rest of the suite never reaches so that
# src/flopy_surrogate reports 100% statement coverage.  Branches that only
# exist on GPU hardware (CUDA AMP scaler, torch.cuda.manual_seed_all) are
# reached by faking the hardware predicate; the tests state that explicitly.

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import flopy_surrogate.core.adaptive_rebase as ar_mod
import flopy_surrogate.core.checkpoint as ck_mod
import flopy_surrogate.env.mf6_env as mf6_mod
from flopy_surrogate.core.adaptive_rebase import AdaptiveRebaseSimulator, _to_tensor
from flopy_surrogate.core.checkpoint import load_checkpoint
from flopy_surrogate.core.ensemble import DeepEnsemble, EnsembleSurrogate
from flopy_surrogate.core.surrogate import SurrogateSimulator
from flopy_surrogate.core.timeseries import TimeSeriesSimulator
from flopy_surrogate.env.mf6_env import MF6FileEnv, find_mf6_binary
from flopy_surrogate.models.base import BaseSurrogateModel
from flopy_surrogate.models.fno import FNOHeadPredictor
from flopy_surrogate.models.fno3d import FNO3DHeadPredictor
from flopy_surrogate.models.lstm import LSTMSurrogate
from flopy_surrogate.models.mlp import MLPHeadPredictor
from flopy_surrogate.models.spatial import (
    CNNHeadPredictor,
    ResidualMLP,
    UNetHeadPredictor,
)
from flopy_surrogate.train.pinn_loss import PINNHeadLoss
from flopy_surrogate.train.trainer import Trainer
from flopy_surrogate.utils.seeding import set_global_seed

DIM = 4


def _mlp(in_dim=DIM, out_dim=DIM, hidden=(8,), norm='layernorm'):
    return MLPHeadPredictor(in_dim=in_dim, out_dim=out_dim,
                            hidden_dims=hidden, norm=norm)


def _lstm(in_dim=DIM, horizon=2):
    return LSTMSurrogate(input_size=in_dim, hidden_size=8, num_layers=1,
                         horizon=horizon, dropout=0.1)


class _NoArgStepEnv:
    '''step() accepts no arguments: every adaptive probe raises TypeError.'''

    def step(self):
        return np.zeros(DIM, dtype=np.float32)


class _RunEnv(_NoArgStepEnv):
    def run(self, params=None):
        return np.zeros(DIM, dtype=np.float32)


class _PredictEnv(_NoArgStepEnv):
    def predict(self, params=None):
        return np.zeros(DIM, dtype=np.float32)


class _PositionalStepEnv:
    '''New-style env whose step() takes the params mapping positionally.'''

    def step(self, params=None):
        return np.zeros(DIM, dtype=np.float32)


class _PeriodRejectEnv:
    '''Legacy env that refuses period-aware step(n>1).'''

    def step(self, n=1):
        if n > 1:
            raise TypeError('no period support')
        return np.zeros(DIM, dtype=np.float32)


class _TupleEnv:
    '''Env that returns the (head, aux) tuple shape.'''

    def step(self, n=1):
        return (np.zeros(DIM, dtype=np.float32), None)


@pytest.fixture()
def fake_mf6(tmp_path):
    exe = tmp_path / 'mf6'
    exe.write_text('#!/bin/sh\nexit 0\n')
    exe.chmod(0o755)
    return str(exe)


# -------------------------------------------------- core/adaptive_rebase
def test_to_tensor_unwraps_sequences_and_scalars():
    assert _to_tensor([np.zeros(DIM, dtype=np.float32)]).shape == (DIM,)
    assert _to_tensor([1.0, 2.0]).shape == (1,)
    assert _to_tensor(3.0).shape == (1,)
    assert _to_tensor(torch.zeros(DIM)).shape == (DIM,)


def test_adaptive_import_fallback_without_ensemble(monkeypatch):
    '''Optional ensemble import degrades gracefully to None.'''
    spec = importlib.util.spec_from_file_location('_ar_isolated',
                                                  Path(ar_mod.__file__))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'flopy_surrogate.core.ensemble', None)
    spec.loader.exec_module(module)
    assert module.EnsembleSurrogate is None


def test_adaptive_call_env_step_positional_params():
    sim = AdaptiveRebaseSimulator(_mlp(), _PositionalStepEnv())
    assert sim._call_env_step({'q': 1.0}).shape == (DIM,)  # noqa: SLF001


def test_adaptive_call_env_step_raises_without_any_interface():
    sim = AdaptiveRebaseSimulator(_mlp(), _NoArgStepEnv())
    with pytest.raises(RuntimeError, match='step'):
        sim._call_env_step({'q': 1.0})  # noqa: SLF001


def test_adaptive_call_env_step_legacy_keyword():
    class _KeywordEnv:
        def step(self, n=1):
            return np.zeros(DIM, dtype=np.float32)

    sim = AdaptiveRebaseSimulator(_mlp(), _KeywordEnv())
    assert sim._call_env_step({'q': 1.0}).shape == (DIM,)  # noqa: SLF001


def test_adaptive_call_env_step_via_run():
    sim = AdaptiveRebaseSimulator(_mlp(), _RunEnv())
    assert sim._call_env_step({'q': 1.0}).shape == (DIM,)  # noqa: SLF001
    assert sim._call_env_step(None).shape == (DIM,)  # noqa: SLF001


def test_adaptive_call_env_step_via_predict():
    sim = AdaptiveRebaseSimulator(_mlp(), _PredictEnv())
    assert sim._call_env_step({'q': 1.0}).shape == (DIM,)  # noqa: SLF001
    assert sim._call_env_step(None).shape == (DIM,)  # noqa: SLF001


# ------------------------------------------------------- core/checkpoint
def test_load_checkpoint_rejects_non_mapping(tmp_path):
    path = tmp_path / 'list.pt'
    torch.save([1, 2, 3], path)
    with pytest.raises(ValueError, match='mapping'):
        load_checkpoint(path, _mlp())


def test_load_checkpoint_accepts_legacy_bare_state_dict(tmp_path):
    path = tmp_path / 'legacy.pt'
    torch.save(_mlp().state_dict(), path)
    load_checkpoint(path, _mlp())


def test_load_checkpoint_rejects_future_format(tmp_path):
    path = tmp_path / 'future.pt'
    torch.save({'format_version': ck_mod.CHECKPOINT_FORMAT_VERSION + 1,
                ck_mod.STATE_DICT_KEY: _mlp().state_dict()}, path)
    with pytest.raises(ValueError, match='format'):
        load_checkpoint(path, _mlp())


def test_load_checkpoint_rejects_non_mapping_state_dict(tmp_path):
    path = tmp_path / 'scalar_state.pt'
    torch.save({'format_version': 0, ck_mod.STATE_DICT_KEY: 5}, path)
    with pytest.raises(ValueError, match=ck_mod.STATE_DICT_KEY):
        load_checkpoint(path, _mlp())


def test_load_checkpoint_rejects_in_dim_mismatch(tmp_path):
    path = tmp_path / 'dim.pt'
    torch.save({'format_version': ck_mod.CHECKPOINT_FORMAT_VERSION,
                'in_dim': 8,
                ck_mod.STATE_DICT_KEY: _mlp(in_dim=8).state_dict()}, path)
    with pytest.raises(ValueError, match='in_dim'):
        load_checkpoint(path, _mlp(in_dim=4))


# --------------------------------------------------------- core/ensemble
def test_ensemble_surrogate_tail_batch_and_param_count():
    ensemble = EnsembleSurrogate(model_cls=MLPHeadPredictor, in_dim=DIM,
                                 out_dim=DIM, n_models=2, base_seed=0,
                                 hidden_dims=(8,))
    ensemble.train_ensemble(torch.randn(5, DIM), torch.randn(5, DIM),
                            epochs=1, lr=1e-3, batch_size=4, seed=0)
    assert ensemble.per_model_params > 0


def test_deep_ensemble_requires_model_factory():
    with pytest.raises(ValueError, match='model_factory'):
        DeepEnsemble(n_members=2, model_factory=None)


def test_deep_ensemble_forward_merges_members_and_trains():
    deep = DeepEnsemble(n_members=2, model_factory=_mlp, base_seed=0)
    assert deep(torch.randn(3, DIM)).shape == (3, DIM)
    deep.train_deep(torch.randn(5, DIM), torch.randn(5, DIM),
                    epochs=1, lr=1e-3, batch_size=4, seed=0)


# --------------------------------------------------------- core/surrogate
def test_surrogate_run_validates_x_init_shape():
    sim = SurrogateSimulator(_mlp())
    with pytest.raises(ValueError, match='x_init'):
        sim.run(np.zeros(3, dtype=np.float32), total_steps=1)


def test_surrogate_run_falls_back_when_env_rejects_periods():
    sim = SurrogateSimulator(_mlp(), env=_PeriodRejectEnv(), rebase_every=1)
    trajectory = sim.run(np.zeros(DIM, dtype=np.float32), total_steps=1,
                         periods=[3])
    assert len(trajectory) == 2


# -------------------------------------------------------- core/timeseries
def test_timeseries_env_step_returning_tuple_is_unwrapped():
    sim = TimeSeriesSimulator(_lstm(horizon=1), env=_TupleEnv(), seq_len=2)
    trajectory = sim.run(np.zeros((2, DIM), dtype=np.float32), total_steps=6)
    assert len(trajectory) >= 2


def test_timeseries_train_persists_best_weights(tmp_path):
    out = tmp_path / 'best.pt'
    trajs = [np.arange(80, dtype=np.float32).reshape(20, DIM) for _ in range(3)]
    sim = TimeSeriesSimulator(_lstm())
    sim.train(trajs, epochs=1, batch_size=4, lr=1e-3, save_path=str(out))
    assert out.exists()


def test_timeseries_train_early_stops_without_improvement():
    trajs = [np.arange(80, dtype=np.float32).reshape(20, DIM) for _ in range(3)]
    sim = TimeSeriesSimulator(_lstm())
    history = sim.train(trajs, epochs=8, batch_size=4, lr=0.0, patience=1)
    assert history['train_loss']


# ---------------------------------------------------------- env/mf6_env
class TestFindMf6Binary:
    def test_explicit_binary_wins(self, fake_mf6, monkeypatch):
        monkeypatch.delenv(mf6_mod.ENV_VAR, raising=False)
        assert find_mf6_binary(fake_mf6) == fake_mf6

    def test_env_var_binary(self, fake_mf6, monkeypatch):
        monkeypatch.setenv(mf6_mod.ENV_VAR, fake_mf6)
        assert find_mf6_binary(None) == fake_mf6

    def test_known_locations_probe(self, fake_mf6, monkeypatch):
        monkeypatch.delenv(mf6_mod.ENV_VAR, raising=False)
        monkeypatch.setattr(shutil, 'which', lambda name: None)
        monkeypatch.setattr(mf6_mod, '_KNOWN_LOCATIONS', (fake_mf6,))
        assert find_mf6_binary(None) == fake_mf6

    def test_path_lookup(self, fake_mf6, monkeypatch):
        monkeypatch.delenv(mf6_mod.ENV_VAR, raising=False)
        monkeypatch.setattr(shutil, 'which', lambda name: fake_mf6)
        monkeypatch.setattr(mf6_mod, '_KNOWN_LOCATIONS', ())
        assert find_mf6_binary(None) == fake_mf6

    def test_missing_binary_raises(self, monkeypatch):
        monkeypatch.delenv(mf6_mod.ENV_VAR, raising=False)
        monkeypatch.setattr(shutil, 'which', lambda name: None)
        monkeypatch.setattr(mf6_mod, '_KNOWN_LOCATIONS', ('/nonexistent/mf6',))
        with pytest.raises(RuntimeError, match='mf6'):
            find_mf6_binary(None)


class TestMf6FileEnvGaps:
    def test_requires_workdir(self):
        with pytest.raises(ValueError, match='workdir'):
            MF6FileEnv(mf6_binary='/bin/true', workdir=None, nrow=4, ncol=4)

    def test_resolves_binary_when_none(self, fake_mf6, monkeypatch, tmp_path):
        calls = []

        def _fake(explicit=None):
            calls.append(explicit)
            return fake_mf6

        monkeypatch.setattr(mf6_mod, 'find_mf6_binary', _fake)
        env = MF6FileEnv(workdir=str(tmp_path / 'w'), mf6_binary=None,
                         nrow=4, ncol=4)
        assert calls == [None]
        assert env.mf6_binary == fake_mf6

    def test_looks_generated_for_absent_and_empty_workdir(self, tmp_path):
        env = MF6FileEnv(workdir=str(tmp_path / 'absent'),
                         mf6_binary='/bin/true', nrow=4, ncol=4)
        assert env._looks_generated() is True  # noqa: SLF001

        empty = tmp_path / 'empty'
        empty.mkdir()
        env2 = MF6FileEnv(workdir=str(empty), mf6_binary='/bin/true',
                          nrow=4, ncol=4)
        assert env2._looks_generated() is True  # noqa: SLF001

    def test_build_refuses_foreign_workdir(self, tmp_path):
        wd = tmp_path / 'foreign'
        wd.mkdir()
        (wd / 'unrelated.txt').write_text('keep me')
        env = MF6FileEnv(workdir=str(wd), mf6_binary='/bin/true',
                         nrow=4, ncol=4)
        with pytest.raises(RuntimeError, match='workdir'):
            env.build()

    def test_generate_dataset_rejects_malformed_well_key(self, tmp_path):
        env = MF6FileEnv(workdir=str(tmp_path / 'w'), mf6_binary='/bin/true',
                         nrow=4, ncol=4)
        with pytest.raises(ValueError, match='Invalid well key'):
            env.generate_dataset({'well_abc': (0.0, 1.0)}, n_samples=2, seed=1)

    def test_generate_dataset_rejects_non_numeric_well_key(self, tmp_path):
        env = MF6FileEnv(workdir=str(tmp_path / 'w'), mf6_binary='/bin/true',
                         nrow=4, ncol=4)
        with pytest.raises(ValueError, match='Invalid well key'):
            env.generate_dataset({'well_1,x': (0.0, 1.0)}, n_samples=2, seed=1)

    def test_generate_dataset_rejects_unknown_keys(self, tmp_path):
        env = MF6FileEnv(workdir=str(tmp_path / 'w'), mf6_binary='/bin/true',
                         nrow=4, ncol=4)
        with pytest.raises(ValueError, match='Unknown parameter keys'):
            env.generate_dataset({'bogus': (0.0, 1.0)}, n_samples=2, seed=1)


# ---------------------------------------------------------- models layer
class TestModelLayerGaps:
    def test_abstract_base_forward_body_is_executable(self):
        class _Concrete(BaseSurrogateModel):
            def __init__(self):
                super().__init__(2, 2)

            def forward(self, x):
                return x

        assert BaseSurrogateModel.forward(_Concrete(), torch.zeros(2)) is None

    def test_mlp_rejects_unknown_norm(self):
        with pytest.raises(ValueError, match='norm'):
            _mlp(norm='not-a-norm')

    def test_residual_mlp_architecture_config(self):
        assert ResidualMLP(in_dim=8, out_dim=4, hidden_dims=(8,)) \
            .architecture_config()['hidden_dims']
        assert ResidualMLP(in_dim=8, out_dim=8, hidden_dims=(8,)) \
            .architecture_config()['hidden_dims']

    def test_fno_architecture_config_and_projection(self):
        model = FNOHeadPredictor(in_dim=64, out_dim=20, nrow=8, ncol=8,
                                 modes=2, layers=1, width=8)
        cfg = model.architecture_config()
        assert (cfg['nrow'], cfg['ncol'], cfg['modes']) == (8, 8, 2)
        assert model(torch.randn(2, 64)).shape == (2, 20)

    def test_fno3d_architecture_config_projection_and_zero_modes(self):
        model = FNO3DHeadPredictor(in_dim=7, out_dim=11, nlayer=2, nrow=4,
                                   ncol=4, modes=2, layers=1, width=8)
        cfg = model.architecture_config()
        assert (cfg['nlayer'], cfg['modes']) == (2, 2)
        assert model(torch.randn(2, 7)).shape == (2, 11)

        zero_modes = FNO3DHeadPredictor(in_dim=32, out_dim=32, nlayer=2,
                                        nrow=4, ncol=4, modes=0, layers=1,
                                        width=8)
        assert zero_modes(torch.randn(2, 32)).shape == (2, 32)

    def test_spatial_architecture_configs(self):
        cnn = CNNHeadPredictor(in_dim=16, out_dim=16, nrow=4, ncol=4,
                               base_channels=4, depth=1)
        assert cnn.architecture_config()['nrow'] == 4

        unet = UNetHeadPredictor(in_dim=16, out_dim=16, nrow=4, ncol=4,
                                 base_channels=4, depth=1)
        assert unet.architecture_config()['ncol'] == 4

    def test_unet_projects_mismatched_io(self):
        model = UNetHeadPredictor(in_dim=7, out_dim=11, nrow=4, ncol=4,
                                  base_channels=4, depth=1)
        assert model(torch.randn(2, 7)).shape == (2, 11)


# ----------------------------------------------------------- train layer
class TestPinnHeadLossGaps:
    def test_mask_and_well_terms(self):
        loss_fn = PINNHeadLoss(w_data=1.0, w_pde=0.1, w_well=1.0,
                               cell_size=1.0)
        pred = torch.randn(2, 6, 6)
        target = torch.randn(2, 6, 6)
        mask = torch.ones(2, 6, 6)
        well_locs = torch.tensor([[[1, 1], [2, 3]], [[4, 4], [5, 5]]])
        well_rates = torch.randn(2, 2)
        out = loss_fn(pred, target, well_locs=well_locs,
                      well_rates=well_rates, mask=mask)
        assert out.dim() == 0


class TestTrainerGaps:
    def test_amp_selects_the_cuda_scaler_path(self, monkeypatch):
        '''CUDA AMP only exists with a driver; the hardware predicate is
        faked so the scaler control flow runs on CPU.'''
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
        monkeypatch.setattr(torch.accelerator, 'current_accelerator', lambda *a, **k: None)
        monkeypatch.setattr(torch.cuda.amp, 'GradScaler',
                            lambda *a, **k: torch.amp.GradScaler('cpu'))
        monkeypatch.setattr(torch.cuda.amp, 'autocast',
                            lambda *a, **k: torch.amp.autocast('cpu', dtype=torch.bfloat16))
        ds = torch.utils.data.TensorDataset(torch.randn(8, DIM),
                                            torch.randn(8, DIM))
        history = Trainer(_mlp(), ds).fit(epochs=1, batch_size=4,
                                          use_amp=True)
        assert history['train_loss']

    def test_final_checkpoint_saved_without_validation(self, tmp_path):
        out = tmp_path / 'final.pt'
        ds = torch.utils.data.TensorDataset(torch.randn(8, DIM),
                                            torch.randn(8, DIM))
        history = Trainer(_mlp(), ds).fit(epochs=1, batch_size=4,
                                          save_path=out)
        assert out.exists()
        assert history['train_loss']


# --------------------------------------------------------- utils/seeding
def test_seeding_covers_cuda_and_deterministic_branches(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'manual_seed_all', lambda seed: None)
    monkeypatch.setenv('FLOPY_SURROGATE_CUDA_DETERMINISTIC', '1')
    set_global_seed(7)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
