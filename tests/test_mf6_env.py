"""Tests for MF6FileEnv – file-based MODFLOW 6 environment."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from flopy_surrogate.env.mf6_env import MF6FileEnv

# ─── helpers ─────────────────────────────────────────────────────────

#: Every test below patches ``subprocess.run``, so the executable never has to
#: exist. Resolving it keeps the suite portable instead of hardcoding one
#: machine-specific ``/tmp`` path.
MF6_BIN = os.environ.get("FLOPY_SURROGATE_MF6") or shutil.which("mf6") or "mf6"


def _make_env(tmp_path: Path, **kw) -> MF6FileEnv:
    """Create a small 5x5 MF6FileEnv for fast tests."""
    defaults = dict(
        mf6_binary=MF6_BIN,
        workdir=str(tmp_path / "mf6_work"),
        nrow=5,
        ncol=5,
        delr=10.0,
        delc=8.0,
        top=50.0,
        botm=[0.0],
        chd_left_head=50.0,
        chd_right_head=30.0,
        wells={"3,3": -0.1},
        hk_median=5e-3,
        hk_sigma=0.5,
        clay_lens_rows=None,
        seed=42,
        nper=1,
        strt=40.0,
    )
    defaults.update(kw)
    return MF6FileEnv(**defaults)


# ─── __init__ ────────────────────────────────────────────────────────

class TestInit:
    def test_defaults(self, tmp_path):
        env = _make_env(tmp_path)
        assert env.nrow == 5
        assert env.ncol == 5
        assert env.delr == 10.0
        assert env.delc == 8.0
        assert env.top == 50.0
        assert env.botm == [0.0]
        assert env.chd_left_head == 50.0
        assert env.chd_right_head == 30.0
        assert env.wells == {"3,3": -0.1}
        assert env.hk_median == 5e-3
        assert env.hk_sigma == 0.5
        assert env.clay_lens_rows is None
        assert env.seed == 42
        assert env.nper == 1
        assert env.strt == 40.0
        assert env._hk is None
        assert env._solved is False

    def test_with_clay_lens(self, tmp_path):
        env = _make_env(tmp_path, clay_lens_rows=(2, 4))
        assert env.clay_lens_rows == (2, 4)

    def test_no_chd(self, tmp_path):
        env = _make_env(tmp_path, chd_left_head=None, chd_right_head=None)
        assert env.chd_left_head is None
        assert env.chd_right_head is None

    def test_no_wells(self, tmp_path):
        env = _make_env(tmp_path, wells=None)
        assert env.wells == {}

    def test_multi_layer(self, tmp_path):
        env = _make_env(tmp_path, botm=[10.0, 0.0])
        assert env.botm == [10.0, 0.0]


# ─── _generate_hk ────────────────────────────────────────────────────

class TestGenerateHK:
    def test_shape(self, tmp_path):
        env = _make_env(tmp_path)
        hk = env._generate_hk()
        assert hk.shape == (5, 5)

    def test_positive_values(self, tmp_path):
        env = _make_env(tmp_path)
        hk = env._generate_hk()
        assert np.all(hk > 0)

    def test_reproducible(self, tmp_path):
        env1 = _make_env(tmp_path, seed=99)
        env2 = _make_env(tmp_path, seed=99)
        assert np.allclose(env1._generate_hk(), env2._generate_hk())

    def test_different_seeds(self, tmp_path):
        env1 = _make_env(tmp_path, seed=1)
        env2 = _make_env(tmp_path, seed=2)
        assert not np.allclose(env1._generate_hk(), env2._generate_hk())

    def test_clay_lens_reduces_k(self, tmp_path):
        env = _make_env(tmp_path, clay_lens_rows=(2, 4))
        hk = env._generate_hk()
        # Rows 2-4 (1-based) = indices 1:4 should be ~100x lower
        # lens rows must sit below the non-lens rows
        non_lens = np.median(hk[[0, 4], :])
        lens = np.median(hk[1:4, :])
        assert lens < non_lens


# ─── file writing ────────────────────────────────────────────────────

class TestFileWriting:
    def test_write_mfsim_nam(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_mfsim_nam()
        content = (tmp_path / "mf6_work" / "mfsim.nam").read_text()
        assert "BEGIN timing" in content
        assert "TDIS6" in content
        assert "gwf6" in content
        assert "ims6" in content

    def test_write_gwf0_nam_with_all_packages(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_gwf0_nam()
        content = (tmp_path / "mf6_work" / "gwf0" / "gwf0.nam").read_text()
        assert "DIS6" in content
        assert "NPF6" in content
        assert "IC6" in content
        assert "CHD6" in content
        assert "WEL6" in content
        assert "OC6" in content

    def test_write_gwf0_nam_no_chd_no_wel(self, tmp_path):
        env = _make_env(tmp_path, chd_left_head=None, chd_right_head=None, wells=None)
        env._ensure_dirs()
        env._write_gwf0_nam()
        content = (tmp_path / "mf6_work" / "gwf0" / "gwf0.nam").read_text()
        assert "CHD6" not in content
        assert "WEL6" not in content

    def test_write_dis(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_dis()
        content = (tmp_path / "mf6_work" / "gwf0" / "dis").read_text()
        assert "NLAY  1" in content
        assert "NROW  5" in content
        assert "NCOL  5" in content
        assert "CONSTANT  10.0" in content
        assert "CONSTANT  8.0" in content
        assert "CONSTANT  50.0" in content

    def test_write_npf(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_npf()
        content = (tmp_path / "mf6_work" / "gwf0" / "npf").read_text()
        assert "icelltype" in content
        assert "CONSTANT  1" in content
        assert "k  LAYERED" in content
        assert "k33  LAYERED" in content
        assert "INTERNAL" in content

    def test_write_ic(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_ic()
        content = (tmp_path / "mf6_work" / "gwf0" / "ic").read_text()
        assert "strt" in content
        assert "CONSTANT  40.0" in content

    def test_write_chd_both_sides(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_chd()
        content = (tmp_path / "mf6_work" / "gwf0" / "chd").read_text()
        assert "MAXBOUND  10" in content  # 5 rows × 2 sides
        assert "50.0" in content
        assert "30.0" in content

    def test_write_chd_no_entries(self, tmp_path):
        env = _make_env(tmp_path, chd_left_head=None, chd_right_head=None)
        env._ensure_dirs()
        env._write_chd()
        # File should not exist when no entries
        assert not (tmp_path / "mf6_work" / "gwf0" / "chd").exists()

    def test_write_wel(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_wel()
        content = (tmp_path / "mf6_work" / "gwf0" / "wel").read_text()
        assert "MAXBOUND  1" in content
        assert "3  3  -0.1" in content

    def test_write_wel_empty(self, tmp_path):
        env = _make_env(tmp_path, wells=None)
        env._ensure_dirs()
        env._write_wel()
        assert not (tmp_path / "mf6_work" / "gwf0" / "wel").exists()

    def test_write_oc(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_oc()
        content = (tmp_path / "mf6_work" / "gwf0" / "oc").read_text()
        assert "HEAD" in content
        assert "BUDGET" in content
        assert "SAVE  HEAD  ALL" in content

    def test_write_tdis(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_tdis()
        content = (tmp_path / "mf6_work" / "tdis" / "tdis").read_text()
        assert "NPER  1" in content
        assert "86400.0" in content

    def test_write_tdis_multi_period(self, tmp_path):
        env = _make_env(tmp_path, nper=3)
        env._ensure_dirs()
        env._write_tdis()
        content = (tmp_path / "mf6_work" / "tdis" / "tdis").read_text()
        assert "NPER  3" in content
        assert content.count("86400.0") == 3

    def test_write_ims(self, tmp_path):
        env = _make_env(tmp_path)
        env._ensure_dirs()
        env._write_ims()
        content = (tmp_path / "mf6_work" / "ims" / "ims").read_text()
        assert "OUTER_DVCLOSE" in content
        assert "INNER_MAXIMUM" in content


# ─── build ───────────────────────────────────────────────────────────

class TestBuild:
    def test_build_creates_all_files(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        workdir = tmp_path / "mf6_work"
        assert (workdir / "mfsim.nam").exists()
        assert (workdir / "gwf0" / "gwf0.nam").exists()
        assert (workdir / "gwf0" / "dis").exists()
        assert (workdir / "gwf0" / "npf").exists()
        assert (workdir / "gwf0" / "ic").exists()
        assert (workdir / "gwf0" / "chd").exists()
        assert (workdir / "gwf0" / "wel").exists()
        assert (workdir / "gwf0" / "oc").exists()
        assert (workdir / "tdis" / "tdis").exists()
        assert (workdir / "ims" / "ims").exists()

    def test_build_cleans_existing(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        # Create a stray file
        (tmp_path / "mf6_work" / "stray.txt").write_text("hello")
        env.build(force=True)  # force rebuild despite stray file
        assert not (tmp_path / "mf6_work" / "stray.txt").exists()


# ─── solve (mocked) ──────────────────────────────────────────────────

class TestSolve:
    def test_solve_success(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        # Mock successful run
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "Normal termination"
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result) as mock_run:
            # Need head.hds to exist for the check
            head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            env.solve()
            assert env._solved is True
            mock_run.assert_called_once()

    def test_solve_failure_raises(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = "Error"
        mock_result.stderr = "Something broke"
        with patch("subprocess.run", return_value=mock_result):
            with pytest.raises(RuntimeError, match="mf6 failed"):
                env.solve()

    def test_solve_no_head_file(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result):
            with pytest.raises(RuntimeError, match="head.hds not found"):
                env.solve()


# ─── get_state / set_state ───────────────────────────────────────────

class TestState:
    def test_get_state(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        # Create a fake head.hds using flopy

        # Instead, let's just mock the HeadFile
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_data = np.random.uniform(30, 50, (5, 5)).astype(np.float32)
        mock_hf.get_data.return_value = mock_data
        with patch("flopy.utils.HeadFile", return_value=mock_hf):
            state = env.get_state()
            assert state.shape == (25,)
            assert state.dtype == np.float32

    def test_get_state_3d(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_data = np.random.uniform(30, 50, (1, 5, 5)).astype(np.float32)
        mock_hf.get_data.return_value = mock_data
        with patch("flopy.utils.HeadFile", return_value=mock_hf):
            state = env.get_state()
            assert state.shape == (25,)

    def test_set_state_rejected(self, tmp_path):
        env = _make_env(tmp_path)
        state = np.ones(25, dtype=np.float32)
        with pytest.raises(NotImplementedError, match="cannot accept an injected head field"):
            env.set_state(state)


# ─── set_wells / step / reset ────────────────────────────────────────

class TestWellsAndSteps:
    def test_set_wells(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
        with patch("subprocess.run", return_value=mock_result):
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            env.set_wells({"2,2": -0.2})
        assert env.wells == {"2,2": -0.2}
        # Verify wel file was updated
        wel_content = (tmp_path / "mf6_work" / "gwf0" / "wel").read_text()
        assert "2  2  -0.2" in wel_content

    def test_step(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_hf.get_data.return_value = np.random.uniform(30, 50, (5, 5)).astype(np.float32)
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result), \
             patch("flopy.utils.HeadFile", return_value=mock_hf):
            head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            state = env.step()
            assert state.shape == (25,)

    def test_reset(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_hf.get_data.return_value = np.random.uniform(30, 50, (5, 5)).astype(np.float32)
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result), \
             patch("flopy.utils.HeadFile", return_value=mock_hf):
            head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            state = env.reset()
            assert state.shape == (25,)


# ─── generate_dataset ────────────────────────────────────────────────

class TestGenerateDataset:
    def test_generate_dataset_wells(self, tmp_path):
        env = _make_env(tmp_path, wells={"3,3": -0.1})
        env.build()
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_data = np.random.uniform(30, 50, (5, 5)).astype(np.float32)
        mock_hf.get_data.return_value = mock_data
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result), \
             patch("flopy.utils.HeadFile", return_value=mock_hf):
            head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            X, Y = env.generate_dataset(
                param_ranges={"well_3,3": (-0.3, -0.05)},
                n_samples=5,
                seed=42,
            )
        assert X.shape == (5, 1)
        assert Y.shape == (5, 25)
        assert np.all(X >= -0.3)
        assert np.all(X <= -0.05)

    def test_generate_dataset_chd(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_data = np.random.uniform(30, 50, (5, 5)).astype(np.float32)
        mock_hf.get_data.return_value = mock_data
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result), \
             patch("flopy.utils.HeadFile", return_value=mock_hf):
            head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            X, Y = env.generate_dataset(
                param_ranges={"chd_left": (40.0, 55.0)},
                n_samples=3,
                seed=1,
            )
        assert X.shape == (3, 1)
        assert np.all(X >= 40.0)
        assert np.all(X <= 55.0)

    def test_generate_dataset_mixed(self, tmp_path):
        env = _make_env(tmp_path, wells={"3,3": -0.1})
        env.build()
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_data = np.random.uniform(30, 50, (5, 5)).astype(np.float32)
        mock_hf.get_data.return_value = mock_data
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result), \
             patch("flopy.utils.HeadFile", return_value=mock_hf):
            head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            X, Y = env.generate_dataset(
                param_ranges={"chd_left": (40.0, 55.0), "well_3,3": (-0.3, -0.05)},
                n_samples=4,
                seed=7,
            )
        assert X.shape == (4, 2)
        assert Y.shape == (4, 25)


# ─── multi-layer ─────────────────────────────────────────────────────

class TestMultiLayer:
    def test_dis_multi_layer(self, tmp_path):
        env = _make_env(tmp_path, botm=[25.0, 0.0])
        env._ensure_dirs()
        env._write_dis()
        content = (tmp_path / "mf6_work" / "gwf0" / "dis").read_text()
        assert "NLAY  2" in content

    def test_npf_multi_layer(self, tmp_path):
        env = _make_env(tmp_path, botm=[25.0, 0.0])
        env._ensure_dirs()
        env._write_npf()
        content = (tmp_path / "mf6_work" / "gwf0" / "npf").read_text()
        # Should have 2 layers of icelltype, k, and k33
        assert content.count("CONSTANT  1") >= 2


# ─── remaining coverage ──────────────────────────────────────────────

class TestRemainingCoverage:
    def test_generate_dataset_chd_right(self, tmp_path):
        """Cover line: self.chd_right_head = x[keys.index('chd_right')]"""
        env = _make_env(tmp_path)
        env.build()
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_data = np.random.uniform(30, 50, (5, 5)).astype(np.float32)
        mock_hf.get_data.return_value = mock_data
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result), \
             patch("flopy.utils.HeadFile", return_value=mock_hf):
            head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            X, Y = env.generate_dataset(
                param_ranges={"chd_right": (25.0, 40.0)},
                n_samples=3,
                seed=1,
            )
        assert X.shape == (3, 1)
        assert np.all(X >= 25.0)
        assert np.all(X <= 40.0)

    def test_generate_dataset_progress_log(self, tmp_path):
        """Cover line: logger.info when (i+1) % 100 == 0"""
        env = _make_env(tmp_path, wells={"3,3": -0.1})
        env.build()
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_data = np.random.uniform(30, 50, (5, 5)).astype(np.float32)
        mock_hf.get_data.return_value = mock_data
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result), \
             patch("flopy.utils.HeadFile", return_value=mock_hf), \
             patch("flopy_surrogate.env.mf6_env.logger") as mock_logger:
            head_file = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head_file.parent.mkdir(parents=True, exist_ok=True)
            head_file.touch()
            X, Y = env.generate_dataset(
                param_ranges={"well_3,3": (-0.3, -0.05)},
                n_samples=100,
                seed=42,
            )
        assert X.shape == (100, 1)
        # logger.info should have been called at least once (at i=99, 100%100==0)
        assert mock_logger.info.called


# --- honest time axis: well_schedule / period cursor ---


class TestWellScheduleAndPeriods:
    """Contracts for the real MODFLOW 6 time axis added for finding C2."""

    def test_well_schedule_defaults_empty(self, tmp_path):
        env = _make_env(tmp_path)
        assert env.well_schedule == {}
        assert env.period_cursor == 0

    def test_well_schedule_init_argument(self, tmp_path):
        env = _make_env(tmp_path, nper=3, well_schedule={"3,3": [-0.1, -0.2, -0.3]})
        assert env.well_schedule == {"3,3": [-0.1, -0.2, -0.3]}

    def test_set_well_schedule_copies_input(self, tmp_path):
        env = _make_env(tmp_path, nper=2)
        schedule = {"3,3": [-0.1, -0.2]}
        env.set_well_schedule(schedule)
        schedule["3,3"].append(-9.9)
        assert env.well_schedule == {"3,3": [-0.1, -0.2]}
        assert env.period_cursor == 0

    def test_period_rate_clamps_to_last_entry(self, tmp_path):
        env = _make_env(tmp_path, nper=4)
        env.set_well_schedule({"3,3": [-0.1, -0.3]})
        assert env._period_rate("3,3", 1) == -0.1
        assert env._period_rate("3,3", 2) == -0.3
        assert env._period_rate("3,3", 3) == -0.3

    def test_period_rate_without_schedule(self, tmp_path):
        env = _make_env(tmp_path)
        assert env._period_rate("3,3", 1) == env.wells["3,3"]

    def test_wel_file_has_period_specific_rates(self, tmp_path):
        env = _make_env(tmp_path, nper=3)
        env.set_well_schedule({"3,3": [-0.1, -0.2, -0.4]})
        env.build()
        content = (tmp_path / "mf6_work" / "gwf0" / "wel").read_text()
        for sp, q in ((1, "-0.1"), (2, "-0.2"), (3, "-0.4")):
            block = content.split("BEGIN period  " + str(sp))[1].split("END period")[0]
            assert q in block

    def test_step_rejects_non_positive_n(self, tmp_path):
        env = _make_env(tmp_path)
        with pytest.raises(ValueError, match="n >= 1"):
            env.step(n=0)
        with pytest.raises(ValueError, match="n >= 1"):
            env.step(n=-5)

    def test_step_without_schedule_keeps_cursor_at_first_period(self, tmp_path):
        env = _make_env(tmp_path)
        env.build()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0]
        mock_hf.get_data.return_value = np.zeros((5, 5), dtype=np.float32)
        with patch("subprocess.run", return_value=mock_result), patch(
            "flopy.utils.HeadFile", return_value=mock_hf
        ):
            head = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head.parent.mkdir(parents=True, exist_ok=True)
            head.touch()
            env.step(n=3)
            assert env.period_cursor == 0

    def test_step_with_schedule_advances_cursor(self, tmp_path):
        env = _make_env(tmp_path, nper=3, well_schedule={"3,3": [-0.1, -0.2, -0.3]})
        env.build()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0, 86400.0, 172800.0]
        mock_hf.get_data.return_value = np.zeros((5, 5), dtype=np.float32)
        with patch("subprocess.run", return_value=mock_result), patch(
            "flopy.utils.HeadFile", return_value=mock_hf
        ):
            head = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head.parent.mkdir(parents=True, exist_ok=True)
            head.touch()
            # no step taken yet -> the property clamps to the first period
            assert env.period_cursor == 0
            env.step()
            assert env.period_cursor == 0  # MODFLOW period 1
            env.step(n=1)
            assert env.period_cursor == 1
            env.step(n=10)
            assert env.period_cursor == 2  # clamped to the last period

    def test_get_state_clamps_out_of_range_period(self, tmp_path):
        env = _make_env(tmp_path)
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0, 86400.0]
        mock_hf.get_data.return_value = np.arange(25, dtype=np.float32)
        with patch("flopy.utils.HeadFile", return_value=mock_hf):
            env.get_state(period=99)
        mock_hf.get_data.assert_called_once_with(kstpkper=(0, 1))

    def test_get_state_explicit_period(self, tmp_path):
        env = _make_env(tmp_path)
        mock_hf = MagicMock()
        mock_hf.get_times.return_value = [0.0, 86400.0, 172800.0]
        mock_hf.get_data.return_value = np.arange(25, dtype=np.float32)
        with patch("flopy.utils.HeadFile", return_value=mock_hf):
            env.get_state(period=1)
        mock_hf.get_data.assert_called_once_with(kstpkper=(0, 1))

    def test_set_state_rejected(self, tmp_path):
        env = _make_env(tmp_path)
        with pytest.raises(NotImplementedError, match="cannot accept an injected head field"):
            env.set_state(np.ones(25, dtype=np.float32))

    def test_set_wells_clears_schedule_and_cursor(self, tmp_path):
        env = _make_env(tmp_path, nper=3, well_schedule={"3,3": [-0.1, -0.2, -0.3]})
        env._period_cursor = 2
        env.build()
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        with patch("subprocess.run", return_value=mock_result):
            head = tmp_path / "mf6_work" / "gwf0" / "head.hds"
            head.parent.mkdir(parents=True, exist_ok=True)
            head.touch()
            env.set_wells({"2,2": -0.2})
        assert env.wells == {"2,2": -0.2}
        assert env.well_schedule == {}
        assert env.period_cursor == 0
