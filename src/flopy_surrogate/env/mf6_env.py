"""MF6 file-based environment for surrogate training and inference.

Wraps a MODFLOW 6 simulation that is controlled entirely through
its text-based input files and the ``mf6`` executable.  This avoids
the (currently broken) Python MF6 API in the flopy dev build.

Typical usage::

    env = MF6FileEnv(
        mf6_binary="/path/to/mf6",
        workdir="/tmp/mf6_sim",
        nrow=100, ncol=100,
        delr=10.0, delc=8.0,
        top=50.0, botm=[0.0],
        chd_left_head=50.0,
        chd_right_head=30.0,
        wells={"30,65": -0.5, "70,35": -0.3},
        hk_median=1e-3, hk_sigma=0.8, clay_lens_rows=(45, 55),
        seed=42,
    )
    env.build()
    state = env.get_state()
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class MF6FileEnv:
    """File-based MODFLOW 6 environment.

    Parameters
    ----------
    mf6_binary : str
        Path to the ``mf6`` executable.
    workdir : str
        Working directory where model files and outputs are written.
    nrow, ncol : int
        Grid dimensions.
    delr, delc : float
        Cell sizes in metres.
    top, botm : float, list[float]
        Top elevation and list of layer bottoms.
    chd_left_head, chd_right_head : float
        Constant-head boundary values on the left and right edges.
        Set either to ``None`` to disable that boundary.
    wells : dict[str, float]
        Mapping ``"row,col"`` (1-based) to well rate (m³/s, negative=pumping).
    hk_median, hk_sigma : float
        Log-normal hydraulic conductivity: median value and σ of ln(K).
    clay_lens_rows : tuple[int, int] | None
        If given, rows (1-based, inclusive) where K is reduced by 100×.
    seed : int
        Random seed for the K field.
    nper : int
        Number of stress periods (each = 1 day).
    """

    def __init__(
        self,
        mf6_binary: str,
        workdir: str,
        nrow: int = 100,
        ncol: int = 100,
        delr: float = 10.0,
        delc: float = 8.0,
        top: float = 50.0,
        botm: list[float] | None = None,
        chd_left_head: float | None = 50.0,
        chd_right_head: float | None = 30.0,
        wells: dict[str, float] | None = None,
        hk_median: float = 1e-3,
        hk_sigma: float = 0.8,
        clay_lens_rows: tuple[int, int] | None = (45, 55),
        seed: int = 42,
        nper: int = 1,
        strt: float = 40.0,
    ) -> None:
        self.mf6_binary = mf6_binary
        self.workdir = Path(workdir)
        self.nrow = nrow
        self.ncol = ncol
        self.delr = delr
        self.delc = delc
        self.top = top
        self.botm = botm or [0.0]
        self.chd_left_head = chd_left_head
        self.chd_right_head = chd_right_head
        self.wells = wells or {}
        self.hk_median = hk_median
        self.hk_sigma = hk_sigma
        self.clay_lens_rows = clay_lens_rows
        self.seed = seed
        self.nper = nper
        self.strt = strt

        self._hk: np.ndarray | None = None
        self._solved = False

    # ------------------------------------------------------------------ #
    # K-field generation
    # ------------------------------------------------------------------ #
    def _generate_hk(self) -> np.ndarray:
        """Create the log-normal hydraulic-conductivity field."""
        rng = np.random.default_rng(self.seed)
        ln_k = rng.normal(
            loc=np.log(self.hk_median),
            scale=self.hk_sigma,
            size=(self.nrow, self.ncol),
        )
        hk = np.exp(ln_k)
        if self.clay_lens_rows is not None:
            r0, r1 = self.clay_lens_rows  # 1-based inclusive
            hk[r0 - 1 : r1, :] *= 0.01
        return hk

    # ------------------------------------------------------------------ #
    # file writing
    # ------------------------------------------------------------------ #
    def _ensure_dirs(self) -> None:
        for sub in ("gwf0", "ims", "tdis"):
            (self.workdir / sub).mkdir(parents=True, exist_ok=True)

    def _write_mfsim_nam(self) -> None:
        p = self.workdir / "mfsim.nam"
        p.write_text(
            "BEGIN options\nEND options\n\n"
            "BEGIN timing\n  TDIS6  tdis/tdis\nEND timing\n\n"
            "BEGIN models\n  gwf6  gwf0/gwf0.nam  gwf0\nEND models\n\n"
            "BEGIN exchanges\nEND exchanges\n\n"
            "BEGIN solutiongroup  1\n  ims6  ims/ims  gwf0\nEND solutiongroup  1\n"
        )

    def _write_gwf0_nam(self) -> None:
        lines = [
            "BEGIN options\nEND options\n\n",
            "BEGIN packages\n",
            "  DIS6  gwf0/dis\n",
            "  NPF6  gwf0/npf\n",
            "  IC6   gwf0/ic\n",
        ]
        if self.chd_left_head is not None or self.chd_right_head is not None:
            lines.append("  CHD6  gwf0/chd\n")
        if self.wells:
            lines.append("  WEL6  gwf0/wel\n")
        lines.append("  OC6   gwf0/oc\n")
        lines.append("END packages\n")
        (self.workdir / "gwf0" / "gwf0.nam").write_text("".join(lines))

    def _write_dis(self) -> None:
        p = self.workdir / "gwf0" / "dis"
        nlay = len(self.botm)
        p.write_text(
            "BEGIN options\n  LENGTH_UNITS  meters\nEND options\n\n"
            f"BEGIN dimensions\n  NLAY  {nlay}\n  NROW  {self.nrow}\n  NCOL  {self.ncol}\nEND dimensions\n\n"
            "BEGIN griddata\n"
            f"  delr\n    CONSTANT  {self.delr}\n"
            f"  delc\n    CONSTANT  {self.delc}\n"
            f"  top\n    CONSTANT  {self.top}\n"
            f"  botm  LAYERED\n"
            + "\n".join(f"    CONSTANT  {b}" for b in self.botm)
            + "\nEND griddata\n"
        )

    def _write_npf(self) -> None:
        if self._hk is None:
            self._hk = self._generate_hk()
        p = self.workdir / "gwf0" / "npf"
        nlay = len(self.botm)
        lines = [
            "BEGIN options\nEND options\n\n",
            "BEGIN griddata\n",
            "  icelltype  LAYERED\n",
        ]
        for _ in range(nlay):
            lines.append("    CONSTANT  1\n")
        lines.append("  k  LAYERED\n    INTERNAL\n")
        for _ in range(nlay):
            for i in range(self.nrow):
                lines.append(
                    "  ".join(f"{self._hk[i, j]:.6e}" for j in range(self.ncol))
                    + "\n"
                )
        lines.append("  k33  LAYERED\n    INTERNAL\n")
        for _ in range(nlay):
            for i in range(self.nrow):
                lines.append(
                    "  ".join(f"{self._hk[i, j] * 0.5:.6e}" for j in range(self.ncol))
                    + "\n"
                )
        lines.append("END griddata\n")
        p.write_text("".join(lines))

    def _write_ic(self) -> None:
        p = self.workdir / "gwf0" / "ic"
        p.write_text(
            "BEGIN options\nEND options\n\n"
            "BEGIN griddata\n  strt\n"
            f"    CONSTANT  {self.strt}\nEND griddata\n"
        )

    def _write_chd(self) -> None:
        entries: list[tuple[int, int, float]] = []
        if self.chd_left_head is not None:
            for r in range(1, self.nrow + 1):
                entries.append((r, 1, self.chd_left_head))
        if self.chd_right_head is not None:
            for r in range(1, self.nrow + 1):
                entries.append((r, self.ncol, self.chd_right_head))
        if not entries:
            return
        p = self.workdir / "gwf0" / "chd"
        lines = [
            "BEGIN options\nEND options\n\n",
            f"BEGIN dimensions\n  MAXBOUND  {len(entries)}\nEND dimensions\n\n",
        ]
        for sp in range(1, self.nper + 1):
            lines.append(f"BEGIN period  {sp}\n")
            for row, col, head in entries:
                lines.append(f"  1  {row}  {col}  {head}\n")
            lines.append(f"END period  {sp}\n\n")
        p.write_text("".join(lines))

    def _write_wel(self) -> None:
        if not self.wells:
            return
        p = self.workdir / "gwf0" / "wel"
        lines = [
            "BEGIN options\nEND options\n\n",
            f"BEGIN dimensions\n  MAXBOUND  {len(self.wells)}\nEND dimensions\n\n",
        ]
        for sp in range(1, self.nper + 1):
            lines.append(f"BEGIN period  {sp}\n")
            for key, q in self.wells.items():
                row, col = key.split(",")
                lines.append(f"  1  {row}  {col}  {q}\n")
            lines.append(f"END period  {sp}\n\n")
        p.write_text("".join(lines))

    def _write_oc(self) -> None:
        p = self.workdir / "gwf0" / "oc"
        lines = [
            "BEGIN options\n",
            "  HEAD  FILEOUT  gwf0/head.hds\n",
            "  BUDGET  FILEOUT  gwf0/budget.bud\n",
            "END options\n\n",
        ]
        for sp in range(1, self.nper + 1):
            lines.append(f"BEGIN period  {sp}\n  SAVE  HEAD  ALL\n  SAVE  BUDGET  ALL\nEND period  {sp}\n\n")
        p.write_text("".join(lines))

    def _write_tdis(self) -> None:
        p = self.workdir / "tdis" / "tdis"
        lines = [
            "BEGIN options\n  TIME_UNITS  seconds\nEND options\n\n",
            f"BEGIN dimensions\n  NPER  {self.nper}\nEND dimensions\n\n",
            "BEGIN perioddata\n",
        ]
        for _ in range(self.nper):
            lines.append("  86400.0  1  1.0\n")
        lines.append("END perioddata\n")
        p.write_text("".join(lines))

    def _write_ims(self) -> None:
        p = self.workdir / "ims" / "ims"
        p.write_text(
            "BEGIN options\nEND options\n\n"
            "BEGIN nonlinear\n  OUTER_DVCLOSE  1.0e-7\n  OUTER_MAXIMUM  50\nEND nonlinear\n\n"
            "BEGIN linear\n  INNER_MAXIMUM  1000\n  INNER_DVCLOSE  1.0e-7\n  INNER_RCLOSE  1.0e-7\nEND linear\n"
        )

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def build(self) -> None:
        """Write all MF6 input files into *workdir*."""
        if self.workdir.exists():
            shutil.rmtree(self.workdir)
        self._ensure_dirs()
        self._write_mfsim_nam()
        self._write_gwf0_nam()
        self._write_dis()
        self._write_npf()
        self._write_ic()
        self._write_chd()
        self._write_wel()
        self._write_oc()
        self._write_tdis()
        self._write_ims()
        logger.info("MF6 files written to %s", self.workdir)

    def solve(self) -> None:
        """Run the mf6 executable and verify success."""
        cmd = [self.mf6_binary, "mfsim.nam"]
        result = subprocess.run(
            cmd,
            cwd=str(self.workdir),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"mf6 failed (exit {result.returncode}):\n"
                f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}",
            )
        if not (self.workdir / "gwf0" / "head.hds").exists():
            raise RuntimeError("mf6 completed but head.hds not found")
        self._solved = True
        logger.info("mf6 solved successfully")

    def get_state(self) -> np.ndarray:
        """Return the current head field as a flat float32 vector."""
        from flopy.utils import HeadFile

        hf = HeadFile(str(self.workdir / "gwf0" / "head.hds"))
        data = hf.get_data()
        if data.ndim == 3:
            data = data[0]  # first (only) timestep for steady-state
        return np.asarray(data, dtype=np.float32).flatten()

    def set_state(self, state: np.ndarray) -> None:
        """MF6 is file-based; state is set by rewriting IC and re-solving.

        This is a no-op placeholder – for rebase we simply re-solve.
        """
        pass

    def set_wells(self, wells: dict[str, float]) -> None:
        """Update well rates and re-solve."""
        self.wells = wells
        self._write_gwf0_nam()
        self._write_wel()
        self.solve()

    def step(self, n: int | None = None) -> np.ndarray:
        """Solve (steady-state) and return the state."""
        self.solve()
        return self.get_state()

    def reset(self) -> np.ndarray:
        """Re-solve from scratch."""
        self.solve()
        return self.get_state()

    # ------------------------------------------------------------------ #
    # data generation
    # ------------------------------------------------------------------ #
    def generate_dataset(
        self,
        param_ranges: dict[str, tuple[float, float]],
        n_samples: int = 500,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sweep parameter ranges and collect (input, head) pairs.

        Supported keys in *param_ranges*:

        - ``"well_<row>,<col>"``: rate range for a specific well
        - ``"chd_left"``: head range for the left boundary
        - ``"chd_right"``: head range for the right boundary
        """
        rng = np.random.default_rng(seed)
        X_list: list[np.ndarray] = []
        Y_list: list[np.ndarray] = []

        # Determine the parameter vector layout
        keys = sorted(param_ranges.keys())
        dim = len(keys)

        for i in range(n_samples):
            x = np.empty(dim, dtype=np.float64)
            for j, key in enumerate(keys):
                lo, hi = param_ranges[key]
                val = rng.uniform(lo, hi)
                x[j] = val

            # Apply to env
            if "chd_left" in keys:
                self.chd_left_head = x[keys.index("chd_left")]
            if "chd_right" in keys:
                self.chd_right_head = x[keys.index("chd_right")]

            new_wells: dict[str, float] = {}
            for key in keys:
                if key.startswith("well_"):
                    cell = key[5:]
                    idx = keys.index(key)
                    new_wells[cell] = x[idx]
            if new_wells:
                self.wells = new_wells

            # Rebuild and solve
            self._write_chd()
            self._write_wel()
            self._write_gwf0_nam()
            self.solve()
            y = self.get_state()

            X_list.append(x)
            Y_list.append(y)

            if (i + 1) % 100 == 0:
                logger.info("  data-gen: %d/%d", i + 1, n_samples)

        return np.array(X_list), np.array(Y_list)
