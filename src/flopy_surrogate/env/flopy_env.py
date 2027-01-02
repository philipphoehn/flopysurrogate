"""Environment wrapper around a real flopy MODFLOW-2005 (``mf2005``) model.

This module talks to **flopy 3.x** the way flopy actually works: the model is a
:class:`flopy.modflow.Modflow` object, packages are reached with
:meth:`flopy.modflow.Modflow.get_package`, stresses are mutated on the package
(``wel.stress_period_data = {...}``) and pushed to disk with
:meth:`flopy.modflow.Modflow.write_input` before
:meth:`flopy.modflow.Modflow.run_model` executes the binary.  Heads are read
back from the ``*.hds`` file with :class:`flopy.utils.HeadFile`.

Honest semantics
---------------
MODFLOW-2005 integrates the flow equation from its stresses and initial
conditions; it does not accept an externally computed head field.  Therefore:

* :meth:`FloPyGroundwaterEnv.set_state` raises :exc:`NotImplementedError`
  instead of silently discarding the array.
* :meth:`FloPyGroundwaterEnv.step` advances the *stress-period cursor* and
  re-solves.  Every call costs one full transient solve.  If every stress period
  carries the same well rate the periods are identical by construction, so the
  returned fields are identical -- that is a property of the model definition,
  not of this wrapper.  Use :meth:`set_well_schedule` for a genuine time series.
* :meth:`FloPyGroundwaterEnv.get_state` reads a record MODFLOW actually wrote.

Example
-------
>>> env = FloPyGroundwaterEnv(model=mf)          # doctest: +SKIP
>>> env.set_wells({"5,5": -1.0})                 # doctest: +SKIP
>>> heads = env.step(n=1)                         # doctest: +SKIP
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["FloPyGroundwaterEnv", "find_mf2005_binary"]

ENV_VAR = "FLOPY_SURROGATE_MF2005"

#: Locations probed last, only for convenience on development machines.
#: World-writable directories (e.g. ``/tmp``) are deliberately excluded:
#: probing them for an executable lets any local user plant a binary that
#: would then be executed with this process' privileges.
#: Bandit B108 - see project_management/SECURITY_AUDIT.md section 3.2.
_KNOWN_LOCATIONS = (
    "/usr/local/bin/mf2005",
    "/opt/flopyarcade/simulators/linux/mf2005",
)

_WELL_KEY_RE = re.compile(r"^well_(\d+)\s*,\s*(\d+)$", re.IGNORECASE)


def find_mf2005_binary(explicit: str | None = None) -> str:
    """Locate a MODFLOW-2005 executable.

    Resolution order: *explicit* argument, the ``FLOPY_SURROGATE_MF2005``
    environment variable, ``mf2005`` on ``PATH``, then a few well-known
    development locations.

    Parameters
    ----------
    explicit : str, optional
        Explicit path to the executable; highest priority.

    Returns
    -------
    str
        Absolute-ish path to an executable file.

    Raises
    ------
    RuntimeError
        If no executable can be found.  The message lists every probe so the
        user knows what to set.
    """
    probed: list[Path] = []
    if explicit:
        probed.append(Path(explicit).expanduser())
    env_val = os.environ.get(ENV_VAR)
    if env_val:
        probed.append(Path(env_val).expanduser())
    on_path = shutil.which("mf2005")
    if on_path:
        probed.append(Path(on_path))
    for loc in _KNOWN_LOCATIONS:
        probed.append(Path(loc).expanduser())

    for cand in probed:
        if cand.is_file() and os.access(str(cand), os.X_OK):
            logger.debug("using mf2005 binary %s", cand)
            return str(cand)

    raise RuntimeError(
        "No MODFLOW-2005 (mf2005) executable found. Set the "
        f"{ENV_VAR} environment variable or install mf2005 on PATH. "
        f"Probed: {[str(p) for p in probed]}"
    )


class FloPyGroundwaterEnv:
    """Expose a flopy MODFLOW-2005 model as a stepping head-field environment.

    Parameters
    ----------
    model : flopy.modflow.Modflow
        A flopy model object.  It must carry a structured DIS package; a WEL
        package is required for pumping-rate sweeps and an LPF (or equivalent)
        package for ``K`` sweeps.
    nsteps_per_rebase : int
        Default number of stress periods advanced per :meth:`step` call.
    exe_name : str, optional
        Explicit ``mf2005`` executable path.  When omitted it is resolved with
        :func:`find_mf2005_binary` and written into the model via
        ``model.exe_name``.
    verify : bool
        Verify after every solve that the head file contains the expected number
        of records, instead of trusting the solver exit status alone.

    Notes
    -----
    The wrapper never mutates the head field itself; heads always come from the
    ``*.hds`` file MODFLOW writes.
    """

    def __init__(
        self,
        model: Any,
        nsteps_per_rebase: int = 1,
        *,
        exe_name: str | None = None,
        verify: bool = True,
    ) -> None:
        if nsteps_per_rebase < 1:
            raise ValueError(f"nsteps_per_rebase must be >= 1, got {nsteps_per_rebase}")
        self.model = model
        self.nsteps_per_rebase = int(nsteps_per_rebase)
        self.verify = bool(verify)
        self._period_cursor = -1
        self._rates: dict[tuple[int, int], list[float]] = {}

        self._apply_exe_name(exe_name)

        # record the well rates the user configured on the package itself
        self._sync_rates_from_model()

    # ------------------------------------------------------------------ #
    # executable resolution
    # ------------------------------------------------------------------ #
    def _apply_exe_name(self, explicit: str | None) -> None:
        """Point the flopy model at a resolvable ``mf2005`` executable.

        An explicit path is honoured strictly: an unresolvable value raises.
        Implicit resolution is best effort, so a model whose caller already set
        ``exe_name`` (or which points at a custom binary) is never clobbered.
        """
        if explicit is not None:
            self.model.exe_name = find_mf2005_binary(explicit)
            return
        try:
            self.model.exe_name = find_mf2005_binary(None)
        except RuntimeError as exc:
            logger.debug("no mf2005 executable found; using the model's own setting: %s", exc)

    # ------------------------------------------------------------------ #
    # package access
    # ------------------------------------------------------------------ #
    def _pkg(self, name: str) -> Any:
        """Return a flopy package by name, or ``None`` when absent."""
        try:
            return self.model.get_package(name)
        except Exception:
            return None

    @property
    def dis(self) -> Any:
        """Structured discretization package (required)."""
        dis = self._pkg("dis")
        if dis is None:
            raise ValueError(
                "FloPyGroundwaterEnv requires a flopy model with a structured "
                "DIS package (nlay/nrow/ncol/nper)."
            )
        return dis

    @property
    def wel(self) -> Any:
        """WEL package (required for pumping-rate parameters)."""
        return self._pkg("wel")

    @property
    def nlay(self) -> int:
        return int(self.dis.nlay)

    @property
    def nrow(self) -> int:
        return int(self.dis.nrow)

    @property
    def ncol(self) -> int:
        return int(self.dis.ncol)

    @property
    def nper(self) -> int:
        return int(self.dis.nper)

    @property
    def ncells(self) -> int:
        return self.nlay * self.nrow * self.ncol

    @property
    def period_cursor(self) -> int:
        """0-based stress period returned by the last :meth:`step`."""
        return max(self._period_cursor, 0)

    @staticmethod
    def _rows_of(arr: Any) -> list[tuple[int, int, int, float]]:
        """Normalise a flopy WEL stress array into ``(layer, row, col, rate)``.

        flopy stores ``stress_period_data`` as a **structured** array with the
        fields ``k``, ``i``, ``j`` and ``flux`` (0-based ``i``/``j``), so the
        record layout must be read by name rather than by position.
        """
        arr = np.atleast_1d(np.asarray(arr))
        rows: list[tuple[int, int, int, float]] = []
        if arr.dtype.names:
            for rec in arr:
                rows.append((int(rec["k"]), int(rec["i"]), int(rec["j"]), float(rec["flux"])))
            return rows
        if arr.size == 0:
            return rows
        arr = np.asarray(arr).reshape(-1, 4)
        for row in arr:
            rows.append((int(row[0]), int(row[1]), int(row[2]), float(row[3])))
        return rows

    def _sync_rates_from_model(self) -> None:
        """Seed :attr:`_rates` from whatever the WEL package already holds.

        When several stress periods carry different rates for one well the
        first period wins; use :meth:`set_well_schedule` to control the
        time series explicitly.
        """
        wel = self.wel
        spd = getattr(wel, "stress_period_data", None)
        if spd is None:
            return
        # flopy exposes ``stress_period_data`` as an ``MfList``: it is *not* a
        # ``dict`` (it has no ``keys()``) and iterating it never terminates,
        # because ``__getitem__`` with an int is a *time* lookup.  The records
        # are therefore read through the ``data`` mapping only.
        data = getattr(spd, "data", None)
        if isinstance(data, dict):
            items = sorted(data.items())
        elif isinstance(spd, dict):
            items = sorted(spd.items())
        elif isinstance(spd, np.ndarray) and spd.size:
            items = [(0, spd)]
        else:  # pragma: no cover - exotic flopy structures
            return
        for _sp, arr in items:
            for _k, irow, icol, q in self._rows_of(arr):
                self._rates.setdefault((int(irow), int(icol)), [q] * self.nper)
        logger.debug("seeded well rates: %s", {k: v for k, v in self._rates.items()})

    # ------------------------------------------------------------------ #
    # stress control
    # ------------------------------------------------------------------ #
    def set_wells(self, wells: dict[str, float]) -> None:
        """Set one pumping rate per well for *every* stress period.

        Parameters
        ----------
        wells : dict[str, float]
            Mapping ``"row,col"`` (1-based) to a rate in model volume units
            (negative = pumping).
        """
        parsed = {self._parse_key(k): float(v) for k, v in wells.items()}
        self._rates = {k: [v] * self.nper for k, v in parsed.items()}
        self._period_cursor = -1
        self._write_inputs()
        self._run()

    def set_well_schedule(self, well_schedule: dict[str, list[float]]) -> None:
        """Install a per-stress-period pumping-rate time series.

        Rates shorter than the number of stress periods are padded with their
        last entry; longer lists are truncated.  This is what makes
        :meth:`step` advance through genuinely different model states.

        Parameters
        ----------
        well_schedule : dict[str, list[float]]
            Mapping ``"row,col"`` (1-based) to one rate per stress period.
        """
        self._rates = {
            self._parse_key(k): self._fit_period([float(v) for v in vals])
            for k, vals in well_schedule.items()
        }
        self._period_cursor = -1
        self._write_inputs()
        self._run()

    def _fit_period(self, values: list[float]) -> list[float]:
        if not values:
            return [0.0] * self.nper
        if len(values) >= self.nper:
            return list(values[: self.nper])
        return list(values) + [values[-1]] * (self.nper - len(values))

    @staticmethod
    def _parse_key(key: str) -> tuple[int, int]:
        """Convert ``"row,col"`` (1-based) to a 0-based ``(row, col)`` tuple."""
        parts = str(key).replace(" ", "").split(",")
        if len(parts) != 2:
            raise ValueError(f"well key '{key}' must look like 'row,col'")
        try:
            row, col = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"well key '{key}' must contain integers") from exc
        if not (1 <= row and 1 <= col):
            raise ValueError(f"well key '{key}' must be 1-based positive indices")
        return (row - 1, col - 1)

    def _spd(self) -> dict[int, np.ndarray]:
        """Build the flopy ``stress_period_data`` dict from :attr:`_rates`.

        flopy's ``stress_period_data`` rows are ``[layer, row, col, rate]``
        with **0-based** indices, and flopy writes the 1-based MODFLOW input
        itself.  Public well keys are 1-based, so :meth:`_parse_key` has
        already removed that offset and no further shift happens here.
        """
        spd: dict[int, np.ndarray] = {}
        for sp in range(self.nper):
            rows = []
            for (irow, icol), rates in sorted(self._rates.items()):
                q = float(rates[sp]) if sp < len(rates) else float(rates[-1])
                rows.append([0, irow, icol, q])
            spd[sp] = np.asarray(rows, dtype=np.float64)
        return spd

    def _write_inputs(self) -> None:
        """Push stresses and per-period output control to disk."""
        wel = self.wel
        if wel is None:
            raise ValueError("a WEL package is required to control pumping rates")
        wel.stress_period_data = self._spd()
        self._apply_oc_output()
        self.model.write_input()

    def _apply_oc_output(self) -> None:
        """Ask flopy's OC6 package to save the head of every stress period.

        flopy emits the ``period N step M`` block list from the OC6 package's
        own ``stress_period_data`` (keyed by the 0-based ``(kper, kstp)``
        pair), so it must be set on the package *before* ``write_input``.
        Editing the written files afterwards corrupts the model: the block
        list belongs in the OC6 package file, never in the name file.

        Without a block per period flopy only saves ``period 1`` and the head
        file holds a single record, which would make :meth:`step` unable to
        advance.
        """
        oc = self._pkg("oc")
        if oc is None:
            logger.warning(
                "model %r has no OC6 package; MODFLOW will only save output "
                "for the first stress period", self.model.name,
            )
            return
        oc.stress_period_data = {(sp, 0): ["save head"] for sp in range(self.nper)}

    # ------------------------------------------------------------------ #
    # solving and state access
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        """Run ``mf2005`` and verify that it produced the expected records."""
        result = self.model.run_model(silent=True)
        # flopy's ``run_model`` returns ``(success, stdout_lines)``: the first
        # element is *True* for a normal termination, so a falsy value is the
        # failure signal (an earlier revision inverted this and warned on every
        # successful solve).
        ok = bool(result[0]) if isinstance(result, (tuple, list)) else True
        if not ok:
            logger.warning("mf2005 reported a failed run; verifying output files")
        self._verify_output()

    def _hds_path(self) -> Path:
        return Path(self.model.model_ws) / f"{self.model.name}.hds"

    def _verify_output(self) -> None:
        if not self.verify:
            return
        hds = self._hds_path()
        if not hds.is_file() or hds.stat().st_size == 0:
            raise RuntimeError(
                f"MODFLOW-2005 produced no head file at {hds}; "
                "check the solver settings in {0}".format(self.model.name)
            )
        from flopy.utils import HeadFile

        n_records = len(HeadFile(str(hds)).get_times())
        if n_records < 1:
            raise RuntimeError(f"head file {hds} contains no time records")
        if self.nper > 1 and n_records < self.nper:
            logger.warning(
                "head file %s holds %d records for %d stress periods",
                hds,
                n_records,
                self.nper,
            )

    def get_state(self, period: int | None = None) -> np.ndarray:
        """Return a head field MODFLOW actually wrote, as flat float32.

        Parameters
        ----------
        period : int, optional
            0-based head-record index.  Defaults to the current
            :attr:`period_cursor`; out-of-range values are clamped to the
            records present in the head file.
        """
        from flopy.utils import HeadFile

        hds = self._hds_path()
        if not hds.is_file():
            raise RuntimeError(f"no head file at {hds}; call step() or reset() first")
        hf = HeadFile(str(hds))
        n_records = len(hf.get_times())
        if period is None:
            period = self._period_cursor
        period = max(0, min(int(period), n_records - 1))
        data = hf.get_data(kstpkper=(0, period))
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 3:
            data = data[0]
        return data.flatten()

    def set_state(self, state: np.ndarray) -> None:
        """Not supported: MODFLOW solves from stresses, not from a head field.

        An injected head array would be overwritten by the next solve, so this
        method raises rather than pretending to work.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "FloPyGroundwaterEnv cannot accept an injected head field: "
            "MODFLOW-2005 integrates the flow equation from its stresses and "
            "initial conditions. Advance time with step(n), or change the "
            "forcing with set_wells()/set_well_schedule()."
        )

    def step(self, n: int | None = None) -> np.ndarray:
        """Advance the simulation by *n* stress periods and return the heads.

        MODFLOW-2005 solves the entire transient sequence in one call, so each
        :meth:`step` rewrites the per-period stresses, the output-control file
        and re-runs the solver; the cost is one full solve per call.  When a
        :meth:`set_well_schedule` time series is installed the periods differ
        and the cursor moves forward; with a constant schedule every period is
        identical and the returned fields are necessarily identical.

        Parameters
        ----------
        n : int, optional
            Number of stress periods to advance.  Defaults to
            :attr:`nsteps_per_rebase`.

        Raises
        ------
        ValueError
            If *n* is smaller than 1.
        """
        n = self.nsteps_per_rebase if n is None else int(n)
        if n < 1:
            raise ValueError(f"step(n) requires n >= 1, got {n}")
        self._period_cursor = min(self._period_cursor + n, self.nper - 1)
        self._write_inputs()
        self._run()
        return self.get_state()

    def reset(self) -> np.ndarray:
        """Rewind the period cursor, re-solve and return the first period's heads."""
        self._period_cursor = -1
        self._write_inputs()
        self._run()
        return self.get_state()

    # ------------------------------------------------------------------ #
    # data generation
    # ------------------------------------------------------------------ #
    def generate_dataset(
        self,
        param_ranges: dict[str, tuple[float, float]],
        n_samples: int = 1000,
        seed: int | None = None,
        period: int = 0,
        n_workers: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sweep parameter ranges and collect ``(params, heads)`` pairs.

        Supported keys in *param_ranges*:

        - ``"well_<row>,<col>"`` (1-based): pumping rate of one well.
        - any other key containing ``q``: rate applied to *every* well.
        - any key containing ``k``: uniform hydraulic conductivity of the LPF
          package (ignored with a warning when no LPF package exists).

        Parameters
        ----------
        param_ranges : dict
            Mapping of parameter name to ``(min, max)``.
        n_samples : int
            Number of random draws; each draw costs one MODFLOW solve.
        seed : int, optional
            RNG seed for reproducibility.
        period : int, optional
            Head-record period index to sample.  Default 0 (first period).
        n_workers : int
            Number of parallel worker threads for the per-sample solve loop.
            Uses ``ThreadPoolExecutor`` (not ``ProcessPoolExecutor``) because
            flopy model objects are not picklable and the MODFLOW binary call
            releases the GIL, so threads give real parallelism.  Default 1
            (serial, backward-compatible).

        Returns
        -------
        X, Y : np.ndarray
            Shapes ``(n_samples, n_params)`` and ``(n_samples, n_active_cells)``.
        """
        if n_samples < 0:
            raise ValueError(f"n_samples must be >= 0, got {n_samples}")
        if not param_ranges:
            raise ValueError("param_ranges must not be empty")

        rng = np.random.default_rng(seed)
        keys = sorted(param_ranges)
        for key in keys:
            lo, hi = param_ranges[key]
            if not (lo <= hi):
                raise ValueError(f"param range for '{key}' must satisfy min <= max")
        if n_workers < 1:
            raise ValueError(f"n_workers must be >= 1, got {n_workers}")

        X = np.empty((n_samples, len(keys)), dtype=np.float32)
        Y = np.empty((n_samples, self.ncells), dtype=np.float32)

        logger.info(
            "generate_dataset: starting sweep of %d samples (params: %s)",
            n_samples, list(keys),
        )
        t0 = time.monotonic()
        interval = max(1, n_samples // 10)

        if n_workers == 1:
            for i in range(n_samples):
                params: dict[str, float] = {}
                for j, key in enumerate(keys):
                    lo, hi = param_ranges[key]
                    val = float(rng.uniform(lo, hi))
                    params[key] = val
                    X[i, j] = val
                self._apply_params(params)
                self._write_inputs()
                self._run()
                Y[i] = self.get_state(period=period)
                if (i + 1) % interval == 0 or (i + 1) == n_samples:
                    elapsed = time.monotonic() - t0
                    logger.info(
                        "generate_dataset: %d/%d samples done (%.1fs elapsed)",
                        i + 1, n_samples, elapsed,
                    )
        else:
            # Pre-generate all parameter vectors (deterministic)
            all_params: list[dict[str, float]] = []
            for i in range(n_samples):
                sample_params: dict[str, float] = {}
                for j, key in enumerate(keys):
                    lo, hi = param_ranges[key]
                    val = float(rng.uniform(lo, hi))
                    sample_params[key] = val
                    X[i, j] = val
                all_params.append(sample_params)

            def _solve_one(
                idx: int, params: dict[str, float]
            ) -> tuple[int, np.ndarray]:
                self._apply_params(params)
                self._write_inputs()
                self._run()
                return idx, self.get_state(period=period)

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [
                    pool.submit(_solve_one, i, p) for i, p in enumerate(all_params)
                ]
                for i, fut in enumerate(futures):
                    idx, heads = fut.result()
                    Y[idx] = heads
                    if (i + 1) % interval == 0 or (i + 1) == n_samples:
                        elapsed = time.monotonic() - t0
                        logger.info(
                            "generate_dataset (parallel): %d/%d samples done"
                            " (%.1fs elapsed)",
                            i + 1, n_samples, elapsed,
                        )

        total = time.monotonic() - t0
        logger.info("generate_dataset: complete – %d samples in %.1fs", n_samples, total)
        return X, Y

    def _apply_params(self, params: dict[str, float]) -> None:
        """Apply one parameter vector to the flopy model."""
        wells: dict[str, float] = {}
        uniform_q: float | None = None
        k_value: float | None = None
        unknown_keys: list[str] = []

        for key, val in params.items():
            kl = key.strip().lower()
            match = _WELL_KEY_RE.match(key.strip())
            if match:
                wells[f"{match.group(1)},{match.group(2)}"] = float(val)
            elif "q" in kl:
                uniform_q = float(val)
            elif "k" in kl:
                k_value = float(val)
            else:
                unknown_keys.append(key)

        if unknown_keys:
            raise ValueError(f"Unknown parameter keys: {unknown_keys}")

        # Apply uniform q regardless of whether wells are provided
        if uniform_q is not None:
            if wells:
                wells = {k: uniform_q for k in wells}
            else:
                # Even without explicit wells, create a default set using all active cells
                if self._rates:
                    # Convert tuple keys to 'row,col' string format
                    wells = {f"{k[0] + 1},{k[1] + 1}": uniform_q for k in self._rates.keys()}
                else:
                    # No existing rates; use grid dimensions to create default wells
                    wells = {}
                    for r in range(self.nrow):
                        for c in range(self.ncol):
                            wells[f"{r + 1},{c + 1}"] = uniform_q

        if wells:
            # Merge into existing rates instead of clobbering
            # Use string keys 'row,col' consistently
            current_rates = {}
            for k, v in self._rates.items():
                # Convert tuple keys to 'row,col' string format
                if isinstance(k, tuple):
                    current_rates[f"{k[0] + 1},{k[1] + 1}"] = v
                else:
                    current_rates[k] = v
            for well_key in wells:
                # Already a 'row,col' string from earlier logic
                current_rates[well_key] = [float(wells[well_key])]
            self._rates = {
                self._parse_key(k): self._fit_period(v) for k, v in current_rates.items()
            }

        if k_value is not None:
            lpf = self._pkg("lpf")
            if lpf is None:
                logger.warning("parameter 'K' requested but the model has no LPF package")
            else:
                try:
                    lpf.hk = np.full((self.nlay, self.nrow, self.ncol), k_value, dtype=np.float64)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning("could not set K: %s", exc)

        if not self._rates:
            logger.warning("no well rates configured; the model is unswept")
