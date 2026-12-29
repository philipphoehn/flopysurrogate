"""Global sensitivity analysis over the unknown vector (roadmap R8.4, area 8).

:meth:`~flopy_surrogate.core.inverse.Calibrator.jacobian` answers a narrow
question: how does the misfit move for a small change around **one** point of the
unknown space?  It cannot say whether an unknown matters at all across its whole
range, and it says nothing about a factor whose effect changes sign.

This module answers that wider question with the Morris elementary-effects
design, implemented against numpy so no new dependency is required:

- the unknown vector is mapped onto the unit hypercube and quantised onto
  ``grid_jump`` levels, so a conductivity in ``1e-9..1e-2`` beside a recharge in
  ``0..1`` becomes comparable;
- one **trajectory** starts at a random interior grid point and then moves a
  single factor at a time, recording the response after each move;
- the effect of the moved factor is the response change divided by the step,
  ``EE = (f(x_new) - f(x_old)) / delta`` with ``delta = 1 / (grid_jump - 1)``,
  so a reported effect is per unit of the factor's own bounded range.

Aggregating those effects over trajectories yields three measures per factor.
All three are reported rather than one, because each hides what the others show:

``mu``
    The signed mean effect.  It carries sign, not magnitude: a step
    direction is drawn at random, so for ``3 * x[0] - 2 * x[3]`` over a
    range of 2 the measured ``mu`` was ``[-0.48, 0, 0, 0.48]`` although
    the true coefficients are 3 and -2.  Ranking on ``mu`` alone can
    hide a factor that matters.
``sigma``
    The spread of the effects.  A large ``sigma`` beside a small ``mu`` is the
    signature of non-linearity or of an interaction with another factor.
``mu_star``
    The mean absolute effect.  For a linear response it recovers
    ``|coefficient| * (upper - lower)`` exactly: the same
    ``3 * x[0] - 2 * x[3]`` gave ``[6, 0, 0, 4]`` at every ``grid_jump``
    and trajectory count tried, with no sampling noise.
    :attr:`GlobalSensitivityResult.ranking` uses this measure for that
    reason.

Scope limits stated plainly
---------------------------
- **One scalar output per evaluation.**  The runner must return a single finite
  number, or the caller must name which element of a vector response to track
  with ``output_index``.  A vector response is never silently reduced, so an
  aggregate cannot stand in for a variable the caller meant to study.
- **No interaction decomposition.**  A large ``sigma`` says the effect depends on
  something other than this factor.  It does not say which; separating main
  effects from interactions is a Sobol or variance-based job this module does
  not claim.
- **Sampled, not exhaustive.**  Effects are estimated from ``n_trajectories``
  walks, so the measures move when the seed moves.
- **Local to the bounds given.**  Effects are in normalised units, which is what
  makes factors comparable and what makes them untranslatable to physical units
  without the caller's own bounds.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from flopy_surrogate.core.inverse import CalibrationSpace

logger = logging.getLogger(__name__)

__all__ = [
    "GlobalSensitivityAnalyzer",
    "GlobalSensitivityResult",
    "sensitivity_morris",
]

_MIN_GRID_JUMP = 3
_MAX_TRAJECTORIES = 5000
_DEFAULT_TRAJECTORIES = 10


def _factor_names(calibration: CalibrationSpace) -> tuple[str, ...]:
    """Return one label per unknown cell, in unknown-vector order.

    Parameters
    ----------
    calibration : CalibrationSpace
        Space whose unknown vector is being sampled.

    Returns
    -------
    tuple of str
        Labels of the form ``"<variable>[<cell within the variable>]``.
    """
    names: list[str] = []
    for name, free, _state in calibration.spans():
        for position in range(free.start, free.stop):
            names.append(f"{name}[{position - free.start}]")
    return tuple(names)


@dataclass
class GlobalSensitivityResult:
    """Elementary-effect measures for one factor per unknown cell.

    Parameters
    ----------
    names : sequence of str
        Factor labels, in unknown-vector order.
    mu : array-like
        Signed mean effect per factor.
    sigma : array-like
        Spread of the effects per factor.
    mu_star : array-like
        Mean absolute effect per factor.
    n_trajectories : int
        Number of Morris walks that produced the measures.
    grid_jump : int
        Number of levels the unit interval was quantised onto.
    seed : int
        Seed the sampler's generator was built with, so a run repeats.
    n_evaluations : int
        Model evaluations spent, one per trajectory base point included.

    Raises
    ------
    ValueError
        On no factors, a ragged factor table, a non-finite measure, a negative
        ``sigma``, or a count that is not a positive integer.

    Examples
    --------
    >>> result = GlobalSensitivityResult(
    ...     ["k[0]", "k[1]"], [1.0, -1.0], [0.5, 0.5], [1.0, 1.0],
    ...     n_trajectories=4, grid_jump=10, seed=0, n_evaluations=24,
    ... )
    >>> result.size
    2
    >>> result.names
    ('k[0]', 'k[1]')
    >>> rebuilt = GlobalSensitivityResult.from_dict(result.to_dict())
    >>> rebuilt.names == result.names and rebuilt.seed == result.seed
    True
    >>> top_pair = result.ranking[0]
    >>> top_pair[0]
    'k[0]'
    """

    names: tuple[str, ...]
    mu: np.ndarray
    sigma: np.ndarray
    mu_star: np.ndarray
    n_trajectories: int
    grid_jump: int
    seed: int
    n_evaluations: int

    def __post_init__(self) -> None:
        self.names = tuple(str(name) for name in self.names)
        self.mu = np.asarray(self.mu, dtype=np.float64).reshape(-1)
        self.sigma = np.asarray(self.sigma, dtype=np.float64).reshape(-1)
        self.mu_star = np.asarray(self.mu_star, dtype=np.float64).reshape(-1)
        if not self.names:
            raise ValueError("GlobalSensitivityResult: no factors to report")
        if not (self.mu.size == self.sigma.size == self.mu_star.size == len(self.names)):
            raise ValueError(
                "GlobalSensitivityResult: ragged factor table, got "
                f"{len(self.names)} names, {self.mu.size} mu, "
                f"{self.sigma.size} sigma and {self.mu_star.size} mu_star"
            )
        for label, values in (
            ("mu", self.mu),
            ("sigma", self.sigma),
            ("mu_star", self.mu_star),
        ):
            if not np.all(np.isfinite(values)):
                raise ValueError(f"GlobalSensitivityResult: {label} is not finite")
        if np.any(self.sigma < 0.0):
            raise ValueError("GlobalSensitivityResult: sigma contains a negative value")
        for label, value in (
            ("n_trajectories", self.n_trajectories),
            ("n_evaluations", self.n_evaluations),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    f"GlobalSensitivityResult: {label} must be a positive "
                    f"integer, got {value!r}"
                )

    @property
    def size(self) -> int:
        """Number of factors reported."""
        return len(self.names)

    @property
    def ranking(self) -> tuple[tuple[str, float], ...]:
        """Return ``(factor, mu_star)`` pairs, most influential first.

        Ties break on the factor label, so two runs over the same seed and
        model cannot report the same table in two different orders.

        Returns
        -------
        tuple of tuple
            One ``(name, mu_star)`` pair per factor.
        """
        pairs = [(str(name), float(value)) for name, value in zip(self.names, self.mu_star)]
        return tuple(sorted(pairs, key=lambda pair: (-pair[1], pair[0])))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly description of the measures.

        Returns
        -------
        dict
            A payload :meth:`from_dict` rebuilds exactly.
        """
        return {
            "names": [str(name) for name in self.names],
            "mu": [float(value) for value in self.mu],
            "sigma": [float(value) for value in self.sigma],
            "mu_star": [float(value) for value in self.mu_star],
            "n_trajectories": int(self.n_trajectories),
            "grid_jump": int(self.grid_jump),
            "seed": int(self.seed),
            "n_evaluations": int(self.n_evaluations),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GlobalSensitivityResult:
        """Rebuild measures from :meth:`to_dict` output.

        Parameters
        ----------
        payload : dict
            A previously produced description.

        Returns
        -------
        GlobalSensitivityResult
            The rebuilt measures.

        Raises
        ------
        KeyError
            If a required key is missing.
        """
        return cls(
            tuple(payload["names"]),
            payload["mu"],
            payload["sigma"],
            payload["mu_star"],
            payload["n_trajectories"],
            payload["grid_jump"],
            payload["seed"],
            payload["n_evaluations"],
        )


class GlobalSensitivityAnalyzer:
    """Rank every unknown by Morris elementary effects.

    Parameters
    ----------
    calibration : CalibrationSpace
        Space defining the unknown vector and its bounds.
    runner : callable
        Maps an unknown vector of length ``calibration.size`` to one response.
        A misfit is the usual choice, for example
        ``lambda vector: calibrator.misfit(vector)``.
    grid_jump : int, optional
        Levels the unit interval is quantised onto.  At least ``3``, because
        two levels leave no interior point for a step to start from.  Default
        ``10``.
    n_trajectories : int, optional
        Number of Morris walks.  Default ``10``.  Each walk costs
        ``size + 2`` evaluations.
    seed : int, optional
        Seed for this sampler's own generator.  Default ``0``.  Global RNG
        state is never touched, so analysing cannot change a later training
        run.
    output_index : int, optional
        Which element of a vector response to track.  ``None`` (the default)
        requires the runner to return a single scalar.

    Raises
    ------
    TypeError
        If *calibration* is not a :class:`CalibrationSpace` or *runner* is not
        callable.
    ValueError
        On an integer argument outside its documented range.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.inverse import CalibrationSpace, FreeParameter
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("k", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> calibration = CalibrationSpace(space, [FreeParameter("k", -1.0, 1.0)])
    >>> def response(vector):
    ...     return float(np.sum(vector) + 10.0 * vector[2])
    >>> analysis = GlobalSensitivityAnalyzer(
    ...     calibration, response, grid_jump=4, n_trajectories=2, seed=0,
    ... )
    >>> analysis.size
    4
    >>> result = analysis.run()
    >>> result.n_evaluations
    12
    >>> result.names
    ('k[0]', 'k[1]', 'k[2]', 'k[3]')
    >>> result.ranking[0]
    ('k[2]', 22.0)
    >>> int(result.mu_star.argmax())
    2
    """

    def __init__(
        self,
        calibration: CalibrationSpace,
        runner: Callable[[Any], Any],
        *,
        grid_jump: int = 10,
        n_trajectories: int | None = None,
        seed: int = 0,
        output_index: int | None = None,
    ) -> None:
        if not isinstance(calibration, CalibrationSpace):
            raise TypeError(
                "GlobalSensitivityAnalyzer: expected a CalibrationSpace, got "
                f"{type(calibration).__name__}"
            )
        if not callable(runner):
            raise TypeError(
                f"GlobalSensitivityAnalyzer: runner must be callable, got "
                f"{type(runner).__name__}"
            )
        if isinstance(grid_jump, bool) or not isinstance(grid_jump, int):
            raise ValueError(
                f"GlobalSensitivityAnalyzer: grid_jump must be an integer, "
                f"got {grid_jump!r}"
            )
        if grid_jump < _MIN_GRID_JUMP:
            raise ValueError(
                "GlobalSensitivityAnalyzer: grid_jump must be at least "
                f"{_MIN_GRID_JUMP}, got {grid_jump}"
            )
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(
                f"GlobalSensitivityAnalyzer: seed must be an integer, got {seed!r}"
            )
        if seed < 0:
            raise ValueError(
                f"GlobalSensitivityAnalyzer: seed must be non-negative, got {seed}"
            )
        if output_index is not None:
            if isinstance(output_index, bool) or not isinstance(output_index, int):
                raise ValueError(
                    "GlobalSensitivityAnalyzer: output_index must be an integer, "
                    f"got {output_index!r}"
                )
            if output_index < 0:
                raise ValueError(
                    "GlobalSensitivityAnalyzer: output_index must be "
                    f"non-negative, got {output_index}"
                )
        if n_trajectories is None:
            n_trajectories = _DEFAULT_TRAJECTORIES
        if isinstance(n_trajectories, bool) or not isinstance(n_trajectories, int):
            raise ValueError(
                "GlobalSensitivityAnalyzer: n_trajectories must be an integer, "
                f"got {n_trajectories!r}"
            )
        if n_trajectories < 1:
            raise ValueError(
                f"GlobalSensitivityAnalyzer: n_trajectories must be at least 1, "
                f"got {n_trajectories}"
            )
        if n_trajectories > _MAX_TRAJECTORIES:
            raise ValueError(
                "GlobalSensitivityAnalyzer: n_trajectories is capped at "
                f"{_MAX_TRAJECTORIES} to bound model cost, got {n_trajectories}"
            )

        self._calibration = calibration
        self._runner = runner
        self._grid_jump = int(grid_jump)
        self._n_trajectories = int(n_trajectories)
        self._seed = int(seed)
        self._output_index = output_index
        self._names = _factor_names(calibration)
        self._lower, self._upper = calibration.bounds()
        self._lower = np.asarray(self._lower, dtype=np.float64).reshape(-1)
        self._upper = np.asarray(self._upper, dtype=np.float64).reshape(-1)

    @property
    def calibration(self) -> CalibrationSpace:
        """The unknown space being sampled."""
        return self._calibration

    @property
    def runner(self) -> Callable[[Any], Any]:
        """The response function being sampled."""
        return self._runner

    @property
    def size(self) -> int:
        """Number of factors, one per unknown cell."""
        return int(self._calibration.size)

    @property
    def factor_names(self) -> tuple[str, ...]:
        """Factor labels, in unknown-vector order."""
        return self._names

    @property
    def grid_jump(self) -> int:
        """Levels the unit interval is quantised onto."""
        return self._grid_jump

    @property
    def n_trajectories(self) -> int:
        """Number of Morris walks per run."""
        return self._n_trajectories

    @property
    def seed(self) -> int:
        """Seed this sampler's generator was built with."""
        return self._seed

    @property
    def output_index(self) -> int | None:
        """Tracked element of a vector response, or ``None`` for scalar."""
        return self._output_index

    def _to_vector(self, levels: np.ndarray) -> np.ndarray:
        """Map integer grid levels back onto parameter values.

        Parameters
        ----------
        levels : numpy.ndarray
            Integer levels in ``0 .. grid_jump - 1``.

        Returns
        -------
        numpy.ndarray
            Values inside the unknown bounds, endpoints included.
        """
        span = self._upper - self._lower
        fraction = np.asarray(levels, dtype=np.float64) / float(self._grid_jump - 1)
        return self._lower + fraction * span

    def _response(self, vector: np.ndarray, evaluations: int) -> float:
        """Evaluate the runner and return one finite scalar.

        Parameters
        ----------
        vector : numpy.ndarray
            Unknown vector of length ``size``.
        evaluations : int
            Evaluations already spent, used in error messages.

        Returns
        -------
        float
            The tracked response value.

        Raises
        ------
        ValueError
            If the response has the wrong shape, the index is out of range, or
            the value is not finite.
        """
        raw = np.asarray(self._runner(vector), dtype=np.float64).reshape(-1)
        if self._output_index is None:
            if raw.size != 1:
                raise ValueError(
                    "GlobalSensitivityAnalyzer: runner returned "
                    f"{raw.size} values; pass output_index to choose one, or reduce "
                    "the response to a scalar. A vector response is never "
                    "aggregated silently"
                )
            value = float(raw[0])
        else:
            if self._output_index >= raw.size:
                raise ValueError(
                    "GlobalSensitivityAnalyzer: output_index "
                    f"{self._output_index} is out of range for a response of "
                    f"{raw.size} values"
                )
            value = float(raw[self._output_index])
        if not np.isfinite(value):
            raise ValueError(
                "GlobalSensitivityAnalyzer: runner returned a non-finite "
                f"response at evaluation {evaluations + 1}"
            )
        return value

    def _base_levels(self, rng: np.random.Generator, k: int) -> np.ndarray:
        """Sample one trajectory's starting grid point.

        Interior levels only, so every factor can still be stepped in both
        directions from the base, and neighbouring coordinates avoid sharing a
        level -- the standard Morris guard against two effects cancelling inside
        one walk.  At ``grid_jump == 3`` the interior is a single level, so that
        guard cannot apply and every coordinate takes it.

        Parameters
        ----------
        rng : numpy.random.Generator
            The run's generator.
        k : int
            Number of factors.

        Returns
        -------
        numpy.ndarray
            Base levels, one per factor.
        """
        interior = np.arange(1, self._grid_jump - 1)
        levels = np.empty(k, dtype=np.int64)
        previous = -1
        for position in range(k):
            candidates = interior[interior != previous]
            if candidates.size == 0:
                candidates = interior
            levels[position] = int(candidates[rng.integers(candidates.size)])
            previous = int(levels[position])
        return levels

    def _walk_order(self, rng: np.random.Generator, k: int) -> tuple[int, ...]:
        """Return the ``k + 1`` factor positions this walk perturbs.

        All ``k`` factors in random order, plus one repeated factor: the repeat
        is the usual Morris probe for a two-factor interaction.

        Parameters
        ----------
        rng : numpy.random.Generator
            The run's generator.
        k : int
            Number of factors.

        Returns
        -------
        tuple of int
            Factor positions, one entry per perturbation.
        """
        order = [int(value) for value in rng.permutation(k)]
        order.append(int(rng.integers(k)))
        return tuple(order)

    def run(self) -> GlobalSensitivityResult:
        """Walk the sampled grid and return the elementary-effect measures.

        Each of the ``n_trajectories`` walks costs ``size + 2`` model
        evaluations: one base point, one step per factor and one repeated step.

        Returns
        -------
        GlobalSensitivityResult
            One row per factor with ``mu``, ``sigma`` and ``mu_star``.
            ``sigma`` is the sample spread of that factor's effects; it is 0.0
            when a factor was perturbed only once, because a spread over one
            value is undefined rather than small.

        Raises
        ------
        ValueError
            If the runner returns the wrong number of values, an out-of-range
            index, or a non-finite response.
        """
        k = int(self.size)
        delta = 1.0 / float(self._grid_jump - 1)
        top = self._grid_jump - 1
        rng = np.random.default_rng(self._seed)

        totals = np.zeros(k, dtype=np.float64)
        absolutes = np.zeros(k, dtype=np.float64)
        squares = np.zeros(k, dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        evaluations = 0

        for _ in range(self._n_trajectories):
            levels = self._base_levels(rng, k)
            previous = self._response(self._to_vector(levels), evaluations)
            evaluations += 1

            for position in self._walk_order(rng, k):
                candidate = levels.copy()
                current = int(candidate[position])
                if current <= 0:
                    step = 1
                elif current >= top:
                    step = -1
                else:
                    step = 1 if rng.random() < 0.5 else -1
                candidate[position] += step

                vector = self._to_vector(candidate)
                response = self._response(vector, evaluations)
                evaluations += 1

                effect = (response - previous) / delta
                totals[position] += effect
                absolutes[position] += abs(effect)
                squares[position] += effect * effect
                counts[position] += 1

                levels = candidate
                previous = response

        mu = totals / counts
        variance = np.maximum(squares / counts - mu * mu, 0.0)
        sigma = np.sqrt(variance * counts / np.maximum(counts - 1, 1))

        logger.info(
            "Morris sensitivity: %d factors, %d trajectories, %d evaluations",
            k,
            self._n_trajectories,
            evaluations,
        )

        return GlobalSensitivityResult(
            self._names,
            mu,
            sigma,
            absolutes / counts,
            n_trajectories=self._n_trajectories,
            grid_jump=self._grid_jump,
            seed=self._seed,
            n_evaluations=evaluations,
        )


def sensitivity_morris(
    calibration: CalibrationSpace,
    runner: Callable[[Any], Any],
    *,
    grid_jump: int = 10,
    n_trajectories: int | None = None,
    seed: int = 0,
    output_index: int | None = None,
) -> GlobalSensitivityResult:
    """Run one Morris analysis over *calibration* and return the measures.

    Parameters
    ----------
    calibration : CalibrationSpace
        Space defining the unknown vector and its bounds.
    runner : callable
        Maps an unknown vector of length ``calibration.size`` to one response.
    grid_jump : int, optional
        Levels the unit interval is quantised onto.  Default ``10``.
    n_trajectories : int, optional
        Number of Morris walks.  Default ``10``.
    seed : int, optional
        Seed for this sampler's generator.  Default ``0``.
    output_index : int, optional
        Which element of a vector response to track.  Default ``None``.

    Returns
    -------
    GlobalSensitivityResult
        One row per factor with ``mu``, ``sigma`` and ``mu_star``.

    Raises
    ------
    TypeError
        If *calibration* is not a :class:`CalibrationSpace` or *runner* is not
        callable.
    ValueError
        On an integer argument outside its documented range, or a response the
        tracked element cannot be read from.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.inverse import CalibrationSpace, FreeParameter
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("k", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> calibration = CalibrationSpace(space, [FreeParameter("k", -1.0, 1.0)])
    >>> result = sensitivity_morris(
    ...     calibration, lambda vector: float(vector[2]), n_trajectories=3,
    ... )
    >>> result.size
    4
    >>> result.n_trajectories
    3
    >>> result.n_evaluations
    18
    >>> result.names
    ('k[0]', 'k[1]', 'k[2]', 'k[3]')
    >>> int(result.mu_star.argmax())
    2
    """
    analyzer = GlobalSensitivityAnalyzer(
        calibration,
        runner,
        grid_jump=grid_jump,
        n_trajectories=n_trajectories,
        seed=seed,
        output_index=output_index,
    )
    return analyzer.run()
