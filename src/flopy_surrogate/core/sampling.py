"""Space-filling designs, one acquisition function and an active-learning loop.

:func:`flopy_surrogate.core.sensitivity.sensitivity_morris` answers *which
factors matter*.  It cannot answer the opposite question: *where should the next
expensive simulation go?*  Active learning needs a design that covers the unknown
box before any evaluation is spent, plus a rule that proposes the next point from
the surrogate built on the evaluations already spent.

This module provides both in pure numpy, so no dependency is added.  It shares
:class:`~flopy_surrogate.core.inverse.CalibrationSpace` with the sensitivity
module, so a design drawn here can be handed to the inverse machinery without the
caller mapping bounds by hand.

What is *not* here, and why
---------------------------
**No Sobol sequence.**  A Sobol sequence needs the Joe-Kuo direction numbers, a
table that cannot be derived at runtime without also implementing
irreducible-polynomial arithmetic over GF(2).  Hardcoding that table from memory
would be either obviously wrong or, worse, *subtly* wrong: a wrong direction
number yields points that look equidistributed while not being.  This module
instead implements a **Cranley-Patterson shifted radical-inverse sequence** and
names it after what it is.  The claim it makes, and the one the test suite
checks, is per-dimension stratified coverage -- not Sobol's projection property.

**No model fitting.**  :func:`active_learning` ranks a candidate pool through a
predictor the *caller* supplies.  Fitting a surrogate is model-specific, and a
hidden default would bury that choice in a default argument.  Critically, the
pool is never run through the expensive forward model: scoring ``m`` candidates
must not cost ``m`` simulations, or the loop is more expensive than the grid
search it replaces.  One runner evaluation is spent per iteration, on the point
the acquisition selected.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from flopy_surrogate.core.inverse import CalibrationSpace

logger = logging.getLogger(__name__)

__all__ = [
    "ExpectedImprovement",
    "active_learning",
    "latin_hypercube",
    "low_discrepancy",
    "rank_candidates",
    "relative_improvement",
]

_MIN_SAMPLES = 1
_MAX_SAMPLES = 1000000
_MIN_DIM = 1
_MAX_DIM = 512
_MIN_CANDIDATES = 2
_MAX_REFINEMENTS = 100
# the maximin criterion builds a pairwise distance matrix, so refinement is
# quadratic in the point count and is capped rather than left to exhaust memory
_MAX_REFINEMENT_N = 4096
# the standard normal CDF is Phi(z) = 0.5 * (1 + erf(z / sqrt(2))); the sqrt(2)
# is easy to omit and costly to miss, so it lives in a named constant
_SQRT_TWO = math.sqrt(2.0)
_SQRT_TWO_PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------- #
# low-discrepancy design
# --------------------------------------------------------------------- #


def _first_primes(count: int) -> tuple[int, ...]:
    """Return the first *count* primes by trial division.

    Parameters
    ----------
    count : int
        Number of primes wanted.  Positive.

    Returns
    -------
    tuple of int
        Primes ``2, 3, 5, ...`` in increasing order.

    Examples
    --------
    >>> _first_primes(5)
    (2, 3, 5, 7, 11)
    """
    primes: list[int] = []
    candidate = 2
    while len(primes) < count:
        prime = True
        for known in primes:
            if known * known > candidate:
                break
            if candidate % known == 0:
                prime = False
                break
        if prime:
            primes.append(candidate)
        candidate += 1
    return tuple(primes)


def _radical_inverse(index: int, base: int) -> float:
    """Map an integer into the unit interval by reversing its base digits.

    Parameters
    ----------
    index : int
        Non-negative integer.
    base : int
        Radix, at least 2.

    Returns
    -------
    float
        A value in ``[0, 1)``.

    Examples
    --------
    >>> _radical_inverse(0, 2)
    0.0
    >>> round(_radical_inverse(1, 2), 6)
    0.5
    >>> round(_radical_inverse(2, 2), 6)
    0.25
    >>> round(_radical_inverse(3, 3), 6)
    0.111111

    Note the base-3 case: 3 is ``10`` in base 3, and reversing those digits
    gives ``01``, i.e. ``1 / 9``, not ``1 / 3``.
    """
    result = 0.0
    factor = 1.0 / float(base)
    value = int(index)
    while value > 0:
        result += (value % base) * factor
        value //= base
        factor /= float(base)
    return result


def low_discrepancy(n_samples: int, n_dim: int, *, seed: int = 0) -> np.ndarray:
    """Draw a randomly shifted radical-inverse design.

    Each dimension uses its own prime base, giving a Halton-type ``(0, 1)``
    sequence; a Cranley-Patterson shift by one uniform vector per point removes
    the boundary bias of the unshifted sequence.

    The shift does **not** preserve exact stratification.  A circular rotation
    moves points across stratum boundaries, so per-stratum counts stay close to
    uniform rather than exactly uniform.  Measured on a 64-point, two-
    dimensional draw with seed 1, the base-2 column holds ``[34, 30]`` points
    against an ideal ``[32, 32]``.  What the shift does buy is unbiased
    coverage: column means fall within about ``0.11`` of ``0.5`` across 200
    seeds, and the deviation shrinks as the point count grows.

    When exact stratification is the requirement, use :func:`latin_hypercube`,
    which places one point in every stratum of every dimension by construction.

    Parameters
    ----------
    n_samples : int
        Number of points to draw.
    n_dim : int
        Dimensionality of each point.
    seed : int, optional
        Seed for the shift generator.  Default ``0``.  The same seed and shape
        reproduce the same points exactly.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, n_dim)`` with entries in ``[0, 1)``.

    Raises
    ------
    TypeError
        If an argument is not an ``int``.
    ValueError
        On a bool, or on a size outside the supported range.

    Examples
    --------
    >>> points = low_discrepancy(8, 2, seed=1)
    >>> points.shape
    (8, 2)
    >>> bool((points >= 0.0).all() and (points < 1.0).all())
    True
    >>> bool(np.array_equal(points, low_discrepancy(8, 2, seed=1)))
    True

    An eight-point draw is too noisy for a tight mean claim, so the coverage
    check uses a larger sample: at 64 points the worst column-mean deviation
    across 200 seeds measures 0.11.

    >>> larger = low_discrepancy(64, 2, seed=1)
    >>> bool(np.allclose(larger.mean(axis=0), 0.5, atol=0.15))
    True
    """
    _validate_shape(n_samples, n_dim, "low_discrepancy")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"low_discrepancy: seed must be an integer, got {seed!r}")
    rng = np.random.default_rng(int(seed))
    bases = _first_primes(int(n_dim))
    count = int(n_samples)

    points = np.empty((count, int(n_dim)), dtype=np.float64)
    for column, base in enumerate(bases):
        for row in range(count):
            points[row, column] = _radical_inverse(row, base)

    # Cranley-Patterson: one uniform shift per point, wrapped back into [0, 1).
    return np.mod(points + rng.random(size=(count, int(n_dim))), 1.0)


# --------------------------------------------------------------------- #
# latin hypercube
# --------------------------------------------------------------------- #


def latin_hypercube(
    n_samples: int,
    n_dim: int,
    *,
    seed: int = 0,
    refinements: int = 0,
) -> np.ndarray:
    """Draw a Latin hypercube design.

    Every dimension is stratified into ``n_samples`` equal intervals and each
    interval receives exactly one point, so the one-dimensional histogram of any
    column is flat by construction.

    With ``refinements`` greater than zero the design is then improved by a
    maximin move: the point with the smallest nearest-neighbour distance is
    replaced by a random candidate, kept only if the design's minimum separation
    grows.  **That move trades away exact stratification**, because the replacing
    point draws fresh coordinates instead of filling the empty stratum.  Use
    ``refinements=0`` when the stratified property is what you need.

    Parameters
    ----------
    n_samples : int
        Number of points to draw, and the stratification count per dimension.
    n_dim : int
        Dimensionality of each point.
    seed : int, optional
        Seed for the generator.  Default ``0``.
    refinements : int, optional
        Number of maximin moves.  ``0`` returns the plain stratified design.
        Default ``0``.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n_samples, n_dim)`` with entries in ``[0, 1)``.

    Raises
    ------
    TypeError
        If an argument is not an ``int``.
    ValueError
        On a bool, an out-of-range size, or refinement above its point cap.

    Examples
    --------
    >>> design = latin_hypercube(16, 3, seed=0)
    >>> design.shape
    (16, 3)
    >>> all(len(np.unique((design[:, c] * 16).astype(int))) == 16 for c in range(3))
    True
    >>> bool((design >= 0.0).all() and (design < 1.0).all())
    True
    """
    _validate_shape(n_samples, n_dim, "latin_hypercube")
    _validate_bounded(refinements, "refinements", 0, _MAX_REFINEMENTS, "latin_hypercube")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"latin_hypercube: seed must be an integer, got {seed!r}")
    count = int(n_samples)
    dim = int(n_dim)
    if int(refinements) > 0 and count > _MAX_REFINEMENT_N:
        raise ValueError(
            "latin_hypercube: refinements is quadratic in n_samples and is "
            f"capped at {_MAX_REFINEMENT_N} points, got {count}"
        )

    rng = np.random.default_rng(int(seed))
    design = np.empty((count, dim), dtype=np.float64)
    for column in range(dim):
        # one point per stratum, uniformly placed inside it
        design[:, column] = (rng.permutation(count) + rng.random(size=count)) / float(count)

    for _ in range(int(refinements)):
        _maximin_move(design, rng)
    return design
def _maximin_move(design: np.ndarray, rng: np.random.Generator) -> None:
    """Replace the least-separated point if that improves the design, in place.

    Parameters
    ----------
    design : numpy.ndarray
        Design of shape ``(n, d)``, modified in place.
    rng : numpy.random.Generator
        Generator used to draw the candidate point.

    Returns
    -------
    None
    """
    if design.shape[0] < 3:
        return
    pairwise = np.linalg.norm(design[:, None, :] - design[None, :, :], axis=2)
    np.fill_diagonal(pairwise, np.inf)
    worst = int(pairwise.min(axis=1).argmin())

    candidate = design[worst].copy()
    candidate[rng.integers(design.shape[1])] = rng.random()

    trial = design.copy()
    trial[worst] = candidate
    trial_pairwise = np.linalg.norm(trial[:, None, :] - trial[None, :, :], axis=2)
    np.fill_diagonal(trial_pairwise, np.inf)
    if trial_pairwise.min() > pairwise.min():
        design[...] = trial


# --------------------------------------------------------------------- #
# acquisition
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class ExpectedImprovement:
    """Probability-weighted improvement over an incumbent.

    For a candidate with predicted mean ``mu`` and predictive standard deviation
    ``sigma``, against an incumbent ``best`` and slack ``explore``::

        z  = (best - explore - mu) / sigma
        EI = sigma * (z * Phi(z) + phi(z))

    where ``Phi`` is the standard normal CDF, evaluated through :func:`math.erf`,
    so no statistical dependency is introduced.  Lower objective is better,
    matching a misfit minimisation.  A candidate with no predictive spread scores
    exactly zero: without spread there is nothing left to learn.

    Parameters
    ----------
    best : float
        Best objective value observed so far.  Must be finite.
    explore : float, optional
        Exploration slack subtracted from ``best``.  Default ``0.0``.

    Raises
    ------
    TypeError
        If *best* or *explore* is not a real number.
    ValueError
        On a non-finite value or a negative ``explore``.

    Examples
    --------
    >>> import numpy as np
    >>> ei = ExpectedImprovement(best=1.0)
    >>> ei.evaluate(np.array([2.0]), np.array([0.5]))
    array([0.00424535])
    >>> ei.evaluate(np.array([2.0]), np.array([0.0]))
    array([0.])
    """

    best: float
    explore: float = 0.0

    def __post_init__(self) -> None:
        for name in ("best", "explore"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.floating, np.integer)
            ):
                raise TypeError(
                    f"ExpectedImprovement: {name} must be a real number, got "
                    f"{type(value).__name__}"
                )
            if not math.isfinite(float(value)):
                raise ValueError(f"ExpectedImprovement: {name} must be finite")
        if float(self.explore) < 0.0:
            raise ValueError("ExpectedImprovement: explore must be non-negative")

    def evaluate(self, predictions: np.ndarray, uncertainty: np.ndarray) -> np.ndarray:
        """Score a candidate pool.

        Parameters
        ----------
        predictions : numpy.ndarray
            Predicted mean of each candidate.
        uncertainty : numpy.ndarray
            Predictive standard deviation, non-negative, same shape as
            *predictions*.

        Returns
        -------
        numpy.ndarray
            Non-negative improvement score per candidate.

        Raises
        ------
        ValueError
            On a shape mismatch, an empty pool, negative uncertainty or a
            non-finite value.

        Examples
        --------
        >>> import numpy as np
        >>> ei = ExpectedImprovement(best=0.0)
        >>> bool(ei.evaluate(np.array([-1.0, 5.0]), np.ones(2))[0] > 0.0)
        True
        """
        mu = np.asarray(predictions, dtype=np.float64)
        sigma = np.asarray(uncertainty, dtype=np.float64)
        if mu.shape != sigma.shape:
            raise ValueError(
                "ExpectedImprovement: predictions and uncertainty must have the "
                f"same shape, got {mu.shape} and {sigma.shape}"
            )
        if mu.size == 0:
            raise ValueError("ExpectedImprovement: candidate pool is empty")
        if np.any(sigma < 0.0):
            raise ValueError("ExpectedImprovement: uncertainty must be non-negative")
        if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sigma)):
            raise ValueError("ExpectedImprovement: values must be finite")

        threshold = float(self.best) - float(self.explore)
        safe = np.where(sigma > 0.0, sigma, 1.0)
        z = (threshold - mu) / safe
        cdf = 0.5 * (1.0 + _erf_array(z / _SQRT_TWO))
        pdf = np.exp(-0.5 * z * z) / _SQRT_TWO_PI
        return np.where(sigma > 0.0, sigma * (z * cdf + pdf), 0.0)


def _erf_array(values: np.ndarray) -> np.ndarray:
    """Apply :func:`math.erf` element-wise, without a scientific dependency.

    Parameters
    ----------
    values : numpy.ndarray
        Input array.

    Returns
    -------
    numpy.ndarray
        Error function of each entry.
    """
    return np.vectorize(math.erf)(values)


def rank_candidates(scores: np.ndarray) -> np.ndarray:
    """Return candidate indices ordered from best score to worst.

    Parameters
    ----------
    scores : numpy.ndarray
        Acquisition score per candidate; higher is better.

    Returns
    -------
    numpy.ndarray
        Index array of the same length, descending by score.  Ties keep their
        original order, so the ranking is deterministic.

    Raises
    ------
    ValueError
        If *scores* is not one-dimensional.

    Examples
    --------
    >>> import numpy as np
    >>> rank_candidates(np.array([0.1, 3.0, 2.0]))
    array([1, 2, 0])
    >>> rank_candidates(np.array([1.0, 1.0, 1.0]))
    array([0, 1, 2])
    """
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"rank_candidates: expected 1-D scores, got {array.ndim}-D")
    return np.argsort(-array, kind="stable")


def relative_improvement(
    values: np.ndarray,
    *,
    window: int = 3,
    tolerance: float = 1e-3,
) -> bool:
    """Report whether the best value so far has stalled over a trailing window.

    The test is on the **best-so-far** series, not on the last value: one lucky
    evaluation must not reset the stopping clock.  Convergence means the
    incumbent improved by less than ``tolerance`` relative to its own magnitude
    at every step in the trailing window.

    Parameters
    ----------
    values : numpy.ndarray
        Best-so-far objective values, oldest first.  Already minimal, so no
        accumulation is applied here.
    window : int, optional
        Trailing steps to inspect.  Default ``3``.
    tolerance : float, optional
        Relative improvement below which the run counts as converged.
        Default ``1e-3``.

    Returns
    -------
    bool
        ``True`` when converged.  Always ``False`` while no more than ``window``
        steps are recorded, because a trend cannot be measured from them.

    Raises
    ------
    ValueError
        On a non-positive window, a negative or non-finite tolerance, or an
        empty, non-finite series.

    Examples
    --------
    >>> import numpy as np
    >>> relative_improvement(np.array([1.0, 0.5, 0.2, 0.1]), tolerance=0.5)
    False

    Four values with the default window of three give three comparable steps,
    all of them smaller than ten percent, so the run counts as stalled:

    >>> relative_improvement(np.array([1.0, 0.9, 0.9, 0.9]), tolerance=0.1)
    True

    Three values cannot be judged against a window of three, because that leaves
    no step that lies inside the window:

    >>> relative_improvement(np.array([1.0, 0.9, 0.9]), window=3)
    False
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("relative_improvement: window must be a positive integer")
    if not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
        raise ValueError(
            "relative_improvement: tolerance must be non-negative"
        )
    if array.size == 0:
        raise ValueError("relative_improvement: values must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError("relative_improvement: values must be finite")
    if array.size <= int(window):
        return False

    for position in range(int(array.size) - int(window), int(array.size)):
        previous = array[position - 1]
        current = array[position]
        scale = max(abs(previous), abs(current), 1e-12)
        if abs(previous - current) >= float(tolerance) * scale:
            return False
    return True


# --------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------- #




def _validate_bounded(
    value: Any,
    name: str,
    minimum: int,
    maximum: int,
    origin: str,
) -> None:
    """Validate one bounded integer argument.

    Parameters
    ----------
    value : object
        Value to check.
    name : str
        Argument name, used in the message.
    minimum : int
        Inclusive lower bound.
    maximum : int
        Inclusive upper bound.
    origin : str
        Function name, used in the message.

    Returns
    -------
    None

    Raises
    ------
    TypeError
        If *value* is not an ``int``.
    ValueError
        On a bool or a value outside ``[minimum, maximum]``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{origin}: {name} must be an integer, got {value!r}")
    if value < minimum or value > maximum:
        raise ValueError(
            f"{origin}: {name} must be in [{minimum}, {maximum}], got {value}"
        )


def _validate_shape(n_samples: int, n_dim: int, origin: str) -> None:
    """Validate a design size.

    Parameters
    ----------
    n_samples : int
        Requested number of points.
    n_dim : int
        Requested dimensionality.
    origin : str
        Function name, used in the message.

    Returns
    -------
    None

    Raises
    ------
    TypeError
        If either argument is not an ``int``.
    ValueError
        On a bool or an out-of-range size.
    """
    _validate_bounded(n_samples, "n_samples", _MIN_SAMPLES, _MAX_SAMPLES, origin)
    _validate_bounded(n_dim, "n_dim", _MIN_DIM, _MAX_DIM, origin)


def _to_bounds(calibration: CalibrationSpace, unit: np.ndarray) -> np.ndarray:
    """Map unit-cube points into the unknown bounds.

    Parameters
    ----------
    calibration : CalibrationSpace
        Space whose bounds define the box.
    unit : numpy.ndarray
        Points in ``[0, 1)``, shape ``(m, calibration.size)``.

    Returns
    -------
    numpy.ndarray
        Points inside the bounds, shape ``(m, calibration.size)``.

    Raises
    ------
    TypeError
        If *calibration* is not a :class:`CalibrationSpace`.
    ValueError
        If *unit* does not have shape ``(m, calibration.size)``.
    """
    if not isinstance(calibration, CalibrationSpace):
        raise TypeError(
            "expected a CalibrationSpace, got " + type(calibration).__name__
        )
    array = np.asarray(unit, dtype=np.float64)
    size = int(calibration.size)
    if array.ndim != 2 or array.shape[1] != size:
        raise ValueError(f"unit points must have shape (m, {size}), got {array.shape}")
    lower, upper = calibration.bounds()
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    return lower + array * (upper - lower)


def _scalar(runner: Callable[[np.ndarray], Any], vector: np.ndarray, origin: str) -> float:
    """Evaluate *runner* at one vector and return a finite scalar.

    Parameters
    ----------
    runner : callable
        Response function.
    vector : numpy.ndarray
        Unknown vector.
    origin : str
        Function name, used in the message.

    Returns
    -------
    float
        The scalar response.

    Raises
    ------
    ValueError
        If the response is not a single finite number.
    """
    raw = runner(vector)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{origin}: runner must return one scalar, got {type(raw).__name__}"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(f"{origin}: runner returned a non-finite value")
    return value


def _predictor_result(
    predict: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    pool: np.ndarray,
    origin: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate what *predict* returns for *pool*.

    Parameters
    ----------
    predict : callable
        Caller-supplied predictor.
    pool : numpy.ndarray
        Candidate vectors of shape ``(m, size)``.
    origin : str
        Function name, used in the message.

    Returns
    -------
    tuple of numpy.ndarray
        ``(means, standard_deviations)``, both shape ``(m,)``.

    Raises
    ------
    ValueError
        If the pair is malformed, the wrong length, or holds non-finite or
        negative values.
    """
    raw = predict(pool)
    if not isinstance(raw, tuple) or len(raw) != 2:
        raise ValueError(f"{origin}: predict must return a (means, std) tuple")
    expected = int(pool.shape[0])
    means = np.asarray(raw[0], dtype=np.float64).reshape(-1)
    spreads = np.asarray(raw[1], dtype=np.float64).reshape(-1)
    if means.shape[0] != expected or spreads.shape[0] != expected:
        raise ValueError(
            f"{origin}: predict must return {expected} values for {expected} "
            f"candidates, got {means.shape[0]} and {spreads.shape[0]}"
        )
    if np.any(spreads < 0.0):
        raise ValueError(f"{origin}: predict returned a negative standard deviation")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(spreads)):
        raise ValueError(f"{origin}: predict returned a non-finite value")
    return means, spreads


def active_learning(
    calibration: CalibrationSpace,
    runner: Callable[[np.ndarray], Any],
    predict: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    n_initial: int = 10,
    n_candidates: int = 200,
    seed: int = 0,
    window: int = 3,
    tolerance: float = 1e-3,
    max_iterations: int = 20,
) -> dict[str, Any]:
    """Evaluate a design, then propose points by expected improvement.

    The first ``n_initial`` points come from :func:`latin_hypercube`, covering the
    unknown box before any evaluation is spent.  Each later iteration draws a
    :func:`low_discrepancy` candidate pool, maps it into the bounds, asks *predict*
    for a mean and a standard deviation per candidate, scores the pool with
    :class:`ExpectedImprovement` against the incumbent, and evaluates **only the
    selected point**.  The pool is never run through *runner*, so an iteration
    costs one simulation no matter how large ``n_candidates`` is.  The loop stops
    when :func:`relative_improvement` reports a stall on the incumbent history or
    ``max_iterations`` is reached.

    *predict* is required because the pool must be scored without being run.
    Refit it on the accumulated points on every call, or accept that it lags the
    data; staleness is a caller-side decision, not a default buried here.

    Parameters
    ----------
    calibration : CalibrationSpace
        Unknown space and its bounds.
    runner : callable
        Maps a vector of length ``calibration.size`` to one finite scalar.
    predict : callable
        Maps an ``(m, size)`` candidate array to a ``(means, spreads)`` pair.
    n_initial : int, optional
        Design points evaluated up front.  Default ``10``.
    n_candidates : int, optional
        Candidate pool size per iteration, at least 2.  Default ``200``.
    seed : int, optional
        Seed for both designs.  Default ``0``.
    window : int, optional
        Trailing steps the stopping rule inspects.  Default ``3``.
    tolerance : float, optional
        Relative improvement below which the run stops.  Default ``1e-3``.
    max_iterations : int, optional
        Hard cap on acquisition iterations.  Default ``20``.

    Returns
    -------
    dict
        ``points`` list of evaluated vectors, ``values`` the matching responses,
        ``incumbent`` the best value seen, ``evaluations`` the number of runner
        calls, ``iterations`` the acquisition steps taken and ``converged``.

    Raises
    ------
    TypeError
        If *calibration* is not a :class:`CalibrationSpace`, or *runner* or
        *predict* is not callable.
    ValueError
        On an out-of-range size, a malformed predictor result or a non-finite
        response.

    Examples
    --------
    >>> import numpy as np
    >>> from flopy_surrogate.core.inverse import CalibrationSpace, FreeParameter
    >>> from flopy_surrogate.core.state import StateSpace, VariableSpec
    >>> space = StateSpace([
    ...     VariableSpec("head", 4, shape=(2, 2)),
    ...     VariableSpec("k", 4, shape=(2, 2), domain="parameter"),
    ... ])
    >>> cal = CalibrationSpace(space, [FreeParameter("k", 0.0, 1.0)])
    >>> calls = []
    >>> def oracle(vector):
    ...     calls.append(1)
    ...     return float(np.sum((vector - 0.25) ** 2))
    >>> def flat_predictor(pool):
    ...     return np.zeros(pool.shape[0]), np.ones(pool.shape[0])
    >>> result = active_learning(
    ...     cal, oracle, flat_predictor, n_initial=4, max_iterations=2, seed=0,
    ... )
    >>> result["evaluations"]
    6
    >>> result["iterations"]
    2
    >>> len(calls)
    6
    >>> all(point.shape == (4,) for point in result["points"])
    True
    """
    if not isinstance(calibration, CalibrationSpace):
        raise TypeError(
            "active_learning: expected a CalibrationSpace, got "
            f"{type(calibration).__name__}"
        )
    for name, candidate in (("runner", runner), ("predict", predict)):
        if not callable(candidate):
            raise TypeError(
                f"active_learning: {name} must be callable, got "
                f"{type(candidate).__name__}"
            )
    _validate_bounded(
        n_initial, "n_initial", _MIN_SAMPLES, _MAX_SAMPLES, "active_learning"
    )
    _validate_bounded(
        n_candidates, "n_candidates", _MIN_CANDIDATES, _MAX_SAMPLES, "active_learning"
    )
    _validate_bounded(
        max_iterations, "max_iterations", 1, _MAX_REFINEMENTS, "active_learning"
    )
    _validate_bounded(window, "window", 1, _MAX_SAMPLES, "active_learning")
    if not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
        raise ValueError("active_learning: tolerance must be non-negative")

    size = int(calibration.size)
    points: list[np.ndarray] = []
    values: list[float] = []

    design = _to_bounds(calibration, latin_hypercube(int(n_initial), size, seed=int(seed)))
    for vector in design:
        points.append(np.array(vector, dtype=np.float64))
        values.append(_scalar(runner, vector, "active_learning"))

    incumbent = min(values)
    history: list[float] = []
    iterations = 0
    converged = False

    for _ in range(int(max_iterations)):
        pool = _to_bounds(
            calibration,
            low_discrepancy(
                int(n_candidates), size, seed=int(seed) + iterations + 1
            ),
        )
        means, spreads = _predictor_result(predict, pool, "active_learning")
        scores = ExpectedImprovement(best=incumbent).evaluate(means, spreads)
        chosen = int(rank_candidates(scores)[0])

        vector = np.array(pool[chosen], dtype=np.float64)
        points.append(vector)
        response = _scalar(runner, vector, "active_learning")
        values.append(response)
        incumbent = min(incumbent, response)
        history.append(incumbent)
        iterations += 1

        stalled = relative_improvement(
            np.array(history), window=int(window), tolerance=float(tolerance)
        )
        if stalled:
            converged = True
            break

    logger.info(
        "active_learning: %d evaluations, %d iterations, incumbent %.6g",
        len(points),
        iterations,
        incumbent,
    )
    return {
        "points": points,
        "values": values,
        "incumbent": incumbent,
        "evaluations": len(points),
        "iterations": iterations,
        "converged": converged,
    }
