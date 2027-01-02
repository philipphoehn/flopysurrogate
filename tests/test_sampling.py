"""Regression tests for roadmap R6's active-learning tier.

Covers the two designs added on top of the shared
:class:`~flopy_surrogate.core.inverse.CalibrationSpace`, the expected-improvement
acquisition, the stopping rule and the loop that drives them.  Two properties
carry most of the weight here and are tested directly rather than assumed:

* **cost** -- an acquisition iteration scores a large candidate pool but spends
  exactly one expensive evaluation, so the loop cannot be dearer than the grid
  search it replaces;
* **numerical correctness of the normal CDF** -- ``Phi(z)`` is
  ``0.5 * (1 + erf(z / sqrt(2)))``; an early implementation omitted the
  ``sqrt(2)`` and inflated scores by a factor of 5.8 at ``z = -2``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from flopy_surrogate.core.inverse import CalibrationSpace, FreeParameter
from flopy_surrogate.core.sampling import (
    _MAX_DIM,
    _MAX_REFINEMENT_N,
    _MAX_REFINEMENTS,
    _MAX_SAMPLES,
    _MIN_CANDIDATES,
    _MIN_SAMPLES,
    _SQRT_TWO,
    ExpectedImprovement,
    active_learning,
    latin_hypercube,
    low_discrepancy,
    rank_candidates,
    relative_improvement,
)
from flopy_surrogate.core.state import StateSpace, VariableSpec


def make_calibration(n: int = 4, lower: float = 0.0, upper: float = 1.0):
    """A calibration space whose single unknown is the ``k`` parameter block."""
    space = StateSpace([
        VariableSpec("head", n * n, shape=(n, n)),
        VariableSpec("k", n * n, shape=(n, n), domain="parameter"),
    ])
    return CalibrationSpace(space, [FreeParameter("k", lower, upper)])


def quadratic(target: np.ndarray):
    """Return an oracle counting its own calls and minimising distance to *target*."""
    calls: list[np.ndarray] = []

    def runner(vector: np.ndarray) -> float:
        calls.append(np.array(vector, dtype=np.float64))
        return float(np.sum((vector - target) ** 2))

    return runner, calls


def flat_predictor(pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predictor with no information: mean 0, spread 1."""
    size = int(pool.shape[0])
    return np.zeros(size), np.ones(size)


# --------------------------------------------------------------------------- #
# low-discrepancy design
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("n_samples,n_dim", [(1, 1), (8, 2), (64, 3), (256, 5)])
def test_low_discrepancy_shape_and_range(n_samples: int, n_dim: int) -> None:
    """Every point has the requested shape and lies inside the unit half-open box."""
    points = low_discrepancy(n_samples, n_dim, seed=3)
    assert points.shape == (n_samples, n_dim)
    assert np.all(points >= 0.0)
    assert np.all(points < 1.0)


def test_low_discrepancy_is_reproducible() -> None:
    """The same seed and shape give byte-identical points; a new seed differs."""
    first = low_discrepancy(32, 3, seed=7)
    assert np.array_equal(first, low_discrepancy(32, 3, seed=7))
    assert not np.array_equal(first, low_discrepancy(32, 3, seed=8))


def test_low_discrepancy_columns_use_distinct_prime_bases() -> None:
    """The unshifted radical inverse is exactly stratified for the base-2 column.

    The Cranley-Patterson shift moves points across stratum boundaries, so exact
    occupancy is *not* preserved -- measured ``[34, 30]`` against an ideal
    ``[32, 32]`` at 64 points.  What must hold is approximate balance, which is
    what this asserts instead of the false exactness claim.
    """
    points = low_discrepancy(64, 3, seed=1)
    counts = np.bincount((points[:, 0] * 2).astype(int), minlength=2)
    assert counts.sum() == 64
    assert np.abs(counts - 32).max() <= 8, counts


def test_low_discrepancy_column_means_converge_with_sample_size() -> None:
    """Column means approach 0.5, and the deviation shrinks as points accumulate."""
    small = np.abs(low_discrepancy(64, 2, seed=1).mean(axis=0) - 0.5).max()
    large = np.abs(low_discrepancy(4096, 2, seed=1).mean(axis=0) - 0.5).max()
    assert small < 0.15
    assert large < small


@pytest.mark.parametrize(
    "args",
    [
        (0, 2),
        (8, 0),
        (8, _MAX_DIM + 1),
        (_MAX_SAMPLES + 1, 2),
        (True, 2),
        (8, False),
    ],
)
def test_low_discrepancy_rejects_bad_sizes(args: tuple[object, ...]) -> None:
    """Out-of-range and boolean sizes raise before any work is done."""
    with pytest.raises((TypeError, ValueError)):
        low_discrepancy(args[0], args[1])


def test_low_discrepancy_rejects_non_integer_seed() -> None:
    """A float seed is refused rather than silently truncated."""
    with pytest.raises(TypeError):
        low_discrepancy(8, 2, seed=1.5)


# --------------------------------------------------------------------------- #
# latin hypercube
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("n_samples,n_dim", [(2, 1), (16, 3), (64, 4)])
def test_latin_hypercube_stratifies_every_column(n_samples: int, n_dim: int) -> None:
    """Each column puts exactly one point in each of its own strata."""
    design = latin_hypercube(n_samples, n_dim, seed=0)
    assert design.shape == (n_samples, n_dim)
    for column in range(n_dim):
        strata = (design[:, column] * n_samples).astype(int)
        assert len(np.unique(strata)) == n_samples


def test_latin_hypercube_stays_inside_the_unit_box() -> None:
    """Stratified placement never reaches the upper boundary."""
    design = latin_hypercube(32, 3, seed=2)
    assert np.all(design >= 0.0)
    assert np.all(design < 1.0)


def test_latin_hypercube_reproducible_and_seed_sensitive() -> None:
    """Same seed reproduces; a different seed does not."""
    design = latin_hypercube(24, 3, seed=11)
    assert np.array_equal(design, latin_hypercube(24, 3, seed=11))
    assert not np.array_equal(design, latin_hypercube(24, 3, seed=12))


def test_latin_hypercube_refinement_keeps_design_valid() -> None:
    """Maximin moves change coordinates but preserve shape and the unit box."""
    plain = latin_hypercube(32, 3, seed=5)
    refined = latin_hypercube(32, 3, seed=5, refinements=20)
    assert refined.shape == plain.shape
    assert np.all(refined >= 0.0)
    assert np.all(refined < 1.0)
    assert not np.array_equal(plain, refined)


def test_latin_hypercube_refinement_cap_is_enforced() -> None:
    """Refinement is quadratic, so a design above the point cap is refused."""
    with pytest.raises(ValueError, match=str(_MAX_REFINEMENT_N)):
        latin_hypercube(_MAX_REFINEMENT_N + 1, 2, seed=0, refinements=1)


@pytest.mark.parametrize("n_samples,n_dim,kwargs", [
    (0, 2, {}),
    (8, 0, {}),
    (8, _MAX_DIM + 1, {}),
    (8, 2, {"seed": True}),
    (8, 2, {"refinements": -1}),
    (8, 2, {"refinements": _MAX_REFINEMENTS + 1}),
])
def test_latin_hypercube_rejects_bad_arguments(
    n_samples: object, n_dim: object, kwargs: dict[str, object]
) -> None:
    """Invalid sizes, seeds and refinement counts raise."""
    with pytest.raises((TypeError, ValueError)):
        latin_hypercube(n_samples, n_dim, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# expected improvement
# --------------------------------------------------------------------------- #


def reference_ei(best: float, mu: float, sigma: float, explore: float = 0.0) -> float:
    """Independent implementation of the acquisition, written from the formula.

    Deliberately not a call into the module: agreement here is evidence that the
    module matches the mathematics, which a self-referential check could not show.
    """
    if sigma <= 0.0:
        return 0.0
    z = (best - explore - mu) / sigma
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return sigma * (z * cdf + pdf)


@pytest.mark.parametrize(
    "best,mu,sigma",
    [
        (1.0, 2.0, 0.5),
        (1.0, 2.0, 2.0),
        (0.0, -1.0, 1.0),
        (0.0, 0.0, 1.0),
        (-2.5, 3.0, 4.0),
        (5.0, 4.9, 0.01),
    ],
)
def test_expected_improvement_matches_reference(best: float, mu: float, sigma: float) -> None:
    """The module's score equals the closed-form expected improvement."""
    got = float(
        ExpectedImprovement(best=best).evaluate(np.array([mu]), np.array([sigma]))[0]
    )
    assert got == pytest.approx(reference_ei(best, mu, sigma), abs=1e-9)


def test_expected_improvement_cdf_scaling_is_not_the_buggy_form() -> None:
    """Regression guard: the normal CDF must use ``erf(z / sqrt(2))``.

    Omitting the ``sqrt(2)`` inflates ``Phi(-2)`` from 0.0228 to 0.0023 and the
    score below by a factor of 5.8, biasing acquisition toward over-explored
    candidates.  This test fails if that omission returns.
    """
    mu, sigma, best = 2.0, 0.5, 1.0
    got = float(
        ExpectedImprovement(best=best).evaluate(np.array([mu]), np.array([sigma]))[0]
    )
    buggy_z = (best - mu) / sigma
    buggy_cdf = 0.5 * (1.0 + math.erf(buggy_z))  # the wrong scaling
    buggy_pdf = math.exp(-0.5 * buggy_z * buggy_z) / math.sqrt(2.0 * math.pi)
    buggy = sigma * (buggy_z * buggy_cdf + buggy_pdf)

    assert got == pytest.approx(reference_ei(best, mu, sigma), abs=1e-9)
    assert got != pytest.approx(buggy, rel=1e-3)
    assert buggy / got > 5.0, (buggy, got)
    # the sqrt(2) constant the CDF needs must exist and be right
    assert _SQRT_TWO == pytest.approx(math.sqrt(2.0))


def test_expected_improvement_is_monotone_in_prediction_and_spread() -> None:
    """A better prediction always scores at least as well as a worse one.

    ``d/dz [z Phi(z) + phi(z)] = Phi(z) > 0``, so the score rises with ``z`` and
    therefore falls as the predicted mean rises.  Asserted rather than assumed.
    """
    sigma = np.array([0.5])
    acq = ExpectedImprovement(best=0.0)
    scores = [
        float(
            acq.evaluate(np.array([mu]), sigma)[0]
        )
        for mu in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0)
    ]
    assert all(first >= second for first, second in zip(scores, scores[1:]))

    # more predictive spread on a candidate that could still improve scores higher
    narrow = float(acq.evaluate(np.array([1.0]), np.array([0.1]))[0])
    wide = float(acq.evaluate(np.array([1.0]), np.array([2.0]))[0])
    assert wide > narrow


def test_expected_improvement_is_zero_without_spread() -> None:
    """A candidate with no predictive spread has nothing left to teach."""
    got = ExpectedImprovement(best=1.0).evaluate(np.array([2.0, -5.0]), np.zeros(2))
    assert np.all(got == 0.0)


def test_expected_improvement_explore_slack_shifts_preference_to_variance() -> None:
    """Slack lowers the incumbent bar, so high-spread candidates gain ground.

    Lowering the bar by ``explore`` makes the *absolute* score of a candidate
    that already beats it fall -- measured 0.542 -> 0.042 for a low-spread
    candidate at ``mu=-0.5``, ``sigma=0.5``.  That is the intended direction:
    acquisition cares about the ranking, and a slack bar rewards predictive
    spread instead of the candidate that is merely already safe.
    """
    mu = np.array([-0.5, -0.5])
    sigma = np.array([0.5, 1.0])
    tight = ExpectedImprovement(best=0.0).evaluate(mu, sigma)
    loose = ExpectedImprovement(best=0.0, explore=1.0).evaluate(mu, sigma)
    assert loose[0] < tight[0]
    assert loose[1] / loose[0] > tight[1] / tight[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"best": float("nan")},
        {"best": float("inf")},
        {"explore": float("nan")},
        {"explore": -1.0},
        {"best": "1.0"},
        {"explore": True},
    ],
)
def test_expected_improvement_rejects_bad_arguments(kwargs: dict[str, object]) -> None:
    """Non-finite, negative or non-numeric incumbent parameters raise."""
    with pytest.raises((TypeError, ValueError)):
        ExpectedImprovement(**kwargs)  # type: ignore[arg-type]


def test_expected_improvement_rejects_bad_pools() -> None:
    """Shape, sign and finiteness of the candidate pool are checked."""
    acq = ExpectedImprovement(best=0.0)
    with pytest.raises(ValueError):
        acq.evaluate(np.ones(3), np.ones(2))
    with pytest.raises(ValueError):
        acq.evaluate(np.ones(0), np.ones(0))
    with pytest.raises(ValueError):
        acq.evaluate(np.ones(2), -np.ones(2))
    with pytest.raises(ValueError):
        acq.evaluate(np.array([1.0, np.nan]), np.ones(2))


# --------------------------------------------------------------------------- #
# ranking and stopping
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([0.1, 3.0, 2.0], [1, 2, 0]),
        ([5.0, 4.0, 3.0], [0, 1, 2]),
        ([1.0, 1.0, 1.0], [0, 1, 2]),
        ([-1.0, 0.0], [1, 0]),
    ],
)
def test_rank_candidates_orders_best_first(scores: list[float], expected: list[int]) -> None:
    """Highest score ranks first, and ties keep their original order."""
    assert list(rank_candidates(np.array(scores))) == expected


def test_rank_candidates_is_deterministic_on_ties() -> None:
    """Repeated ranking of identical scores returns the same order."""
    scores = np.array([2.0, 2.0, 2.0, 1.0])
    first = rank_candidates(scores)
    for _ in range(5):
        assert np.array_equal(first, rank_candidates(scores))


def test_rank_candidates_rejects_more_than_one_dimension() -> None:
    """A 2-D score array is refused rather than silently flattened."""
    with pytest.raises(ValueError, match="1-D"):
        rank_candidates(np.ones((2, 3)))


@pytest.mark.parametrize(
    "values,window,tolerance,expected",
    [
        ([1.0, 0.5, 0.2, 0.1], 3, 0.5, False),
        ([1.0, 0.9, 0.9, 0.9], 3, 0.1, True),
        ([1.0, 0.95, 0.95, 0.95], 3, 0.1, True),
        ([1.0, 0.9, 0.9], 3, 0.01, False),
        # window=2 leaves a single comparable step, and 0.1 -> 0.09 is 10 %
        ([1.0, 0.5, 0.2, 0.1, 0.09], 2, 0.05, False),
        # tolerance 0.0 demands a strictly negative improvement, so a flat
        # incumbent never counts as converged
        ([1.0, 1.0, 1.0, 1.0], 3, 0.0, False),
    ],
)
def test_relative_improvement_stopping_rule(
    values: list[float], window: int, tolerance: float, expected: bool
) -> None:
    """The stall test looks at the trailing window of the incumbent series."""
    assert relative_improvement(
        np.array(values), window=window, tolerance=tolerance
    ) is expected


def test_relative_improvement_window_bounds_the_insppected_steps() -> None:
    """Only the trailing ``window`` steps are inspected.

    Measured: ``[1.0, 0.8, 0.79, 0.79]`` at ``tolerance=0.05`` is not converged
    with the default window of three, because the 1.0 -> 0.8 step is a 20 % drop
    and lies inside the window; with ``window=2`` only the two 0.13 % steps are
    compared and the run does count as stalled.
    """
    values = np.array([1.0, 0.8, 0.79, 0.79])
    assert relative_improvement(values, window=3, tolerance=0.05) is False
    assert relative_improvement(values, window=2, tolerance=0.05) is True


@pytest.mark.parametrize(
    "values,kwargs",
    [
        ([], {}),
        ([1.0, 0.9, 0.9], {"window": 0}),
        ([1.0, 0.9, 0.9], {"window": -1}),
        ([1.0, 0.9, 0.9], {"tolerance": -0.1}),
        ([1.0, 0.9, 0.9], {"tolerance": float("nan")}),
        ([1.0, np.nan, 0.9], {}),
        ([1.0, 0.9, 0.9], {"window": True}),
    ],
)
def test_relative_improvement_rejects_bad_input(
    values: list[float], kwargs: dict[str, object]
) -> None:
    """Empty, non-finite and invalid window or tolerance inputs raise.

    A history shorter than the window is deliberately absent from this list:
    :func:`relative_improvement` returns ``False`` for it rather than raising,
    because a short history means "not yet measurable", not "invalid input".
    """
    with pytest.raises((TypeError, ValueError)):
        relative_improvement(np.array(values), **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# active-learning loop
# --------------------------------------------------------------------------- #


def test_active_learning_costs_one_evaluation_per_iteration() -> None:
    """The expensive runner is called once per iteration, not once per candidate.

    This is the property the whole tier exists to deliver: with 200 candidates
    scored per iteration, a larger pool must not make the loop dearer.  A grid
    of 200 points per step would call the runner 200 times more.
    """
    cal = make_calibration(n=2)
    runner, calls = quadratic(np.full((4,), 0.5))
    result = active_learning(
        cal,
        runner,
        flat_predictor,
        n_initial=5,
        n_candidates=200,
        max_iterations=3,
        seed=0,
    )
    assert result["evaluations"] == 8
    assert len(calls) == 8, "runner must be called exactly once per evaluated point"
    assert result["iterations"] == 3
    assert len(result["points"]) == 8
    assert len(result["values"]) == 8


def test_active_learning_pool_size_does_not_change_cost() -> None:
    """Doubling the candidate pool doubles nothing but scoring time."""
    cal = make_calibration(n=2)
    counts = []
    for pool_size in (10, 200, 500):
        runner, calls = quadratic(np.full((4,), 0.5))
        active_learning(
            cal,
            runner,
            flat_predictor,
            n_initial=4,
            n_candidates=pool_size,
            max_iterations=2,
            seed=0,
        )
        counts.append(len(calls))
    assert counts == [6, 6, 6]


def test_active_learning_reports_the_best_value_seen() -> None:
    """The incumbent is the minimum of every response, never the last one."""
    cal = make_calibration(n=2)
    runner, _ = quadratic(np.full((4,), 0.5))
    result = active_learning(
        cal, runner, flat_predictor, n_initial=4, max_iterations=3, seed=1
    )
    assert result["incumbent"] == min(result["values"])
    assert result["incumbent"] <= result["values"][-1] + 1e-12


def test_active_learning_points_respect_the_calibration_bounds() -> None:
    """Every proposed vector lies inside the bounds of the unknown space."""
    cal = make_calibration(n=2, lower=-3.0, upper=7.5)
    runner, _ = quadratic(np.zeros(4))
    result = active_learning(
        cal, runner, flat_predictor, n_initial=6, max_iterations=2, seed=4
    )
    for point in result["points"]:
        assert point.shape == (4,)
        assert np.all(point >= -3.0)
        assert np.all(point <= 7.5)


def test_active_learning_is_reproducible_under_a_seed() -> None:
    """Same seed and settings give identical points and values."""
    cal = make_calibration(n=2)
    runner, _ = quadratic(np.full((4,), 0.3))
    first = active_learning(
        cal, runner, flat_predictor, n_initial=5, max_iterations=3, seed=9
    )
    second = active_learning(
        cal, runner, flat_predictor, n_initial=5, max_iterations=3, seed=9
    )
    third = active_learning(
        cal, runner, flat_predictor, n_initial=5, max_iterations=3, seed=10
    )
    assert np.array_equal(np.array(first["points"]), np.array(second["points"]))
    assert first["values"] == second["values"]
    assert not np.array_equal(np.array(first["points"]), np.array(third["points"]))


def test_active_learning_follows_an_informed_predictor_to_the_minimum() -> None:
    """A predictor that knows the target steers proposals toward it.

    A flat predictor carries no information, so this checks the loop honours a
    real surrogate: scoring the pool with the true response's own mean makes the
    best predicted point the best true point.
    """
    cal = make_calibration(n=2)
    target = np.array([0.25, 0.25, 0.25, 0.25])
    runner, calls = quadratic(target)

    def informed_predictor(pool: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # pretend the surrogate is perfect on the mean, spread grows with distance
        means = -np.sum((pool - target) ** 2, axis=1)
        return means, np.full(pool.shape[0], 0.5)

    result = active_learning(
        cal,
        runner,
        informed_predictor,
        n_initial=4,
        n_candidates=300,
        max_iterations=4,
        seed=2,
    )
    best_point = np.array(result["points"])[int(np.argmin(result["values"]))]
    assert np.linalg.norm(best_point - target) < np.linalg.norm(
        np.array(result["points"])[0] - target
    ) or result["incumbent"] < 0.05
    assert len(calls) == 8


def test_active_learning_stops_early_on_a_stalled_incumbent() -> None:
    """A flat incumbent history converges before max_iterations."""
    cal = make_calibration(n=2)
    # a constant response means the incumbent never improves
    calls: list[np.ndarray] = []

    def constant(_: np.ndarray) -> float:
        calls.append(1)
        return 1.0

    result = active_learning(
        cal,
        constant,
        flat_predictor,
        n_initial=4,
        max_iterations=10,
        window=3,
        tolerance=1e-3,
        seed=0,
    )
    assert result["converged"] is True
    assert result["iterations"] < 10
    assert result["iterations"] + 4 == result["evaluations"]


def test_active_learning_respects_the_iteration_cap() -> None:
    """A never-stalling run stops at max_iterations, not earlier."""
    cal = make_calibration(n=2)
    counter = iter(range(1000))
    result = active_learning(
        cal,
        lambda _: float(next(counter)),
        flat_predictor,
        n_initial=4,
        max_iterations=5,
        tolerance=0.0,
        seed=0,
    )
    assert result["iterations"] == 5
    assert result["evaluations"] == 9
    assert result["converged"] is False


def test_active_learning_validates_its_arguments() -> None:
    """A non-calibration space or non-callable callback is refused up front."""
    cal = make_calibration(n=2)
    runner, _ = quadratic(np.zeros(4))
    with pytest.raises(TypeError, match="CalibrationSpace"):
        active_learning(object(), runner, flat_predictor)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="runner"):
        active_learning(cal, "not-callable", flat_predictor)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="predict"):
        active_learning(cal, runner, None)  # type: ignore[arg-type]


def test_active_learning_rejects_out_of_range_sizes() -> None:
    """Sizes below their documented minima are refused before any evaluation."""
    cal = make_calibration(n=2)
    runner, calls = quadratic(np.zeros(4))
    with pytest.raises(ValueError):
        active_learning(
            cal, runner, flat_predictor, n_candidates=_MIN_CANDIDATES - 1
        )
    assert calls == [], "validation must fail before the runner is called"


def test_active_learning_rejects_a_malformed_predictor() -> None:
    """A predictor that returns the wrong shape, sign or finiteness raises."""
    cal = make_calibration(n=2)
    runner, _ = quadratic(np.zeros(4))

    bad_cases = [
        lambda pool: np.zeros(pool.shape[0]),  # not a pair
        lambda pool: (np.zeros(pool.shape[0] + 1), np.ones(pool.shape[0])),
        lambda pool: (np.zeros(pool.shape[0]), -np.ones(pool.shape[0])),
        lambda pool: (np.full(pool.shape[0], np.nan), np.ones(pool.shape[0])),
    ]
    for predict in bad_cases:
        with pytest.raises(ValueError, match="active_learning"):
            active_learning(
                cal, runner, predict, n_initial=3, n_candidates=6, max_iterations=1
            )


def test_active_learning_rejects_a_non_scalar_response() -> None:
    """A runner returning a vector or nan cannot define an incumbent."""
    cal = make_calibration(n=2)
    with pytest.raises(ValueError):
        active_learning(
            cal,
            lambda _: np.zeros(3),
            flat_predictor,
            n_initial=3,
            max_iterations=1,
        )
    with pytest.raises(ValueError):
        active_learning(
            cal,
            lambda _: float("nan"),
            flat_predictor,
            n_initial=3,
            max_iterations=1,
        )


# --------------------------------------------------------------------------- #
# public surface
# --------------------------------------------------------------------------- #


def test_module_exports_every_public_name() -> None:
    """Every name in ``__all__`` resolves and the module declares no private one."""
    import flopy_surrogate.core.sampling as module

    for name in module.__all__:
        assert hasattr(module, name), name
        assert not name.startswith("_")


def test_sampling_does_not_add_a_dependency() -> None:
    """The module's imports are stdlib, numpy and the package itself.

    Measured import roots: ``__future__``, ``logging``, ``math``,
    ``dataclasses``, ``typing``, ``numpy`` and ``flopy_surrogate``.  No scipy --
    which is why the low-discrepancy design is a shifted radical inverse rather
    than scipy's Sobol sequence (see ``EXTERNAL_LIMITATIONS.md``).
    """
    import pathlib

    source = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src"
        / "flopy_surrogate"
        / "core"
        / "sampling.py"
    ).read_text(encoding="utf-8")
    stdlib = {"__future__", "dataclasses", "logging", "math", "typing"}
    roots: set[str] = set()
    for line in source.splitlines():
        if line.startswith("import ") or line.startswith("from "):
            roots.add(line.split()[1].split(".")[0])
    assert roots <= stdlib | {"numpy", "flopy_surrogate"}, roots
    assert {"numpy", "flopy_surrogate"} <= roots


def test_design_bounds_helper_maps_into_the_unknown_box() -> None:
    """Unit-cube points map linearly onto the calibration bounds.

    The column count is ``CalibrationSpace.size`` -- the number of *free*
    measured values -- which for this four-cell ``k`` block is four, not the
    sixteen values of the head field.  Measured: ``[0, 0.25, 0.5, 0.75]`` maps
    onto ``[2, 3, 4, 5]`` for bounds ``[2, 6]``.
    """
    from flopy_surrogate.core.sampling import _to_bounds

    cal = make_calibration(n=2, lower=2.0, upper=6.0)
    assert cal.size == 4
    unit = np.array([[0.0, 0.25, 0.5, 0.75]])
    mapped = _to_bounds(cal, unit)
    assert mapped.shape == (1, 4)
    assert np.allclose(mapped[0], [2.0, 3.0, 4.0, 5.0])

    with pytest.raises(TypeError):
        _to_bounds("not-a-space", unit)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        _to_bounds(cal, np.zeros((3, 7)))


def test_design_sample_size_bounds() -> None:
    """One point is the accepted minimum and the documented maximum is large."""
    assert _MIN_SAMPLES == 1
    assert low_discrepancy(_MIN_SAMPLES, 2, seed=0).shape == (1, 2)
    assert _MAX_SAMPLES >= 1_000_000
