"""Regression tests for roadmap R8.4's global sensitivity screening.

Covers the dependency-free Morris sampler added on top of the shared
:class:`~flopy_surrogate.core.inverse.CalibrationSpace`: elementary effects in
normalised units, bound safety, the exact ``mu_star`` identity for linear
responses, reproducibility under a seed, and every validation branch.
"""

from __future__ import annotations

import numpy as np
import pytest

from flopy_surrogate.core.inverse import CalibrationSpace, FreeParameter
from flopy_surrogate.core.sensitivity import (
    _DEFAULT_TRAJECTORIES,
    _MAX_TRAJECTORIES,
    _MIN_GRID_JUMP,
    GlobalSensitivityAnalyzer,
    GlobalSensitivityResult,
    sensitivity_morris,
)
from flopy_surrogate.core.state import StateSpace, VariableSpec


def make_calibration(n: int = 4, lower: float = -1.0, upper: float = 1.0):
    """A calibration space whose unknowns are the ``k`` parameter cells."""
    space = StateSpace([
        VariableSpec("head", n, shape=(1, n)),
        VariableSpec("k", n, shape=(1, n), domain="parameter"),
    ])
    return CalibrationSpace(space, [FreeParameter("k", lower, upper)])


def make_result(**overrides):
    payload = dict(
        names=("a", "b"),
        mu=np.array([1.0, -2.0]),
        sigma=np.array([0.5, 0.25]),
        mu_star=np.array([1.0, 2.0]),
        n_trajectories=2,
        grid_jump=10,
        seed=0,
        n_evaluations=8,
    )
    payload.update(overrides)
    return GlobalSensitivityResult(**payload)


class TestFactorNames:
    def test_one_label_per_cell_in_unknown_order(self):
        calibration = make_calibration(3)
        analyzer = GlobalSensitivityAnalyzer(calibration, lambda v: 1.0)
        assert analyzer.factor_names == ("k[0]", "k[1]", "k[2]")

    def test_size_matches_factor_count(self):
        analyzer = GlobalSensitivityAnalyzer(make_calibration(6), lambda v: 1.0)
        assert analyzer.size == 6
        assert len(analyzer.factor_names) == 6


class TestResultValidation:
    def test_empty_names_rejected(self):
        with pytest.raises(ValueError, match="no factors to report"):
            make_result(names=())

    def test_ragged_table_rejected(self):
        with pytest.raises(ValueError, match="ragged factor table"):
            make_result(mu=np.array([1.0, 2.0, 3.0]))

    @pytest.mark.parametrize("field", ["mu", "sigma", "mu_star"])
    def test_non_finite_measure_rejected(self, field):
        with pytest.raises(ValueError, match="is not finite"):
            make_result(**{field: np.array([1.0, np.nan])})

    def test_negative_sigma_rejected(self):
        with pytest.raises(ValueError, match="sigma contains a negative value"):
            make_result(sigma=np.array([0.5, -0.1]))

    @pytest.mark.parametrize("field", ["n_trajectories", "n_evaluations"])
    @pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2"])
    def test_non_positive_int_counts_rejected(self, field, bad):
        with pytest.raises(ValueError, match="must be a positive integer"):
            make_result(**{field: bad})

    def test_names_coerced_to_tuple_of_str(self):
        result = make_result(names=[0, 1])
        assert result.names == ("0", "1")
        assert result.size == 2


class TestRankingAndSerialisation:
    def test_ranking_most_influential_first(self):
        result = make_result(names=("a", "b", "c"),
                           mu=np.array([1.0, 2.0, 3.0]),
                           sigma=np.array([0.5, 0.25, 0.1]),
                           mu_star=np.array([1.0, 9.0, 4.0]))
        assert [name for name, _ in result.ranking] == ["b", "c", "a"]

    def test_ranking_ties_break_on_label(self):
        result = make_result(names=("b", "a", "c"),
                           mu=np.array([1.0, 1.0, 2.0]),
                           sigma=np.array([0.5, 0.25, 0.1]),
                           mu_star=np.array([1.0, 1.0, 2.0]))
        assert [name for name, _ in result.ranking] == ["c", "a", "b"]

    def test_to_dict_from_dict_roundtrip(self):
        result = make_result()
        payload = result.to_dict()
        rebuilt = GlobalSensitivityResult.from_dict(payload)
        assert rebuilt.names == result.names
        assert np.array_equal(rebuilt.mu, result.mu)
        assert np.array_equal(rebuilt.sigma, result.sigma)
        assert np.array_equal(rebuilt.mu_star, result.mu_star)
        assert rebuilt.n_trajectories == result.n_trajectories
        assert rebuilt.grid_jump == result.grid_jump
        assert rebuilt.seed == result.seed
        assert rebuilt.n_evaluations == result.n_evaluations

    def test_to_dict_payload_is_json_friendly(self):
        payload = make_result().to_dict()
        assert set(payload) == {
            "names", "mu", "sigma", "mu_star",
            "n_trajectories", "grid_jump", "seed", "n_evaluations",
        }
        assert all(isinstance(value, float) for value in payload["mu"])

    def test_from_dict_missing_key_raises(self):
        payload = make_result().to_dict()
        del payload["grid_jump"]
        with pytest.raises(KeyError):
            GlobalSensitivityResult.from_dict(payload)


class TestAnalyzerValidation:
    def test_non_calibration_rejected(self):
        with pytest.raises(TypeError, match="expected a CalibrationSpace"):
            GlobalSensitivityAnalyzer(object(), lambda v: 1.0)

    def test_non_callable_runner_rejected(self):
        with pytest.raises(TypeError, match="runner must be callable"):
            GlobalSensitivityAnalyzer(make_calibration(), 5)

    @pytest.mark.parametrize("bad", [2.5, "10", True])
    def test_grid_jump_non_integer_rejected(self, bad):
        with pytest.raises(ValueError, match="grid_jump must be an integer"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                      grid_jump=bad)

    def test_grid_jump_below_minimum_rejected(self):
        with pytest.raises(ValueError, match="grid_jump must be at least"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                      grid_jump=_MIN_GRID_JUMP - 1)

    @pytest.mark.parametrize("bad", [1.5, "0", True])
    def test_seed_non_integer_rejected(self, bad):
        with pytest.raises(ValueError, match="seed must be an integer"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0, seed=bad)

    def test_negative_seed_rejected(self):
        with pytest.raises(ValueError, match="seed must be non-negative"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0, seed=-1)

    @pytest.mark.parametrize("bad", [1.5, "0", True])
    def test_output_index_non_integer_rejected(self, bad):
        with pytest.raises(ValueError, match="output_index must be an integer"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                      output_index=bad)

    def test_negative_output_index_rejected(self):
        with pytest.raises(ValueError, match="output_index must be"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                      output_index=-1)

    @pytest.mark.parametrize("bad", [1.5, "3", True])
    def test_n_trajectories_non_integer_rejected(self, bad):
        with pytest.raises(ValueError, match="n_trajectories must be an integer"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                      n_trajectories=bad)

    def test_zero_trajectories_rejected(self):
        with pytest.raises(ValueError, match="n_trajectories must be at least 1"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                      n_trajectories=0)

    def test_trajectory_cap_enforced(self):
        with pytest.raises(ValueError, match="is capped at"):
            GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                      n_trajectories=_MAX_TRAJECTORIES + 1)

    def test_none_trajectories_uses_default(self):
        analyzer = GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                             n_trajectories=None)
        assert analyzer.n_trajectories == _DEFAULT_TRAJECTORIES

    def test_readonly_properties_mirror_arguments(self):
        calibration = make_calibration()
        runner = lambda vector: float(vector[0])  # noqa: E731
        analyzer = GlobalSensitivityAnalyzer(calibration, runner, grid_jump=7,
                                             n_trajectories=4, seed=3,
                                             output_index=1)
        assert analyzer.calibration is calibration
        assert analyzer.runner is runner
        assert analyzer.grid_jump == 7
        assert analyzer.n_trajectories == 4
        assert analyzer.seed == 3
        assert analyzer.output_index == 1

    def test_default_output_index_is_none(self):
        analyzer = GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0)
        assert analyzer.output_index is None


class TestSamplingGeometry:
    def test_grid_levels_map_onto_bounds_inclusively(self):
        analyzer = GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                             grid_jump=5)
        levels = np.array([0, 2, 0, 4])
        vector = analyzer._to_vector(levels)
        assert vector.shape == (4,)
        assert vector[0] == pytest.approx(-1.0)
        assert vector[1] == pytest.approx(0.0)
        assert vector[3] == pytest.approx(1.0)

    def test_interior_levels_leave_step_room(self):
        analyzer = GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                             grid_jump=10)
        rng = np.random.default_rng(0)
        levels = analyzer._base_levels(rng, 4)
        assert np.all(levels >= 1)
        assert np.all(levels <= 8)
        assert len(set(levels.tolist())) == 4

    def test_single_interior_level_at_minimum_grid_jump(self):
        analyzer = GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0,
                                             grid_jump=_MIN_GRID_JUMP)
        rng = np.random.default_rng(0)
        levels = analyzer._base_levels(rng, 4)
        assert levels.tolist() == [1, 1, 1, 1]

    def test_walk_covers_every_factor_plus_one_repeat(self):
        analyzer = GlobalSensitivityAnalyzer(make_calibration(), lambda v: 1.0)
        rng = np.random.default_rng(1)
        order = analyzer._walk_order(rng, 4)
        assert len(order) == 5
        assert set(order) == {0, 1, 2, 3}
        assert order[-1] in set(order[:-1])


class TestResponseHandling:
    def test_vector_response_refused_not_aggregated(self):
        with pytest.raises(ValueError, match="A vector response is never"):
            sensitivity_morris(make_calibration(),
                               lambda v: np.zeros(4), n_trajectories=1)

    def test_output_index_selects_one_element(self):
        result = sensitivity_morris(make_calibration(),
                                    lambda v: np.array(
                                        [1.0, 5.0 * float(v[0]), 2.0, 3.0]),
                                    n_trajectories=2, output_index=1)
        # The tracked element is ``5.0 * v[0]``, so only factor 0 moves
        # and coefficient 5 over a range of 2 gives exactly 10.
        assert result.mu_star == pytest.approx(
            np.array([10.0, 0.0, 0.0, 0.0]))

    def test_constant_response_gives_zero_effects(self):
        result = sensitivity_morris(make_calibration(),
                                    lambda v: np.array([1.0, 5.0, 2.0, 3.0]),
                                    n_trajectories=2, output_index=1)
        assert np.all(result.mu_star == 0.0)
        assert np.all(result.mu == 0.0)

    def test_output_index_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="is out of range"):
            sensitivity_morris(make_calibration(),
                               lambda v: np.array([1.0, 2.0]),
                               n_trajectories=1, output_index=5)

    def test_non_finite_response_rejected(self):
        with pytest.raises(ValueError, match="non-finite"):
            sensitivity_morris(make_calibration(), lambda v: float("nan"),
                               n_trajectories=1)

    def test_length_one_vector_accepted_as_scalar(self):
        result = sensitivity_morris(make_calibration(),
                                    lambda v: np.array([2.0 * v[0]]),
                                    n_trajectories=2, grid_jump=4)
        assert result.mu_star == pytest.approx(np.array([4.0, 0.0, 0.0, 0.0]))


class TestRunContract:
    def test_evaluations_equal_trajectories_times_size_plus_two(self):
        for size, trajectories in ((4, 1), (4, 3), (6, 2)):
            result = sensitivity_morris(make_calibration(size),
                                        lambda v: float(v.sum()),
                                        n_trajectories=trajectories)
            assert result.n_evaluations == trajectories * (size + 2)

    def test_sigma_is_exactly_zero_for_a_single_walk(self):
        result = sensitivity_morris(make_calibration(), lambda v: float(v.sum()),
                                    n_trajectories=1)
        assert np.all(result.sigma == 0.0)

    def test_samples_stay_inside_bounds(self):
        calibration = make_calibration(lower=-2.0, upper=5.0)
        seen = []

        def spy(vector):
            seen.append(np.array(vector, copy=True))
            return float(np.sum(vector))

        GlobalSensitivityAnalyzer(calibration, spy, grid_jump=4,
                                  n_trajectories=3).run()
        array = np.asarray(seen)
        assert array.min() >= -2.0 - 1e-12
        assert array.max() <= 5.0 + 1e-12
        assert len(seen) == 3 * (4 + 2)

    def test_steps_land_on_grid_levels(self):
        calibration = make_calibration()
        seen = []

        def spy(vector):
            seen.append(np.array(vector, copy=True))
            return float(np.sum(vector))

        GlobalSensitivityAnalyzer(calibration, spy, grid_jump=4,
                                  n_trajectories=2).run()
        levels = sorted(set(np.asarray(seen).reshape(-1).tolist()))
        span = 2.0
        expected = [-1.0 + span * level / 3 for level in range(4)]
        assert levels == pytest.approx(expected)

    def test_same_seed_reproduces_the_table(self):
        first = sensitivity_morris(make_calibration(), lambda v: float(np.sum(v) + v[1]),
                                   n_trajectories=5, seed=11)
        second = sensitivity_morris(make_calibration(), lambda v: float(np.sum(v) + v[1]),
                                    n_trajectories=5, seed=11)
        assert np.array_equal(first.mu, second.mu)
        assert np.array_equal(first.sigma, second.sigma)
        assert np.array_equal(first.mu_star, second.mu_star)
        assert first.ranking == second.ranking

    def test_different_seed_changes_the_walk(self):
        runner = lambda v: float(np.sin(3.0 * np.pi * v[0]))  # noqa: E731
        first = sensitivity_morris(make_calibration(), runner,
                                   n_trajectories=20, seed=1)
        second = sensitivity_morris(make_calibration(), runner,
                                    n_trajectories=20, seed=2)
        assert not np.array_equal(first.mu, second.mu)

    def test_reported_metadata_echoes_arguments(self):
        result = sensitivity_morris(make_calibration(), lambda v: 1.0,
                                    grid_jump=6, n_trajectories=3, seed=9)
        assert result.grid_jump == 6
        assert result.n_trajectories == 3
        assert result.seed == 9
        assert result.size == 4


class TestLinearRecovery:
    """mu_star recovers |coefficient| * range exactly; mu does not."""

    def test_mu_star_is_coefficient_times_range(self):
        calibration = make_calibration()
        runner = lambda v: float(3.0 * v[0] - 2.0 * v[3])  # noqa: E731
        for grid_jump, trajectories in ((10, 40), (4, 2), (_MIN_GRID_JUMP, 1)):
            result = sensitivity_morris(calibration, runner,
                                        grid_jump=grid_jump,
                                        n_trajectories=trajectories, seed=7)
            assert result.mu_star == pytest.approx(np.array([6.0, 0.0, 0.0, 4.0]))

    def test_mu_carries_sign_not_magnitude(self):
        calibration = make_calibration()
        result = sensitivity_morris(calibration, lambda v: float(3.0 * v[0] - 2.0 * v[3]),
                                    grid_jump=10, n_trajectories=40, seed=7)
        assert abs(result.mu[0]) < 3.0
        assert result.mu[1] == 0.0
        assert result.mu[2] == 0.0

    def test_unused_factors_are_exactly_zero(self):
        result = sensitivity_morris(make_calibration(), lambda v: float(5.0 * v[3]),
                                    n_trajectories=5, seed=2)
        assert result.mu_star[0] == 0.0
        assert result.mu_star[1] == 0.0
        assert result.mu_star[2] == 0.0
        assert result.mu[0] == 0.0
        assert result.mu[1] == 0.0
        assert result.mu[2] == 0.0

    def test_dominant_factor_ranks_first(self):
        result = sensitivity_morris(make_calibration(),
                                    lambda v: float(np.sum(v) + 10.0 * v[2]),
                                    grid_jump=4, n_trajectories=2, seed=0)
        assert result.mu_star[2] == pytest.approx(22.0)
        assert int(result.mu_star.argmax()) == 2
        assert result.ranking[0] == ("k[2]", pytest.approx(22.0))

    def test_single_factor_response_ranks_that_factor(self):
        result = sensitivity_morris(make_calibration(), lambda v: float(v[2]),
                                    n_trajectories=3)
        assert int(result.mu_star.argmax()) == 2
        assert result.mu_star[2] == pytest.approx(2.0)


class TestPublicSurface:
    def test_exported_from_core_and_root(self):
        import flopy_surrogate
        import flopy_surrogate.core

        names = ("GlobalSensitivityAnalyzer",
                 "GlobalSensitivityResult",
                 "sensitivity_morris")
        for module in (flopy_surrogate.core, flopy_surrogate):
            for name in names:
                assert hasattr(module, name)
                assert name in module.__all__

    def test_wrapper_forwards_every_argument(self):
        analyzer_result = GlobalSensitivityAnalyzer(
            make_calibration(), lambda v: float(v[0]), grid_jump=5,
            n_trajectories=2, seed=4).run()
        wrapper_result = sensitivity_morris(make_calibration(), lambda v: float(v[0]),
                                            grid_jump=5, n_trajectories=2, seed=4)
        assert analyzer_result.ranking == wrapper_result.ranking
