"""Tests for scenario-based transient simulation (roadmap R8.3)."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from flopy_surrogate import (
    REGIME_EXTRAPOLATION,
    REGIME_INTERPOLATION,
    REGIME_MIXED,
    REGIMES,
    ForcingSchedule,
    ScenarioResult,
    TrainingEnvelope,
    classify_regime,
    rollout,
)
from flopy_surrogate.core.scenario import _parameter_names
from flopy_surrogate.core.state import (
    MultiVariableState,
    StateSpace,
    VariableSpec,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _space() -> StateSpace:
    """Two state variables plus one forcing variable."""
    return StateSpace(
        [
            VariableSpec("head", 3, units="m"),
            VariableSpec("conc", 3, units="mg/L"),
            VariableSpec("pumping", 3, domain="parameter", units="m3/d"),
        ]
    )


def _two_forcings() -> StateSpace:
    """Layout with two parameter variables."""
    return StateSpace(
        [
            VariableSpec("head", 3),
            VariableSpec("pumping", 3, domain="parameter"),
            VariableSpec("recharge", 3, domain="parameter"),
        ]
    )


def _state(space: StateSpace, **overrides: float) -> MultiVariableState:
    """Constant-valued initial snapshot conforming to *space*."""
    values = {
        spec.name: np.full(spec.size, 0.0, dtype="float32")
        for spec in space.specs
    }
    for name, value in overrides.items():
        values[name] = np.full(
            space.dim_of(name), float(value), dtype="float32"
        )
    return MultiVariableState(space, values)


class _MappingModel:
    """``predict()`` returns a per-variable mapping in a chosen order."""

    def __init__(self, space: StateSpace, values: dict, order=None) -> None:
        self.space = space
        self.values = values
        self.order = list(order) if order is not None else list(space.names)
        self.calls: list[np.ndarray] = []

    def predict(self, packed):
        self.calls.append(np.array(packed, copy=True))
        return {
            name: np.full(
                self.space.dim_of(name),
                float(self.values[name]),
                dtype="float32",
            )
            for name in self.order
        }


class _VectorModel:
    """``forward()`` returns one packed vector."""

    def __init__(
        self, space: StateSpace, value: float = 0.0, size=None
    ) -> None:
        self.space = space
        self.value = float(value)
        self.size = size if size is not None else space.total_size
        self.calls: list[np.ndarray] = []

    def forward(self, packed):
        self.calls.append(np.array(packed, copy=True))
        return np.full(self.size, self.value, dtype="float32")


class _NeitherModel:
    """Exposes neither ``predict`` nor ``forward``."""


@pytest.fixture
def space() -> StateSpace:
    return _space()


# --------------------------------------------------------------------------- #
# ForcingSchedule
# --------------------------------------------------------------------------- #
class TestForcingSchedule:
    def test_len_and_contains(self, space):
        sched = ForcingSchedule(
            {"pumping": np.zeros((4, 3), dtype="float32")}, space=space
        )
        assert len(sched) == 4
        assert "pumping" in sched
        assert "head" not in sched

    def test_names_follow_space_order(self, space):
        sched = ForcingSchedule(
            {"pumping": np.zeros((2, 3), dtype="float32")}, space=space
        )
        assert sched.names == _parameter_names(space)
        assert list(iter(sched)) == list(sched.names)

    def test_space_identity_preserved(self, space):
        space_obj = _space()
        sched = ForcingSchedule(
            {"pumping": np.zeros((2, 3), dtype="float32")}, space=space_obj
        )
        assert sched.space is space_obj

    def test_rejects_non_state_space(self):
        with pytest.raises(TypeError, match="expects a StateSpace"):
            ForcingSchedule({"pumping": np.zeros((2, 3))}, space="nope")

    def test_missing_parameter_is_error(self, space):
        with pytest.raises(KeyError, match="missing parameter variable"):
            ForcingSchedule({}, space=space)

    def test_state_variable_is_rejected_as_forcing(self, space):
        with pytest.raises(KeyError, match="unknown or non-parameter"):
            ForcingSchedule(
                {
                    "pumping": np.zeros((2, 3), dtype="float32"),
                    "head": np.zeros((2, 3), dtype="float32"),
                },
                space=space,
            )

    def test_1d_array_is_held_constant(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full(3, 7.0, dtype="float32")}, space=space
        )
        assert sched.n_steps == 1
        assert np.allclose(sched.at_step(0)["pumping"], 7.0)

    def test_1d_wrong_size_rejected(self, space):
        with pytest.raises(ValueError, match="has size 2, expected 3"):
            ForcingSchedule(
                {"pumping": np.zeros(2, dtype="float32")}, space=space
            )

    def test_2d_wrong_width_rejected(self, space):
        with pytest.raises(ValueError, match="has width 4, expected 3"):
            ForcingSchedule(
                {"pumping": np.zeros((2, 4), dtype="float32")}, space=space
            )

    def test_3d_array_rejected(self, space):
        with pytest.raises(ValueError, match="must be 1-D or 2-D"):
            ForcingSchedule(
                {"pumping": np.zeros((2, 1, 3), dtype="float32")}, space=space
            )

    def test_caller_buffer_is_not_mutated(self, space):
        source = np.full((2, 3), 1.0, dtype="float32")
        sched = ForcingSchedule({"pumping": source}, space=space)
        source[:] = 99.0
        assert np.allclose(sched["pumping"], 1.0)

    def test_at_step_returns_copies(self, space):
        sched = ForcingSchedule(
            {"pumping": np.zeros((2, 3), dtype="float32")}, space=space
        )
        out = sched.at_step(0)
        out["pumping"][:] = 42.0
        assert np.allclose(sched.at_step(0)["pumping"], 0.0)

    def test_at_step_clamps_high(self, space):
        sched = ForcingSchedule(
            {"pumping": np.arange(6, dtype="float32").reshape(2, 3)},
            space=space,
        )
        assert np.allclose(sched.at_step(99)["pumping"], [3.0, 4.0, 5.0])

    def test_at_step_clamps_negative(self, space):
        sched = ForcingSchedule(
            {"pumping": np.arange(6, dtype="float32").reshape(2, 3)},
            space=space,
        )
        assert np.allclose(sched.at_step(-5)["pumping"], [0.0, 1.0, 2.0])

    def test_n_steps_is_max_across_variables(self):
        space = _two_forcings()
        sched = ForcingSchedule(
            {
                "pumping": np.zeros((5, 3), dtype="float32"),
                "recharge": np.full((1, 3), 2.0, dtype="float32"),
            },
            space=space,
        )
        assert sched.n_steps == 5
        # The constant (single-row) variable broadcasts to every step.
        assert np.allclose(sched.at_step(3)["recharge"], 2.0)

    def test_getitem_and_missing_key(self, space):
        payload = np.arange(6, dtype="float32").reshape(2, 3)
        sched = ForcingSchedule({"pumping": payload}, space=space)
        assert np.allclose(sched["pumping"], payload)
        with pytest.raises(KeyError):
            _ = sched["head"]

    def test_to_dict_is_json_friendly(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((2, 3), dtype="float32")}, space=space
        )
        blob = json.dumps(sched.to_dict())
        rebuilt = ForcingSchedule.from_dict(json.loads(blob), space=space)
        assert rebuilt.n_steps == 2
        assert np.allclose(rebuilt["pumping"], 1.0)

    def test_state_only_space_has_no_timesteps(self):
        state_only = StateSpace([VariableSpec("head", 3)])
        sched = ForcingSchedule({}, space=state_only)
        assert sched.n_steps == 0
        assert len(sched) == 0
        assert sched.names == ()


# --------------------------------------------------------------------------- #
# TrainingEnvelope
# --------------------------------------------------------------------------- #
class TestTrainingEnvelope:
    def test_contains_is_inclusive(self):
        env = TrainingEnvelope(
            mins={"pumping": np.zeros(3, dtype="float32")},
            maxs={"pumping": np.full(3, 10.0, dtype="float32")},
        )
        assert env.contains("pumping", np.zeros(3, dtype="float32"))
        assert env.contains("pumping", np.full(3, 10.0, dtype="float32"))
        assert not env.contains("pumping", np.full(3, 10.5, dtype="float32"))

    def test_contains_requires_every_element(self):
        env = TrainingEnvelope(
            mins={"pumping": np.zeros(3, dtype="float32")},
            maxs={"pumping": np.full(3, 10.0, dtype="float32")},
        )
        assert not env.contains("pumping", np.array([5.0, 5.0, 50.0]))

    def test_unknown_variable_rejected(self):
        env = TrainingEnvelope(
            mins={"pumping": np.zeros(3, dtype="float32")},
            maxs={"pumping": np.full(3, 1.0, dtype="float32")},
        )
        with pytest.raises(KeyError, match="unknown variable"):
            env.contains("head", np.zeros(3, dtype="float32"))

    def test_maxs_without_mins_rejected(self):
        with pytest.raises(ValueError, match="maxs without mins"):
            TrainingEnvelope(mins={}, maxs={"pumping": np.zeros(3)})

    def test_shape_mismatch_rejected(self):
        with pytest.raises(ValueError, match="different shapes"):
            TrainingEnvelope(
                mins={"pumping": np.zeros(3, dtype="float32")},
                maxs={"pumping": np.zeros(4, dtype="float32")},
            )

    def test_arrays_are_flattened(self):
        env = TrainingEnvelope(
            mins={"pumping": np.zeros((1, 3), dtype="float32")},
            maxs={"pumping": np.full((1, 3), 5.0, dtype="float32")},
        )
        assert env.mins["pumping"].shape == (3,)

    def test_from_trajectories_measures_parameter_slice_only(self, space):
        trajs = [
            np.ones((2, space.total_size), dtype="float32"),
            np.full((2, space.total_size), 4.0, dtype="float32"),
        ]
        # Push the state domain far outside the forcing domain: the envelope
        # must ignore it, otherwise the regime check would be meaningless.
        trajs[0][:, : space.state_size] = -500.0
        trajs[1][:, : space.state_size] = 500.0
        env = TrainingEnvelope.from_trajectories(trajs, space)
        assert list(env.mins) == ["pumping"]
        assert np.allclose(env.mins["pumping"], 1.0)
        assert np.allclose(env.maxs["pumping"], 4.0)

    def test_from_trajectories_is_per_element(self, space):
        traj = np.full((1, space.total_size), 0.0, dtype="float32")
        traj[0, space.state_size :] = [1.0, 5.0, 9.0]
        env = TrainingEnvelope.from_trajectories([traj], space)
        assert np.allclose(env.mins["pumping"], [1.0, 5.0, 9.0])
        assert np.allclose(env.maxs["pumping"], [1.0, 5.0, 9.0])

    def test_from_trajectories_rejects_empty(self, space):
        with pytest.raises(ValueError, match="no trajectories given"):
            TrainingEnvelope.from_trajectories([], space)

    def test_from_trajectories_rejects_wrong_width(self, space):
        with pytest.raises(ValueError, match="expected 9 for state space"):
            TrainingEnvelope.from_trajectories([np.zeros((2, 4))], space)

    def test_from_trajectories_skips_empty_frames(self, space):
        good = np.full((2, space.total_size), 3.0, dtype="float32")
        empty = np.zeros((0, space.total_size), dtype="float32")
        env = TrainingEnvelope.from_trajectories([empty, good], space)
        assert np.allclose(env.mins["pumping"], 3.0)
        assert np.allclose(env.maxs["pumping"], 3.0)

    def test_to_dict_is_json_friendly(self):
        env = TrainingEnvelope(
            mins={"pumping": np.zeros(2, dtype="float32")},
            maxs={"pumping": np.full(2, 1.0, dtype="float32")},
        )
        rebuilt = TrainingEnvelope.from_dict(json.loads(json.dumps(env.to_dict())))
        assert np.allclose(rebuilt.maxs["pumping"], 1.0)


# --------------------------------------------------------------------------- #
# classify_regime
# --------------------------------------------------------------------------- #
class TestClassifyRegime:
    @pytest.fixture
    def env(self):
        return TrainingEnvelope(
            mins={"pumping": np.zeros(3, dtype="float32")},
            maxs={"pumping": np.full(3, 10.0, dtype="float32")},
        )

    def test_missing_envelope_is_conservatively_extrapolation(
        self, space, env
    ):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 5.0, dtype="float32")}, space=space
        )
        assert classify_regime(sched, None) == REGIME_EXTRAPOLATION

    def test_inside_envelope_is_interpolation(self, space, env):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 5.0, dtype="float32")}, space=space
        )
        assert classify_regime(sched, env) == REGIME_INTERPOLATION

    def test_outside_envelope_is_extrapolation(self, space, env):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 1e4, dtype="float32")}, space=space
        )
        assert classify_regime(sched, env) == REGIME_EXTRAPOLATION

    def test_partly_inside_is_mixed(self, space, env):
        sched = ForcingSchedule(
            {
                "pumping": np.array(
                    [np.full(3, 5.0), np.full(3, 1e4)], dtype="float32"
                )
            },
            space=space,
        )
        assert classify_regime(sched, env) == REGIME_MIXED

    def test_broadcast_constant_forcing_uses_every_step(self, space, env):
        """A single-row forcing still has to be inside at every step."""
        inside = ForcingSchedule(
            {"pumping": np.full((1, 3), 5.0, dtype="float32")}, space=space
        )
        assert classify_regime(inside, env) == REGIME_INTERPOLATION
        outside = ForcingSchedule(
            {"pumping": np.full((1, 3), 50.0, dtype="float32")}, space=space
        )
        assert classify_regime(outside, env) == REGIME_EXTRAPOLATION

    def test_no_timesteps_rejected(self):
        state_only = StateSpace([VariableSpec("head", 3)])
        sched = ForcingSchedule({}, space=state_only)
        with pytest.raises(ValueError, match="schedule has no timesteps"):
            classify_regime(sched, None)

    def test_result_is_a_known_regime(self, space, env):
        sched = ForcingSchedule(
            {"pumping": np.full((1, 3), 1.0, dtype="float32")}, space=space
        )
        assert classify_regime(sched, env) in REGIMES

    def test_regime_constants(self):
        assert REGIMES == (
            REGIME_INTERPOLATION,
            REGIME_EXTRAPOLATION,
            REGIME_MIXED,
        )
        assert len(set(REGIMES)) == 3


# --------------------------------------------------------------------------- #
# ScenarioResult
# --------------------------------------------------------------------------- #
class TestScenarioResult:
    def test_len_getitem_iter(self, space):
        states = [_state(space), _state(space)]
        result = ScenarioResult(states=states, regime=REGIME_INTERPOLATION)
        assert len(result) == 2
        assert result[0] is states[0]
        assert len(list(result)) == 2

    def test_unknown_regime_rejected(self, space):
        with pytest.raises(ValueError, match="unknown regime"):
            ScenarioResult(states=[_state(space)], regime="guessed")

    def test_every_known_regime_accepted(self, space):
        for regime in REGIMES:
            result = ScenarioResult(states=[_state(space)], regime=regime)
            assert result.regime == regime

    def test_empty_result_has_no_space(self):
        result = ScenarioResult(states=[], regime=REGIME_INTERPOLATION)
        assert result.space is None
        assert result.trajectory == {}
        assert result.n_rebases == 0
        assert len(result) == 0

    def test_space_comes_from_first_state(self, space):
        space_obj = _space()
        result = ScenarioResult(
            states=[_state(space_obj)], regime=REGIME_INTERPOLATION
        )
        assert result.space is space_obj

    def test_n_rebases_counts_successes_only(self, space):
        result = ScenarioResult(
            states=[_state(space)],
            regime=REGIME_INTERPOLATION,
            rebase_log=[
                {"step": 0, "rebased": True},
                {"step": 1, "rebased": False},
            ],
        )
        assert result.n_rebases == 1

    def test_rebase_log_defaults_to_empty(self, space):
        result = ScenarioResult(states=[_state(space)], regime=REGIME_MIXED)
        assert result.rebase_log == []

    def test_trajectory_stack_shape(self, space):
        states = [
            MultiVariableState(
                space,
                {
                    spec.name: np.full(spec.size, float(step), dtype="float32")
                    for spec in space.specs
                },
            )
            for step in range(3)
        ]
        result = ScenarioResult(states=states, regime=REGIME_MIXED)
        traj = result.trajectory
        assert sorted(traj) == sorted(space.names)
        assert traj["head"].shape == (3, 3)
        assert np.allclose(traj["conc"][:, 0], [0.0, 1.0, 2.0])
        assert traj["head"].dtype == np.float32

    def test_to_dict_summary(self, space):
        result = ScenarioResult(
            states=[_state(space)],
            regime=REGIME_INTERPOLATION,
            rebase_log=[{"step": 0, "rebased": True}],
        )
        assert result.to_dict() == {
            "n_steps": 1,
            "regime": "interpolation",
            "rebase_count": 1,
        }
        assert json.dumps(result.to_dict())


# --------------------------------------------------------------------------- #
# rollout: input validation
# --------------------------------------------------------------------------- #
class TestRolloutValidation:
    def test_space_type_checked(self, space):
        with pytest.raises(TypeError, match="expects a StateSpace"):
            rollout(None, "nope", _state(space), None)

    def test_initial_state_type_checked(self, space):
        sched = ForcingSchedule(
            {"pumping": np.zeros((1, 3), dtype="float32")}, space=space
        )
        with pytest.raises(TypeError, match="MultiVariableState"):
            rollout(None, space, "nope", sched)

    def test_schedule_type_checked(self, space):
        with pytest.raises(TypeError, match="ForcingSchedule"):
            rollout(None, space, _state(space), "nope")

    def test_schedule_missing_parameter_rejected(self):
        space = _two_forcings()
        sched = ForcingSchedule(
            {
                "pumping": np.zeros((1, 3), dtype="float32"),
                "recharge": np.zeros((1, 3), dtype="float32"),
            },
            space=space,
        )
        # Bypass the constructor guard on purpose: rollout must not trust it.
        del sched.values["recharge"]
        with pytest.raises(ValueError, match="recharge"):
            rollout(_VectorModel(space), space, _state(space), sched)

    def test_no_timesteps_rejected(self):
        state_only = StateSpace([VariableSpec("head", 3)])
        sched = ForcingSchedule({}, space=state_only)
        with pytest.raises(ValueError, match="schedule has no timesteps"):
            rollout(_VectorModel(state_only), state_only, _state(state_only), sched)

    def test_model_without_interface_rejected(self, space):
        sched = ForcingSchedule(
            {"pumping": np.zeros((1, 3), dtype="float32")}, space=space
        )
        with pytest.raises(KeyError, match="neither predict"):
            rollout(_NeitherModel(), space, _state(space), sched)

    def test_wrong_output_width_rejected(self, space):
        sched = ForcingSchedule(
            {"pumping": np.zeros((2, 3), dtype="float32")}, space=space
        )
        with pytest.raises(ValueError, match="model produced 4 values"):
            rollout(_VectorModel(space, size=4), space, _state(space), sched)

    def test_initial_state_is_not_mutated(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((1, 3), 2.0, dtype="float32")}, space=space
        )
        initial = _state(space, head=0.0)
        before = initial.vector.copy()
        rollout(_VectorModel(space, value=1.0), space, initial, sched)
        assert np.array_equal(initial.vector, before)


# --------------------------------------------------------------------------- #
# rollout: prediction handling
# --------------------------------------------------------------------------- #
class TestRolloutPredictions:
    def test_forward_model_rolls_out(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((3, 3), 2.0, dtype="float32")}, space=space
        )
        result = rollout(_VectorModel(space, value=1.0), space, _state(space), sched)
        assert len(result) == 3
        assert np.allclose(result[0]["head"], 1.0)

    def test_mapping_model_rolls_out(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 2.0, dtype="float32")}, space=space
        )
        model = _MappingModel(
            space, {"head": 1.0, "conc": 2.0, "pumping": 9.0}
        )
        result = rollout(model, space, _state(space), sched)
        assert np.allclose(result[0]["head"], 1.0)
        assert np.allclose(result[0]["conc"], 2.0)

    def test_mapping_is_packed_by_name_not_dict_order(self, space):
        """Regression: a reversed mapping must not scramble the variables.

        The model returns its dict in reverse layout order.  If the packed
        vector were built by concatenating ``dict.values()`` the 999.0 forcing
        value would land in the ``head`` slots silently.  Packing by variable
        name through ``StateSpace.pack`` keeps every value in its own slot.
        """
        sched = ForcingSchedule(
            {"pumping": np.full((1, 3), 30.0, dtype="float32")}, space=space
        )
        model = _MappingModel(
            space,
            {"head": 10.0, "conc": 20.0, "pumping": 999.0},
            order=["pumping", "conc", "head"],
        )
        result = rollout(model, space, _state(space), sched)
        assert np.allclose(result[0]["head"], 10.0)
        assert np.allclose(result[0]["conc"], 20.0)

    def test_mapping_with_unknown_variable_is_loud(self, space):
        sched = ForcingSchedule(
            {"pumping": np.zeros((1, 3), dtype="float32")}, space=space
        )

        class _Bad:
            def predict(self, packed):
                return {"head": np.zeros(3), "temperature": np.zeros(3)}

        with pytest.raises(KeyError):
            rollout(_Bad(), space, _state(space), sched)

    def test_forcing_overrides_prediction(self, space):
        """Forcing is prescribed by the user, never taken from the model."""
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 42.0, dtype="float32")}, space=space
        )
        model = _MappingModel(
            space, {"head": 1.0, "conc": 2.0, "pumping": 0.0}
        )
        result = rollout(model, space, _state(space), sched)
        for state in result:
            assert np.allclose(state["pumping"], 42.0)

    def test_state_chain_uses_previous_prediction(self, space):
        """Each step consumes the previous step's output, not the initial."""

        class _Ramp:
            def __init__(self):
                self.n = 0

            def forward(self, packed):
                self.n += 1
                return np.full(space.total_size, float(self.n), dtype="float32")

        sched = ForcingSchedule(
            {"pumping": np.full((3, 3), 0.0, dtype="float32")}, space=space
        )
        result = rollout(_Ramp(), space, _state(space), sched)
        assert np.allclose(result[0]["head"], 1.0)
        assert np.allclose(result[1]["head"], 2.0)
        assert np.allclose(result[2]["head"], 3.0)

    def test_model_receives_the_running_state(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 5.0, dtype="float32")}, space=space
        )
        model = _VectorModel(space, value=0.0)
        rollout(model, space, _state(space, head=1.0), sched)
        assert len(model.calls) == 2
        # The forcing from step 0 must reach the model at step 1.
        assert np.allclose(model.calls[1][space.slice_of("pumping")], 5.0)


# --------------------------------------------------------------------------- #
# rollout: ground-truth anchoring
# --------------------------------------------------------------------------- #
class _StubEnv:
    """Minimal stand-in for the MODFLOW environments in ``flopy_surrogate.env``."""

    def __init__(
        self,
        space,
        value=0.0,
        width="total",
        as_tuple=False,
        fail=False,
    ):
        self.space = space
        self.value = float(value)
        self.width = width
        self.as_tuple = as_tuple
        self.fail = fail
        self.calls = []

    def step(self, **kwargs):
        self.calls.append(int(kwargs["n"]))
        if self.fail:
            raise RuntimeError("mf6 exploded")
        if self.width == "total":
            size = self.space.total_size
        else:
            size = self.space.state_size
        vec = np.full(size, self.value, dtype="float32")
        if self.as_tuple:
            return (vec,)
        return vec


class TestRolloutAnchoring:
    def test_no_env_means_no_rebase_log(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 1.0, dtype="float32")}, space=space
        )
        result = rollout(_VectorModel(space), space, _state(space), sched)
        assert result.rebase_log == []
        assert result.n_rebases == 0

    def test_total_width_ground_truth_anchors(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 1.0, dtype="float32")}, space=space
        )
        result = rollout(
            _VectorModel(space, value=0.0),
            space,
            _state(space),
            sched,
            env=_StubEnv(space, value=7.0),
        )
        assert result.n_rebases == 2
        assert np.allclose(result[0]["head"], 7.0)
        assert np.allclose(result[0]["conc"], 7.0)

    def test_state_width_ground_truth_anchors_state_only(self, space):
        """The environments emit a state-domain vector, not a packed one."""
        sched = ForcingSchedule(
            {"pumping": np.full((1, 3), 1.0, dtype="float32")}, space=space
        )
        result = rollout(
            _VectorModel(space, value=9.0),
            space,
            _state(space),
            sched,
            env=_StubEnv(space, value=3.0, width="state"),
        )
        assert np.allclose(result[0]["head"], 3.0)
        assert np.allclose(result[0]["conc"], 3.0)
        # Forcing stays the user's, never the environment's.
        assert np.allclose(result[0]["pumping"], 1.0)

    def test_tuple_ground_truth_is_unwrapped(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((1, 3), 1.0, dtype="float32")}, space=space
        )
        result = rollout(
            _VectorModel(space, value=0.0),
            space,
            _state(space),
            sched,
            env=_StubEnv(space, value=5.0, as_tuple=True),
        )
        assert np.allclose(result[0]["head"], 5.0)

    def test_horizon_controls_the_anchoring_interval(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((4, 3), 1.0, dtype="float32")}, space=space
        )
        model = _VectorModel(space, value=0.0)
        model.horizon = 2
        env = _StubEnv(space, value=2.0)
        result = rollout(model, space, _state(space), sched, env=env)
        assert [entry["step"] for entry in result.rebase_log] == [1, 3]
        assert result.n_rebases == 2
        assert env.calls == [2, 2]

    def test_horizon_zero_is_treated_as_one(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 1.0, dtype="float32")}, space=space
        )
        model = _VectorModel(space, value=0.0)
        model.horizon = 0
        result = rollout(
            model, space, _state(space), sched, env=_StubEnv(space, value=4.0)
        )
        assert result.n_rebases == 2

    def test_invalid_ground_truth_width_is_logged_not_raised(
        self, space, caplog
    ):
        """Anchoring is best effort: a bad width must not kill the scenario."""
        sched = ForcingSchedule(
            {"pumping": np.full((1, 3), 1.0, dtype="float32")}, space=space
        )

        class _BadWidth:
            """Returns 5 elements: neither the state width (6) nor total (9)."""

            def step(self, **kwargs):
                return np.zeros(5, dtype="float32")

        with caplog.at_level(logging.WARNING):
            result = rollout(
                _VectorModel(space, value=0.0),
                space,
                _state(space),
                sched,
                env=_BadWidth(),
            )
        assert result.n_rebases == 0
        assert result.rebase_log == [{"step": 0, "rebased": False}]
        # The surrogate prediction survives the failed anchor.
        assert np.allclose(result[0]["head"], 0.0)
        assert "ground-truth anchoring failed" in caplog.text

    def test_failing_env_keeps_rollout_running(self, space, caplog):
        """A throwing environment is logged; the rollout still completes."""
        sched = ForcingSchedule(
            {"pumping": np.full((3, 3), 1.0, dtype="float32")}, space=space
        )
        with caplog.at_level(logging.WARNING):
            result = rollout(
                _VectorModel(space, value=1.0),
                space,
                _state(space),
                sched,
                env=_StubEnv(space, fail=True),
            )
        assert len(result) == 3
        assert result.n_rebases == 0
        assert len(result.rebase_log) == 3
        assert all(not entry["rebased"] for entry in result.rebase_log)
        # Surrogate values carry the whole scenario.
        assert np.allclose(result[2]["head"], 1.0)


# --------------------------------------------------------------------------- #
# rollout: regime reporting
# --------------------------------------------------------------------------- #
class TestRolloutRegime:
    def test_interpolation_reported(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 5.0, dtype="float32")}, space=space
        )
        env = TrainingEnvelope(
            mins={"pumping": np.zeros(3, dtype="float32")},
            maxs={"pumping": np.full(3, 10.0, dtype="float32")},
        )
        result = rollout(
            _VectorModel(space, value=1.0),
            space,
            _state(space),
            sched,
            envelope=env,
        )
        assert result.regime == REGIME_INTERPOLATION

    def test_extrapolation_reported_without_envelope(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 5.0, dtype="float32")}, space=space
        )
        result = rollout(_VectorModel(space), space, _state(space), sched)
        assert result.regime == REGIME_EXTRAPOLATION

    def test_states_are_multi_variable_states(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 1.0, dtype="float32")}, space=space
        )
        result = rollout(_VectorModel(space), space, _state(space), sched)
        for state in result:
            assert isinstance(state, MultiVariableState)
            assert sorted(state.names) == sorted(space.names)

    def test_scenario_result_exposes_trajectory(self, space):
        sched = ForcingSchedule(
            {"pumping": np.full((3, 3), 1.0, dtype="float32")}, space=space
        )
        result = rollout(
            _VectorModel(space, value=2.0), space, _state(space), sched
        )
        assert result.space is space
        assert result.trajectory["head"].shape == (3, 3)
        assert sorted(result.trajectory) == sorted(space.names)


# --------------------------------------------------------------------------- #
# public export surface
# --------------------------------------------------------------------------- #
class TestExports:
    NAMES = [
        "ForcingSchedule",
        "TrainingEnvelope",
        "ScenarioResult",
        "classify_regime",
        "rollout",
        "REGIMES",
        "REGIME_INTERPOLATION",
        "REGIME_EXTRAPOLATION",
        "REGIME_MIXED",
    ]

    @pytest.mark.parametrize("name", NAMES)
    def test_exported_from_package(self, name):
        import flopy_surrogate

        assert hasattr(flopy_surrogate, name)
        assert name in flopy_surrogate.__all__

    @pytest.mark.parametrize("name", NAMES)
    def test_exported_from_core(self, name):
        from flopy_surrogate import core

        assert hasattr(core, name)
        assert name in core.__all__

    def test_private_helpers_are_not_exported(self):
        import flopy_surrogate.core.scenario as module

        for helper in ("_parameter_names", "_predict_packed"):
            assert helper not in module.__all__


# --------------------------------------------------------------------------- #
# regression: from_trajectories shape validation
# --------------------------------------------------------------------------- #
class TestFromTrajectoriesShape:
    """Guards the ``(T, total_size)`` contract ``from_trajectories`` documents.

    The original implementation validated ``reshape(-1).size`` against
    ``total_size``, which rejected every multi-timestep trajectory (the core
    transient case) while silently accepting a wrong-shaped array of the same
    element count.  Both directions are pinned here.
    """

    def test_multi_timestep_trajectory_is_accepted(self, space):
        """Every frame contributes, measured per element across frames.

        The pattern is chosen so the expected bounds can only arise if all
        three frames are counted: a single frame would give different bounds.
        """
        traj = np.zeros((3, space.total_size), dtype="float32")
        traj[0, space.state_size :] = [1.0, 2.0, 3.0]
        traj[1, space.state_size :] = [3.0, 2.0, 1.0]
        traj[2, space.state_size :] = [2.0, 1.0, 4.0]
        env = TrainingEnvelope.from_trajectories([traj], space)
        assert np.allclose(env.mins["pumping"], [1.0, 1.0, 1.0])
        assert np.allclose(env.maxs["pumping"], [3.0, 2.0, 4.0])

    def test_all_timesteps_contribute(self, space):
        low = np.zeros((2, space.total_size), dtype="float32")
        high = np.zeros((2, space.total_size), dtype="float32")
        low[:, space.state_size :] = 4.0
        high[:, space.state_size :] = 8.0
        env = TrainingEnvelope.from_trajectories([low, high], space)
        assert np.allclose(env.mins["pumping"], 4.0)
        assert np.allclose(env.maxs["pumping"], 8.0)

    def test_1d_trajectory_is_a_single_frame(self, space):
        vec = np.zeros(space.total_size, dtype="float32")
        vec[space.state_size :] = 5.0
        env = TrainingEnvelope.from_trajectories([vec], space)
        assert np.allclose(env.mins["pumping"], 5.0)
        assert np.allclose(env.maxs["pumping"], 5.0)

    def test_wrong_shape_right_size_is_rejected(self, space):
        """(3, 3) has 9 elements for total_size 9 but is not a valid frame."""
        assert 3 * 3 == space.total_size
        with pytest.raises(ValueError, match="has width 3, expected 9"):
            TrainingEnvelope.from_trajectories(
                [np.zeros((3, 3), dtype="float32")], space
            )

    def test_three_dimensional_trajectory_rejected(self, space):
        with pytest.raises(ValueError, match="must be 1-D or 2-D, got 3-D"):
            TrainingEnvelope.from_trajectories(
                [np.zeros((2, 3, 3), dtype="float32")], space
            )

    def test_wrong_width_names_the_offending_index(self, space):
        good = np.zeros((2, space.total_size), dtype="float32")
        bad = np.zeros((2, 4), dtype="float32")
        with pytest.raises(ValueError, match="trajectory 1"):
            TrainingEnvelope.from_trajectories([good, bad], space)

    def test_all_empty_trajectories_rejected(self, space):
        """No frames must not yield an unbounded, always-interpolation envelope."""
        empty = np.zeros((0, space.total_size), dtype="float32")
        with pytest.raises(ValueError, match="every trajectory is empty"):
            TrainingEnvelope.from_trajectories([empty, empty], space)

    def test_mixed_empty_and_real_still_measures(self, space):
        empty = np.zeros((0, space.total_size), dtype="float32")
        real = np.zeros((2, space.total_size), dtype="float32")
        real[:, space.state_size :] = 6.0
        env = TrainingEnvelope.from_trajectories([empty, real], space)
        assert np.allclose(env.mins["pumping"], 6.0)

    def test_measured_envelope_reports_interpolation(self, space):
        traj = np.zeros((4, space.total_size), dtype="float32")
        traj[:, space.state_size :] = np.linspace(0.0, 1.0, 4)[:, None]
        env = TrainingEnvelope.from_trajectories([traj], space)
        assert np.allclose(env.mins["pumping"], 0.0)
        assert np.allclose(env.maxs["pumping"], 1.0)
        sched = ForcingSchedule(
            {"pumping": np.full((2, 3), 0.5, dtype="float32")}, space=space
        )
        assert classify_regime(sched, env) == REGIME_INTERPOLATION

    def test_1d_trajectory_wrong_size_rejected(self, space):
        """A single frame with the wrong width is still an error."""
        with pytest.raises(ValueError, match="trajectory 0 has size 4"):
            TrainingEnvelope.from_trajectories(
                [np.zeros(4, dtype="float32")], space
            )


# --------------------------------------------------------------------------- #
# coverage: every output shape ``_predict_packed`` accepts
# --------------------------------------------------------------------------- #
class TestPredictPackedPaths:
    """``predict()`` and ``forward()`` each have several valid return shapes.

    Each branch is exercised with the shape a real caller would use: a mapping
    from :class:`MultiVariablePredictor`, a raw array from a hand-written
    model, and a torch tensor from a trained network.
    """

    def _sched(self, space):
        return ForcingSchedule(
            {"pumping": np.full((1, 3), 1.0, dtype="float32")}, space=space
        )

    def test_predict_returning_mapping_is_repacked(self, space):
        model = _MappingModel(
            space, {"head": 1.0, "conc": 2.0, "pumping": 0.0}
        )
        result = rollout(model, space, _state(space), self._sched(space))
        assert np.allclose(result[0]["head"], 1.0)

    def test_predict_returning_array_is_flattened(self, space):
        """A ``predict()`` that returns one flat array needs no mapping."""

        class _ArrayModel:
            def predict(self, packed):
                return np.full(
                    (1, space.total_size), 3.0, dtype="float64"
                )

        result = rollout(
            _ArrayModel(), space, _state(space), self._sched(space)
        )
        assert np.allclose(result[0]["head"], 3.0)
        assert np.allclose(result[0]["conc"], 3.0)

    def test_forward_returning_torch_tensor_is_converted(self, space):
        """The detach path is what every trained network actually hits."""
        torch = pytest.importorskip("torch")

        class _TensorModel:
            def forward(self, packed):
                return torch.full(
                    (1, space.total_size), 4.0, requires_grad=True
                )

        result = rollout(
            _TensorModel(), space, _state(space), self._sched(space)
        )
        assert np.allclose(result[0]["head"], 4.0)
        # Detached numpy, never an autograd-carrying tensor.
        assert isinstance(result[0]["head"], np.ndarray)
        assert result[0]["head"].dtype == np.float32

    def test_forward_returning_plain_array_skips_detach(self, space):
        class _PlainModel:
            def forward(self, packed):
                return np.full((1, space.total_size), 5.0, dtype="float32")

        result = rollout(
            _PlainModel(), space, _state(space), self._sched(space)
        )
        assert np.allclose(result[0]["conc"], 5.0)

    def test_predict_array_of_wrong_length_is_rejected(self, space):
        class _BadWidth:
            def predict(self, packed):
                return np.zeros(4, dtype="float32")

        with pytest.raises(ValueError, match="model produced 4 values"):
            rollout(
                _BadWidth(), space, _state(space), self._sched(space)
            )


# --------------------------------------------------------------------------- #
# simulation time axis (roadmap R8.3: states at requested simulation times)
# --------------------------------------------------------------------------- #
class TestScheduleTimeAxis:
    def test_times_default_to_none(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((3, 3), dtype="float32")}, space=space
        )
        assert sched.times is None

    def test_times_are_stored(self, space):
        times = [0.0, 1.0, 2.0]
        sched = ForcingSchedule(
            {"pumping": np.ones((3, 3), dtype="float32")},
            space=space,
            times=times,
        )
        assert sched.times is not None
        assert np.allclose(sched.times, times)
        assert sched.times.dtype == np.float64

    def test_caller_axis_buffer_is_not_aliased(self, space):
        times = np.arange(3, dtype=np.float64)
        sched = ForcingSchedule(
            {"pumping": np.ones((3, 3), dtype="float32")},
            space=space,
            times=times,
        )
        times[0] = 999.0
        assert float(sched.times[0]) == 0.0

    def test_non_1d_axis_rejected(self, space):
        with pytest.raises(ValueError, match="times must be 1-D"):
            ForcingSchedule(
                {"pumping": np.ones((3, 3), dtype="float32")},
                space=space,
                times=np.zeros((3, 1)),
            )

    def test_wrong_length_axis_rejected(self, space):
        with pytest.raises(ValueError, match="expected 3"):
            ForcingSchedule(
                {"pumping": np.ones((3, 3), dtype="float32")},
                space=space,
                times=[0.0, 1.0],
            )

    def test_non_finite_axis_rejected(self, space):
        with pytest.raises(ValueError, match="finite"):
            ForcingSchedule(
                {"pumping": np.ones((3, 3), dtype="float32")},
                space=space,
                times=[0.0, np.inf, 2.0],
            )

    def test_non_increasing_axis_rejected(self, space):
        with pytest.raises(ValueError, match="strictly increasing"):
            ForcingSchedule(
                {"pumping": np.ones((3, 3), dtype="float32")},
                space=space,
                times=[0.0, 2.0, 1.0],
            )

    def test_duplicate_times_rejected(self, space):
        with pytest.raises(ValueError, match="strictly increasing"):
            ForcingSchedule(
                {"pumping": np.ones((3, 3), dtype="float32")},
                space=space,
                times=[0.0, 1.0, 1.0],
            )

    def test_single_step_axis_accepted(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones(3, dtype="float32")}, space=space, times=[5.0]
        )
        assert sched.times is not None
        assert sched.times.size == 1

    def test_to_dict_omits_times_when_absent(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((2, 3), dtype="float32")}, space=space
        )
        assert "times" not in sched.to_dict()

    def test_to_dict_carries_times(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((2, 3), dtype="float32")},
            space=space,
            times=[0.0, 1.5],
        )
        payload = json.loads(json.dumps(sched.to_dict()))
        assert payload["times"] == [0.0, 1.5]

    def test_round_trip_preserves_axis(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((3, 3), dtype="float32")},
            space=space,
            times=[0.0, 1.0, 3.0],
        )
        rebuilt = ForcingSchedule.from_dict(
            json.loads(json.dumps(sched.to_dict())), space=space
        )
        assert rebuilt.times is not None
        assert np.allclose(rebuilt.times, [0.0, 1.0, 3.0])

    def test_round_trip_without_axis_stays_axis_free(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((3, 3), dtype="float32")}, space=space
        )
        rebuilt = ForcingSchedule.from_dict(
            json.loads(json.dumps(sched.to_dict())), space=space
        )
        assert rebuilt.times is None

    def test_payload_without_times_key_rebuilds(self, space):
        legacy = {
            "values": {"pumping": np.ones((2, 3), dtype="float32").tolist()},
            "n_steps": 2,
        }
        rebuilt = ForcingSchedule.from_dict(legacy, space=space)
        assert rebuilt.times is None
        assert rebuilt.n_steps == 2


class TestResultTimeAxis:
    """Roadmap R8.3: prediction of states at requested simulation times."""

    def _result(self, space, times, values=None):
        states = []
        for index, value in enumerate(values or [0.0] * 3):
            states.append(
                _state(space, head=float(value))
            )
        return ScenarioResult(
            states=states,
            regime=REGIME_INTERPOLATION,
            times=times,
        )

    def test_times_default_to_none(self, space):
        result = ScenarioResult(
            states=[_state(space)], regime=REGIME_INTERPOLATION
        )
        assert result.times is None
        assert result.time_span is None

    def test_time_span_reports_endpoints(self, space):
        result = self._result(space, [0.0, 1.0, 30.0])
        assert result.time_span == (0.0, 30.0)

    def test_empty_result_has_no_time_span(self, space):
        result = ScenarioResult(states=[], regime=REGIME_INTERPOLATION)
        assert result.time_span is None

    def test_wrong_length_times_rejected(self, space):
        with pytest.raises(ValueError, match="expected 3"):
            ScenarioResult(
                states=[_state(space)] * 3,
                regime=REGIME_INTERPOLATION,
                times=[0.0, 1.0],
            )

    def test_non_increasing_times_rejected(self, space):
        with pytest.raises(ValueError, match="strictly increasing"):
            ScenarioResult(
                states=[_state(space)] * 3,
                regime=REGIME_INTERPOLATION,
                times=[0.0, 3.0, 2.0],
            )

    def test_state_at_time_without_axis_is_rejected(self, space):
        result = ScenarioResult(
            states=[_state(space)], regime=REGIME_INTERPOLATION
        )
        with pytest.raises(ValueError, match="no time axis"):
            result.state_at_time(0.0)

    def test_state_at_time_on_empty_result_is_rejected(self, space):
        # An empty result never carries an axis: the axis length is validated
        # against the state count, so zero states implies no timeline.
        result = ScenarioResult(states=[], regime=REGIME_INTERPOLATION)
        assert result.times is None
        with pytest.raises(ValueError, match="holds no states"):
            result.state_at_time(0.0)

    def test_empty_result_with_axis_is_rejected(self, space):
        with pytest.raises(ValueError, match="expected 0"):
            ScenarioResult(
                states=[], regime=REGIME_INTERPOLATION, times=[0.0]
            )

    def test_state_at_time_below_span_is_rejected(self, space):
        result = self._result(space, [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="outside the"):
            result.state_at_time(0.0)

    def test_state_at_time_above_span_is_rejected(self, space):
        result = self._result(space, [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="outside the"):
            result.state_at_time(99.0)

    def test_state_at_time_on_single_step_returns_that_state(self, space):
        result = ScenarioResult(
            states=[_state(space, head=7.0)],
            regime=REGIME_INTERPOLATION,
            times=[4.0],
        )
        assert float(result.state_at_time(4.0)["head"][0]) == 7.0

    def test_state_at_time_on_a_timestep_is_exact(self, space):
        result = self._result(
            space, [0.0, 1.0, 2.0], values=[0.0, 5.0, 10.0]
        )
        state = result.state_at_time(1.0)
        assert np.allclose(state["head"], 5.0)

    def test_state_at_time_interpolates_between_steps(self, space):
        result = self._result(
            space, [0.0, 2.0], values=[0.0, 1.0]
        )
        # Linear blend at the midpoint of [0, 2] must be 0.25, not either
        # endpoint: clamping or an off-by-one window would fail here.
        state = result.state_at_time(0.5)
        assert float(state["head"][0]) == pytest.approx(0.25)

    def test_state_at_time_interpolates_every_variable(self, space):
        states = [
            _state(space, head=0.0, conc=0.0),
            _state(space, head=2.0, conc=10.0),
        ]
        result = ScenarioResult(
            states=states,
            regime=REGIME_INTERPOLATION,
            times=[0.0, 4.0],
        )
        state = result.state_at_time(2.0)
        assert float(state["head"][0]) == pytest.approx(1.0)
        assert float(state["conc"][0]) == pytest.approx(5.0)

    def test_state_at_time_accepts_span_endpoints(self, space):
        result = self._result(
            space, [1.0, 5.0], values=[3.0, 8.0]
        )
        assert float(result.state_at_time(1.0)["head"][0]) == 3.0
        assert float(result.state_at_time(5.0)["head"][0]) == 8.0


class TestRolloutTimeAxis:
    """The schedule's time axis travels onto the result."""

    def _model(self, space):
        return _MappingModel(
            space, {"head": 0.0, "conc": 0.0, "pumping": 0.0}
        )

    def test_rollout_propagates_the_schedule_axis(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((3, 3), dtype="float32")},
            space=space,
            times=[0.0, 10.0, 25.0],
        )
        result = rollout(self._model(space), space, _state(space), sched)
        assert result.times is not None
        assert np.allclose(result.times, [0.0, 10.0, 25.0])
        assert result.time_span == (0.0, 25.0)

    def test_rollout_without_axis_stays_axis_free(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((3, 3), dtype="float32")}, space=space
        )
        result = rollout(self._model(space), space, _state(space), sched)
        assert result.times is None
        assert result.time_span is None

    def test_rollout_result_supports_time_queries(self, space):
        sched = ForcingSchedule(
            {"pumping": np.ones((2, 3), dtype="float32")},
            space=space,
            times=[0.0, 20.0],
        )
        result = rollout(self._model(space), space, _state(space), sched)
        state = result.state_at_time(10.0)
        assert sorted(state.values) == sorted(space.names)
        assert state.vector.shape == (space.total_size,)
