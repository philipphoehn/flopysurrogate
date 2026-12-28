"""Regression tests for roadmap R8.4's observation time axis.

Covers the ``step`` field on :class:`~flopy_surrogate.core.inverse.Observation`,
the refusal of temporal entries in a flat
:class:`~flopy_surrogate.core.inverse.ObservationSet`, and the per-step grouping
done by :class:`~flopy_surrogate.core.transient.TransientObservationSet`.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from flopy_surrogate.core.inverse import Observation, ObservationSet
from flopy_surrogate.core.state import StateSpace, VariableSpec
from flopy_surrogate.core.transient import TransientObservationSet


# --------------------------------------------------------------------------- #
# builders
# --------------------------------------------------------------------------- #
def make_space():
    """Two observed variables so grouping and ordering are both testable."""
    return StateSpace(
        [
            VariableSpec("head", 4, shape=(2, 2)),
            VariableSpec("conc", 4, shape=(2, 2)),
        ]
    )


def make_entry(step=0, *, variable="head", index=0, value=1.0, weight=1.0):
    """One temporal measurement."""
    return Observation(
        variable,
        [index],
        [value],
        weight,
        None,
        step,
    )


def make_series(space=None):
    """Two steps, each measuring head and conc."""
    space = space or make_space()
    return TransientObservationSet(
        space,
        [
            Observation("head", [0], [1.0], name="h0", step=0),
            Observation("conc", [1], [0.5], name="c0", step=0),
            Observation("head", [0], [2.0], name="h1", step=1),
            Observation("conc", [1], [0.75], name="c1", step=1),
        ],
    )


def make_frames(values=None, steps=(0, 1)):
    """Perfect-fit predictions for every step."""
    values = values or {}
    return {
        step: {
            "head": _field(1.0 + step, values),
            "conc": _field(0.5 + 0.25 * step, values),
        }
        for step in steps
    }


def _field(value, values):
    """A flat four-element field filled with *value*, or *values* if given."""
    field = np.full(4, float(value))
    if values:
        field[:] = values
    return field


# --------------------------------------------------------------------------- #
# Observation.step validation
# --------------------------------------------------------------------------- #
def test_observation_step_defaults_to_none():
    assert Observation("head", [0], [1.0]).step is None


def test_observation_accepts_zero_step():
    assert Observation("head", [0], [1.0], step=0).step == 0


def test_observation_accepts_numpy_integer_step():
    step = Observation("head", [0], [1.0], step=np.int64(4)).step
    assert step == 4
    assert type(step) is int


def test_observation_rejects_fractional_step():
    with pytest.raises(ValueError, match="non-negative integer"):
        Observation("head", [0], [1.0], step=1.5)


def test_observation_rejects_negative_step():
    with pytest.raises(ValueError, match="non-negative integer"):
        Observation("head", [0], [1.0], step=-1)


@pytest.mark.parametrize("bad", [True, False, "2", 2.0, [0]])
def test_observation_rejects_non_integer_step_types(bad):
    """``bool`` is refused even though it subclasses ``int``."""
    with pytest.raises(ValueError, match="non-negative integer"):
        Observation("head", [0], [1.0], step=bad)


def test_observation_positional_construction_unchanged():
    entry = Observation("head", [0], [1.0], 2.0, "well A")
    assert (entry.name, entry.weight, entry.step) == ("well A", 2.0, None)


# --------------------------------------------------------------------------- #
# ObservationSet refuses temporal entries
# --------------------------------------------------------------------------- #
def test_flat_set_rejects_temporal_entry():
    """A flat set addresses one snapshot, so a step would be dropped."""
    with pytest.raises(ValueError, match="single snapshot"):
        ObservationSet(make_space(), [make_entry(step=2)])


def test_flat_set_rejection_lists_every_offending_step():
    space = make_space()
    entries = [
        Observation("head", [0], [1.0], step=3),
        Observation("head", [1], [2.0], step=1),
        Observation("head", [2], [3.0], step=3),
    ]
    with pytest.raises(ValueError, match=r"\[1, 3\]"):
        ObservationSet(space, entries)


def test_flat_set_still_accepts_snapshots():
    space = make_space()
    flat = ObservationSet(space, [Observation("head", [0], [1.0])])
    assert "step" not in flat.to_dict()["observations"][0]


def test_flat_set_round_trip_preserves_snapshot_payload():
    space = make_space()
    flat = ObservationSet(space, [Observation("head", [0, 3], [1.0, 2.0])])
    restored = ObservationSet.from_dict(json.loads(json.dumps(flat.to_dict())))
    assert restored.to_dict() == flat.to_dict()


# --------------------------------------------------------------------------- #
# TransientObservationSet construction guards
# --------------------------------------------------------------------------- #
def test_transient_requires_state_space():
    with pytest.raises(TypeError, match="must be a StateSpace"):
        TransientObservationSet(object(), [make_entry()])


def test_transient_rejects_empty_observations():
    with pytest.raises(ValueError, match="at least one observation"):
        TransientObservationSet(make_space(), [])


def test_transient_rejects_non_observation_entry():
    with pytest.raises(TypeError, match="expected Observation"):
        TransientObservationSet(make_space(), ["head"])


def test_transient_rejects_stepless_observation():
    with pytest.raises(ValueError, match="every observation needs a step"):
        TransientObservationSet(
            make_space(),
            [Observation("head", [0], [1.0], name="early"), make_entry(step=1)],
        )


def test_transient_rejects_steps_not_dense_from_zero():
    with pytest.raises(ValueError, match="dense from zero"):
        TransientObservationSet(make_space(), [make_entry(step=1), make_entry(step=2)])


def test_transient_rejects_gap_in_steps():
    entries = [make_entry(step=0), make_entry(step=2)]
    with pytest.raises(ValueError, match=r"\[0, 2\]"):
        TransientObservationSet(make_space(), entries)


def test_transient_rejects_unknown_variable_via_snapshot_set():
    with pytest.raises((KeyError, ValueError)):
        TransientObservationSet(make_space(), [make_entry(variable="nope")])


def test_transient_rejects_index_outside_variable():
    """Index bounds come from ObservationSet, not a second copy of the rule."""
    with pytest.raises((ValueError, KeyError, IndexError)):
        TransientObservationSet(make_space(), [make_entry(index=99)])


# --------------------------------------------------------------------------- #
# description
# --------------------------------------------------------------------------- #
def test_transient_reports_steps_and_counts():
    series = make_series()
    assert series.steps == (0, 1)
    assert series.n_steps == 2
    assert series.n_observations == 4
    assert len(series) == 4


def test_transient_n_observations_counts_measured_values():
    """Two values in one observation count as two, not one."""
    series = TransientObservationSet(
        make_space(),
        [Observation("head", [0, 1], [1.0, 2.0], step=0)],
    )
    assert series.n_observations == 2
    assert len(series) == 2


def test_transient_variables_follow_first_appearance_order():
    series = TransientObservationSet(
        make_space(),
        [Observation("conc", [0], [1.0], step=0), Observation("head", [0], [1.0], step=1)],
    )
    assert series.variables == ("conc", "head")


def test_transient_exposes_observations_in_supplied_order():
    series = make_series()
    assert [one.name for one in series.observations] == ["h0", "c0", "h1", "c1"]


def test_transient_exposes_its_space():
    space = make_space()
    assert TransientObservationSet(space, [make_entry()]).space is space


def test_transient_sets_returns_a_copy():
    series = make_series()
    mapping = series.sets()
    mapping.clear()
    assert sorted(series.sets()) == [0, 1]


def test_transient_every_group_is_an_ordinary_observation_set():
    series = make_series()
    for step, group in series.sets().items():
        assert isinstance(group, ObservationSet)
        assert group.n_observations == 2


def test_transient_snapshot_returns_the_group():
    series = make_series()
    assert series.snapshot(1) is series.sets()[1]


def test_transient_snapshot_rejects_unknown_step():
    with pytest.raises(KeyError, match="no observations at step 7"):
        make_series().snapshot(7)


def test_transient_snapshot_rejects_non_integer_step():
    """``int(0.5)`` would silently return step zero."""
    with pytest.raises(ValueError, match="must be an integer"):
        make_series().snapshot(0.5)


@pytest.mark.parametrize("bad", [True, "0", 1.0, None])
def test_transient_snapshot_rejects_non_integer_step_types(bad):
    with pytest.raises(ValueError, match="must be an integer"):
        make_series().snapshot(bad)


def test_transient_repr_reports_shape():
    text = repr(make_series())
    assert "TransientObservationSet" in text
    assert "n_steps=2" in text
    assert "n_observations=4" in text


# --------------------------------------------------------------------------- #
# prediction validation
# --------------------------------------------------------------------------- #
def test_transient_rejects_prediction_missing_a_step():
    with pytest.raises(KeyError, match="missing for step"):
        make_series().misfit(make_frames(steps=(0,)))


def test_transient_rejects_prediction_with_unobserved_step():
    with pytest.raises(KeyError, match="unobserved step"):
        make_series().misfit(make_frames(steps=(0, 1, 2)))


@pytest.mark.parametrize("bad_key", ["0", 0.5, None])
def test_transient_rejects_non_integer_prediction_keys(bad_key):
    series = make_series()
    frames = make_frames()
    frames[bad_key] = frames[1]
    with pytest.raises(KeyError, match="integer steps"):
        series.misfit(frames)


def test_transient_rejects_bool_prediction_key():
    """``bool`` subclasses ``int``, so ``True`` would otherwise mean step one.

    The dict must not already hold ``1``: ``True == 1`` collides on hash, so
    ``frames[True] = ...`` would only overwrite that entry and the bool key
    would never reach the guard.
    """
    series = make_series()
    frames = make_frames()
    bool_keyed = {0: frames[0], True: frames[1]}
    assert any(isinstance(key, bool) for key in bool_keyed)
    with pytest.raises(KeyError, match="integer steps"):
        series.misfit(bool_keyed)


def test_transient_accepts_numpy_integer_prediction_keys():
    series = make_series()
    frames = {np.int64(step): frame for step, frame in make_frames().items()}
    assert series.misfit(frames) == 0.0


def test_transient_per_step_and_residual_share_the_validation():
    series = make_series()
    for method in (series.per_step, series.residual, series.misfit):
        with pytest.raises(KeyError):
            method(make_frames(steps=(0,)))


# --------------------------------------------------------------------------- #
# objective
# --------------------------------------------------------------------------- #
def test_transient_misfit_is_zero_for_a_perfect_fit():
    assert make_series().misfit(make_frames()) == 0.0


def test_transient_misfit_grows_with_the_error():
    series = make_series()
    frames = make_frames()
    frames[1]["head"] = np.full(4, 5.0)
    assert series.misfit(frames) > 0.0


def test_transient_per_step_split_sums_to_the_total():
    series = make_series()
    frames = make_frames()
    frames[0]["head"] = np.full(4, 3.0)
    frames[1]["head"] = np.full(4, 9.0)
    per_step = series.per_step(frames)
    assert sorted(per_step) == [0, 1]
    assert sum(per_step.values()) == pytest.approx(series.misfit(frames))


def test_transient_misfit_equals_the_sum_of_snapshot_misfits():
    """A transient fit stays in the same units as a snapshot fit."""
    series = make_series()
    frames = make_frames()
    frames[1]["head"] = np.full(4, 9.0)
    total = sum(
        group.misfit(frames[step]) for step, group in series.sets().items()
    )
    assert series.misfit(frames) == pytest.approx(total)


def test_transient_residual_has_one_entry_per_measurement():
    series = make_series()
    residual = series.residual(make_frames())
    assert residual.shape == (4,)
    assert np.allclose(residual, 0.0)


def test_transient_residual_is_weighted():
    """Weights multiply the residual, per step."""
    series = TransientObservationSet(
        make_space(),
        [Observation("head", [0], [1.0], weight=2.0, step=0)],
    )
    frames = {0: {"head": np.full(4, 1.5)}}
    assert abs(series.residual(frames)[0]) == pytest.approx(1.0)


def test_transient_residual_orders_steps_ascending():
    """Steps ascending, then supplied order within each step."""
    series = TransientObservationSet(
        make_space(),
        [
            Observation("head", [2], [100.0], step=1),
            Observation("head", [1], [10.0], step=0),
        ],
    )
    frames = {
        0: {"head": np.full(4, 0.0)},
        1: {"head": np.full(4, 0.0)},
    }
    residual = series.residual(frames)
    assert residual[0] == pytest.approx(-10.0)
    assert residual[1] == pytest.approx(-100.0)


def test_transient_rejects_prediction_missing_a_variable():
    series = make_series()
    frames = make_frames()
    frames[0] = {"head": frames[0]["head"]}
    with pytest.raises(KeyError, match="missing for variable"):
        series.misfit(frames)


# --------------------------------------------------------------------------- #
# serialisation
# --------------------------------------------------------------------------- #
def test_transient_to_dict_always_writes_the_step():
    payload = make_series().to_dict()
    assert len(payload["observations"]) == 4
    assert sorted(one["step"] for one in payload["observations"]) == [0, 0, 1, 1]


def test_transient_round_trip_through_json():
    series = make_series()
    restored = TransientObservationSet.from_dict(
        json.loads(json.dumps(series.to_dict()))
    )
    assert restored.to_dict() == series.to_dict()


def test_transient_round_trip_preserves_stepless_none():
    """``from_dict`` tolerates a payload without ``step``, then the guard fires."""
    payload = make_series().to_dict()
    for entry in payload["observations"]:
        del entry["step"]
    with pytest.raises(ValueError, match="every observation needs a step"):
        TransientObservationSet.from_dict(payload)


def test_transient_round_trip_matches_per_step_misfit():
    series = make_series()
    frames = make_frames()
    frames[0]["head"] = np.full(4, 4.0)
    restored = TransientObservationSet.from_dict(json.loads(json.dumps(series.to_dict())))
    assert restored.per_step(frames) == pytest.approx(series.per_step(frames))


# --------------------------------------------------------------------------- #
# export surface
# --------------------------------------------------------------------------- #
def test_transient_observation_set_is_exported_from_both_packages():
    import flopy_surrogate
    import flopy_surrogate.core

    assert "TransientObservationSet" in flopy_surrogate.__all__
    assert "TransientObservationSet" in flopy_surrogate.core.__all__
    assert (
        flopy_surrogate.TransientObservationSet
        is flopy_surrogate.core.TransientObservationSet
        is TransientObservationSet
    )
