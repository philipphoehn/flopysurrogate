"""Tests for the generalised multi-variable state representation (R8.1)."""

from __future__ import annotations

import numpy as np
import pytest

from flopy_surrogate.core.state import (
    DOMAINS,
    MultiVariableState,
    StateSpace,
    VariableSpec,
)


# --------------------------------------------------------------------------- #
# VariableSpec
# --------------------------------------------------------------------------- #
def test_variable_spec_basics() -> None:
    spec = VariableSpec("head", 4, shape=(1, 2, 2), units="m")
    assert spec.name == "head"
    assert spec.size == 4
    assert spec.shape == (1, 2, 2)
    assert spec.units == "m"
    assert spec.is_state
    assert not spec.is_parameter


def test_variable_spec_parameter_domain() -> None:
    spec = VariableSpec("recharge", 4, domain="parameter")
    assert spec.is_parameter
    assert not spec.is_state


def test_variable_spec_default_domain_is_state() -> None:
    assert VariableSpec("head", 2).domain == "state"
    assert DOMAINS == ("state", "parameter")


def test_variable_spec_empty_name_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        VariableSpec("", 4)


def test_variable_spec_whitespace_name_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        VariableSpec("   ", 4)


def test_variable_spec_non_string_name_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        VariableSpec(7, 4)


@pytest.mark.parametrize("size", [0, -1])
def test_variable_spec_non_positive_size_rejected(size: int) -> None:
    with pytest.raises(ValueError, match="size must be >= 1"):
        VariableSpec("head", size)


def test_variable_spec_shape_product_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        VariableSpec("head", 5, shape=(1, 2, 2))


def test_variable_spec_shape_entry_must_be_positive() -> None:
    with pytest.raises(ValueError, match="shape entries must be >= 1"):
        VariableSpec("head", 4, shape=(1, 0, 4))


def test_variable_spec_unknown_domain_rejected() -> None:
    with pytest.raises(ValueError, match="domain must be one of"):
        VariableSpec("head", 4, domain="velocity")


def test_variable_spec_grid_must_multiply_to_size() -> None:
    spec = VariableSpec("head", 4, grid=(1, 2, 2))
    assert spec.grid == (1, 2, 2)
    with pytest.raises(ValueError, match="does not multiply"):
        VariableSpec("head", 5, grid=(1, 2, 2))


def test_variable_spec_grid_must_be_triple() -> None:
    with pytest.raises(ValueError, match=r"grid must be \(nlay, nrow, ncol\)"):
        VariableSpec("head", 4, grid=(2, 2))


def test_variable_spec_frozen_and_size_coerced_to_int() -> None:
    spec = VariableSpec("head", 4.0)
    assert spec.size == 4
    assert isinstance(spec.size, int)
    with pytest.raises(Exception):
        spec.name = "other"


def test_variable_spec_reshape_uses_declared_shape() -> None:
    spec = VariableSpec("head", 4, shape=(1, 2, 2))
    field = spec.reshape(np.arange(4))
    assert field.shape == (1, 2, 2)
    assert field.dtype == np.float32


def test_variable_spec_reshape_without_shape_raises() -> None:
    with pytest.raises(ValueError, match="declares no shape"):
        VariableSpec("head", 4).reshape([1, 2, 3, 4])


def test_variable_spec_dict_roundtrip() -> None:
    spec = VariableSpec(
        "concentration", 6, shape=(2, 3), domain="state", units="mg/l", model="gwt0", grid=(2, 3, 1)
    )
    payload = spec.to_dict()
    assert payload["shape"] == [2, 3]
    assert payload["grid"] == [2, 3, 1]
    rebuilt = VariableSpec.from_dict(payload)
    assert rebuilt == spec


def test_variable_spec_dict_roundtrip_without_shape() -> None:
    spec = VariableSpec("head", 4, units="m")
    assert VariableSpec.from_dict(spec.to_dict()) == spec


def test_variable_spec_dict_is_json_friendly() -> None:
    import json

    payload = VariableSpec("head", 4, shape=(1, 2, 2), grid=(1, 2, 2)).to_dict()
    assert json.loads(json.dumps(payload)) == payload


# --------------------------------------------------------------------------- #
# StateSpace
# --------------------------------------------------------------------------- #
def _two_var_space() -> StateSpace:
    return StateSpace(
        [
            VariableSpec("head", 6, shape=(2, 3), units="m"),
            VariableSpec("concentration", 6, shape=(2, 3), units="mg/l"),
        ],
        name="gwf0+gwt0",
    )


def test_state_space_order_and_sizes() -> None:
    space = _two_var_space()
    assert space.names == ("head", "concentration")
    assert space.total_size == 12
    assert len(space) == 2
    assert "head" in space
    assert "salinity" not in space


def test_state_space_slices_are_contiguous_in_declaration_order() -> None:
    space = _two_var_space()
    assert space.slice_of("head") == slice(0, 6)
    assert space.slice_of("concentration") == slice(6, 12)
    assert space.dim_of("concentration") == 6


def test_state_space_from_mapping_preserves_insertion_order() -> None:
    specs = {
        "temperature": VariableSpec("temperature", 4, shape=(1, 2, 2)),
        "head": VariableSpec("head", 4, shape=(1, 2, 2)),
    }
    space = StateSpace(specs)
    assert space.names == ("temperature", "head")


def test_state_space_iteration_yields_specs() -> None:
    space = _two_var_space()
    assert [spec.name for spec in space] == ["head", "concentration"]
    assert space["head"].units == "m"


def test_state_space_empty_rejected() -> None:
    with pytest.raises(ValueError, match="at least one VariableSpec"):
        StateSpace([])


def test_state_space_rejects_non_spec_entry() -> None:
    with pytest.raises(TypeError, match="VariableSpec instances"):
        StateSpace(["head"])


def test_state_space_duplicate_names_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate variable name"):
        StateSpace([VariableSpec("head", 4), VariableSpec("head", 4)])


def test_state_space_unknown_variable_raises() -> None:
    space = _two_var_space()
    with pytest.raises(KeyError, match="unknown variable 'salinity'"):
        space.dim_of("salinity")


# --------------------------------------------------------------------------- #
# pack / unpack
# --------------------------------------------------------------------------- #
def test_pack_places_variables_in_declaration_order() -> None:
    """Regression guard: layout order defines the flat vector."""
    space = _two_var_space()
    vector = space.pack(
        {"head": np.arange(6, dtype="float32"), "concentration": np.full(6, 10.0, "float32")}
    )
    assert vector.shape == (12,)
    assert vector[:6].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert vector[6:].tolist() == [10.0] * 6


def test_pack_unpack_roundtrip_is_lossless() -> None:
    """Regression guard: unpack must slice the flat vector by (start, stop)."""
    space = _two_var_space()
    head = np.arange(6, dtype="float32")
    conc = (np.arange(6) * 0.5 + 1.0).astype("float32")
    parts = space.unpack(space.pack({"head": head, "concentration": conc}))
    np.testing.assert_array_equal(parts["head"], head)
    np.testing.assert_array_equal(parts["concentration"], conc)


def test_pack_accepts_nested_arrays_of_declared_size() -> None:
    space = _two_var_space()
    vector = space.pack(
        {"head": np.zeros((2, 3)), "concentration": np.ones((2, 3))}
    )
    assert vector.shape == (12,)
    assert float(vector[6:].sum()) == 6.0


def test_pack_rejects_missing_variable() -> None:
    space = _two_var_space()
    with pytest.raises(KeyError, match="missing variable"):
        space.pack({"head": np.zeros(6, dtype="float32")})


def test_pack_rejects_unknown_variable() -> None:
    space = _two_var_space()
    with pytest.raises(KeyError, match="unknown variable"):
        space.pack(
            {"head": np.zeros(6, "float32"), "concentration": np.zeros(6, "float32"), "x": 0.0}
        )


def test_pack_rejects_wrong_size() -> None:
    space = _two_var_space()
    with pytest.raises(ValueError, match="has size 3, expected 6"):
        space.pack({"head": np.zeros(3, "float32"), "concentration": np.zeros(6, "float32")})


def test_unpack_rejects_wrong_length() -> None:
    space = _two_var_space()
    with pytest.raises(ValueError, match="expected 12"):
        space.unpack(np.zeros(5, dtype="float32"))


def test_state_space_dict_roundtrip() -> None:
    space = _two_var_space()
    payload = space.to_dict()
    assert payload["name"] == "gwf0+gwt0"
    assert payload["total_size"] == 12
    assert StateSpace.from_dict(payload).names == space.names


# --------------------------------------------------------------------------- #
# domain filtering, projection, sub-spaces
# --------------------------------------------------------------------------- #
def test_state_and_parameter_filtering() -> None:
    space = StateSpace(
        [
            VariableSpec("head", 4, shape=(1, 2, 2)),
            VariableSpec("recharge", 4, domain="parameter"),
            VariableSpec("concentration", 4, shape=(1, 2, 2)),
        ]
    )
    assert space.state_names == ("head", "concentration")
    assert space.parameter_specs[0].name == "recharge"
    assert space.state_size == 8
    assert space.total_size == 12


def test_state_space_subspace_excludes_parameters() -> None:
    space = StateSpace(
        [
            VariableSpec("head", 4),
            VariableSpec("recharge", 4, domain="parameter"),
        ]
    )
    sub = space.state_space()
    assert sub.names == ("head",)
    assert sub.total_size == 4


def test_state_space_subspace_without_state_variable_raises() -> None:
    space = StateSpace([VariableSpec("recharge", 4, domain="parameter")])
    with pytest.raises(ValueError, match="no state-domain variable"):
        space.state_space()


def test_project_reorders_and_subsets() -> None:
    space = _two_var_space()
    sub = space.project(["concentration", "head"])
    assert sub.names == ("concentration", "head")
    assert sub.total_size == 12
    assert sub.slice_of("concentration") == slice(0, 6)


def test_project_unknown_name_raises() -> None:
    with pytest.raises(KeyError, match="unknown variable"):
        _two_var_space().project(["nope"])


def test_is_single_variable() -> None:
    assert StateSpace([VariableSpec("head", 4)]).is_single_variable
    assert not _two_var_space().is_single_variable


# --------------------------------------------------------------------------- #
# MultiVariableState
# --------------------------------------------------------------------------- #
def test_state_field_returns_declared_shape() -> None:
    space = _two_var_space()
    state = MultiVariableState(
        space,
        {"head": np.arange(6, dtype=float), "concentration": np.zeros(6, dtype=float)},
    )
    assert state.field("head").shape == (2, 3)
    assert state.field("head").dtype == np.float32
    assert len(state) == 2
    assert state.names == space.names


def test_state_vector_matches_pack_layout() -> None:
    space = _two_var_space()
    head = np.arange(6, dtype=float)
    conc = np.full(6, 3.0)
    state = MultiVariableState(space, {"head": head, "concentration": conc})
    np.testing.assert_array_equal(state.vector, space.pack({"head": head, "concentration": conc}))


def test_state_getitem_and_get() -> None:
    space = _two_var_space()
    state = MultiVariableState(space, {"head": np.zeros(6), "concentration": np.ones(6)})
    np.testing.assert_array_equal(state["head"], np.zeros(6, dtype=np.float32))
    assert state.get("missing") is None
    np.testing.assert_array_equal(state.get("missing", 5.0), 5.0)


def test_state_rejects_missing_variable() -> None:
    space = _two_var_space()
    with pytest.raises(KeyError, match="missing variable"):
        MultiVariableState(space, {"head": np.zeros(6)})


def test_state_rejects_unknown_variable() -> None:
    space = _two_var_space()
    with pytest.raises(KeyError, match="unknown variable"):
        MultiVariableState(
            space, {"head": np.zeros(6), "concentration": np.zeros(6), "x": np.zeros(1)}
        )


def test_state_rejects_wrong_size() -> None:
    space = _two_var_space()
    with pytest.raises(ValueError, match="expected 6"):
        MultiVariableState(space, {"head": np.zeros(3), "concentration": np.zeros(6)})


def test_state_rejects_non_state_space() -> None:
    with pytest.raises(TypeError, match="expects a StateSpace"):
        MultiVariableState("not-a-space", {})  # type: ignore[arg-type]


def test_state_copy_is_independent() -> None:
    space = _two_var_space()
    state = MultiVariableState(space, {"head": np.zeros(6), "concentration": np.zeros(6)})
    clone = state.copy()
    clone._values["head"][:] = 9.0  # noqa: SLF001 - verify independence
    np.testing.assert_array_equal(state["head"], np.zeros(6))


def test_state_project_returns_subset_state() -> None:
    space = _two_var_space()
    state = MultiVariableState(space, {"head": np.arange(6.0), "concentration": np.ones(6)})
    sub = state.project(["concentration"])
    assert sub.names == ("concentration",)
    np.testing.assert_array_equal(sub["concentration"], np.ones(6, dtype=np.float32))


def test_state_with_values_replaces_only_given_variables() -> None:
    space = _two_var_space()
    state = MultiVariableState(space, {"head": np.zeros(6), "concentration": np.zeros(6)})
    updated = state.with_values({"head": np.ones(6)})
    np.testing.assert_array_equal(updated["head"], np.ones(6, dtype=np.float32))
    np.testing.assert_array_equal(updated["concentration"], np.zeros(6, dtype=np.float32))
    np.testing.assert_array_equal(state["head"], np.zeros(6))


def test_state_field_without_shape_raises() -> None:
    space = StateSpace([VariableSpec("head", 4)])
    state = MultiVariableState(space, {"head": np.arange(4.0)})
    with pytest.raises(ValueError, match="declares no shape"):
        state.field("head")


# --------------------------------------------------------------------------- #
# head-only compatibility (R8.1 backward-compatibility requirement)
# --------------------------------------------------------------------------- #
def test_single_variable_space_roundtrips_head_vector() -> None:
    """A one-variable space *is* the classic head field."""
    from flopy_surrogate.core.multivariate import head_state_space

    space = head_state_space(1, 4, 5, model="gwf0")
    assert space.is_single_variable
    assert space.total_size == 20
    assert space.name == "head:1x4x5"
    assert space.spec_of["head"].grid == (1, 4, 5)

    head = np.arange(20, dtype="float32")
    packed = space.pack({"head": head})
    np.testing.assert_array_equal(packed, head)
    np.testing.assert_array_equal(space.unpack(packed)["head"], head)


# --------------------------------------------------------------------------- #
# MultiVariableState container protocol
# --------------------------------------------------------------------------- #
def _two_var_flat_state() -> MultiVariableState:
    space = StateSpace(
        [VariableSpec("head", 4, units="m"), VariableSpec("concentration", 4)],
        name="gwf0+gwt0",
    )
    return MultiVariableState(
        space, {"head": np.zeros(4), "concentration": np.ones(4)}
    )


def test_state_values_exposes_stored_arrays() -> None:
    state = _two_var_flat_state()
    values = state.values
    assert set(values) == {"head", "concentration"}
    np.testing.assert_array_equal(values["head"], np.zeros(4))
    np.testing.assert_array_equal(values["concentration"], np.ones(4))


def test_state_values_returns_an_independent_mapping() -> None:
    state = _two_var_flat_state()
    values = state.values
    values["head"] = np.full(4, 99.0)
    np.testing.assert_array_equal(state["head"], np.zeros(4))


def test_state_supports_membership_tests() -> None:
    state = _two_var_flat_state()
    assert "head" in state
    assert "concentration" in state
    assert "missing" not in state


def test_state_is_iterable_over_variable_names() -> None:
    state = _two_var_flat_state()
    assert list(iter(state)) == ["head", "concentration"]
    assert list(state) == list(state.space.names)
    assert len(list(state)) == len(state.space)
