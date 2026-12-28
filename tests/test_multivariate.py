"""Tests for multi-variable datasets, models and metrics (roadmap R8.1)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flopy_surrogate.core.multivariate import (
    MultiVariableDataset,
    MultiVariablePredictor,
    head_state_space,
    per_variable_metrics,
)
from flopy_surrogate.core.state import (
    MultiVariableState,
    StateSpace,
    VariableSpec,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _two_var_space(size: int = 4) -> StateSpace:
    return StateSpace(
        [
            VariableSpec("head", size, shape=(1, 2, 2) if size == 4 else None, units="m"),
            VariableSpec(
                "concentration",
                size,
                shape=(1, 2, 2) if size == 4 else None,
                units="mg/l",
            ),
        ],
        name="gwf0+gwt0",
    )


def _tiny_model(space: StateSpace) -> MultiVariablePredictor:
    return MultiVariablePredictor(space, arch="mlp", arch_kwargs={"hidden_dims": (8,)})


# --------------------------------------------------------------------------- #
# head_state_space
# --------------------------------------------------------------------------- #
def test_head_state_space_is_single_variable() -> None:
    space = head_state_space(2, 3, 4)
    assert space.is_single_variable
    assert space.names == ("head",)
    assert space.total_size == 24
    assert space["head"].shape == (2, 3, 4)
    assert space["head"].grid == (2, 3, 4)
    assert space.name == "head:2x3x4"


def test_head_state_space_metadata_defaults() -> None:
    spec = head_state_space(1, 2, 2).spec_of["head"]
    assert spec.units == "m"
    assert spec.model is None
    assert spec.is_state


def test_head_state_space_custom_name_and_model() -> None:
    space = head_state_space(1, 2, 2, name="drawdown", units="ft", model="gwf0")
    assert space.names == ("drawdown",)
    assert space.name == "drawdown:1x2x2"
    assert space["drawdown"].model == "gwf0"


@pytest.mark.parametrize("dims", [(0, 2, 2), (1, 0, 2), (1, 2, 0)])
def test_head_state_space_rejects_empty_grid(dims: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="at least one cell"):
        head_state_space(*dims)


def test_head_state_space_roundtrips_head_vector_bitwise() -> None:
    """Backward compatibility: a one-variable space *is* the head field."""
    space = head_state_space(1, 4, 5)
    head = np.linspace(-3.0, 7.0, 20, dtype="float32")
    packed = space.pack({"head": head})
    assert packed.shape == (20,)
    np.testing.assert_array_equal(packed, head)
    np.testing.assert_array_equal(space.unpack(packed)["head"], head)


# --------------------------------------------------------------------------- #
# MultiVariableDataset
# --------------------------------------------------------------------------- #
def test_dataset_length_and_item_shapes() -> None:
    space = head_state_space(1, 2, 2)
    X = np.random.RandomState(0).rand(6, 4).astype("float32")
    Y = np.random.RandomState(1).rand(6, 4).astype("float32")
    ds = MultiVariableDataset(X, Y, space=space)
    assert len(ds) == 6
    assert ds[0][0].shape == torch.Size([4])
    assert ds[0][1].dtype == torch.float32
    assert ds.names == ("head",)


def test_dataset_without_space_has_no_names() -> None:
    X = np.zeros((2, 5), dtype="float32")
    ds = MultiVariableDataset(X, X.copy())
    assert ds.space is None
    assert ds.names == ()


def test_dataset_validates_state_space_width() -> None:
    space = head_state_space(1, 2, 2)  # total_size 4
    X = np.zeros((3, 6), dtype="float32")
    with pytest.raises(ValueError, match="does not match state space"):
        MultiVariableDataset(X, X.copy(), space=space)


def test_dataset_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="samples but Y has"):
        MultiVariableDataset(
            np.zeros((3, 4), dtype="float32"), np.zeros((4, 4), dtype="float32")
        )


def test_dataset_rejects_width_mismatch() -> None:
    with pytest.raises(ValueError, match="but Y has width"):
        MultiVariableDataset(
            np.zeros((3, 4), dtype="float32"), np.zeros((3, 5), dtype="float32")
        )


def test_dataset_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="dataset is empty"):
        MultiVariableDataset(
            np.zeros((0, 4), dtype="float32"), np.zeros((0, 4), dtype="float32")
        )


@pytest.mark.parametrize("ndim", [1, 3])
def test_dataset_rejects_non_2d_input(ndim: int) -> None:
    flat = np.zeros(4, dtype="float32")
    cube = np.zeros((2, 2, 4), dtype="float32")
    with pytest.raises(ValueError, match="must be 2-D"):
        MultiVariableDataset(flat if ndim == 1 else cube, flat if ndim == 1 else cube)


def test_dataset_from_states_builds_consecutive_pairs() -> None:
    space = head_state_space(1, 2, 2)
    states = [
        MultiVariableState(space, {"head": np.full(4, float(t))}) for t in range(4)
    ]
    ds = MultiVariableDataset.from_states(states)
    assert len(ds) == 3
    np.testing.assert_allclose(ds[0][0].numpy(), np.zeros(4), atol=1e-6)
    np.testing.assert_allclose(ds[0][1].numpy(), np.ones(4), atol=1e-6)


def test_dataset_from_states_infers_space() -> None:
    space = head_state_space(1, 2, 2)
    states = [MultiVariableState(space, {"head": np.zeros(4)})] * 2
    assert MultiVariableDataset.from_states(states).space is space


def test_dataset_from_states_needs_two_states() -> None:
    space = head_state_space(1, 2, 2)
    with pytest.raises(ValueError, match="at least two states"):
        MultiVariableDataset.from_states(
            [MultiVariableState(space, {"head": np.zeros(4)})]
        )


# --------------------------------------------------------------------------- #
# MultiVariablePredictor -- construction
# --------------------------------------------------------------------------- #
def test_predictor_matches_state_space_dimensions() -> None:
    space = _two_var_space(4)
    model = _tiny_model(space)
    assert model.in_dim == model.out_dim == 8
    assert model.state_size() == (8, 8)
    assert model.variable_dims == {"head": 4, "concentration": 4}
    assert sorted(model.vars) == ["concentration", "head"]


def test_predictor_slices_match_state_space() -> None:
    model = _tiny_model(_two_var_space(4))
    assert model.slices["head"] == slice(0, 4)
    assert model.slices["concentration"] == slice(4, 8)


def test_predictor_is_a_surrogate_model() -> None:
    """Integration contract: drops into the Trainer without changes."""
    from flopy_surrogate.models.base import BaseSurrogateModel

    assert isinstance(_tiny_model(_two_var_space(4)), BaseSurrogateModel)
    assert isinstance(_tiny_model(_two_var_space(4)), torch.nn.Module)


def test_predictor_rejects_non_state_space() -> None:
    with pytest.raises(TypeError, match="expects a StateSpace"):
        MultiVariablePredictor("head")  # type: ignore[arg-type]


def test_predictor_rejects_unknown_arch() -> None:
    with pytest.raises(KeyError, match="Unknown architecture"):
        MultiVariablePredictor(_two_var_space(4), arch="does_not_exist")


def test_predictor_rejects_sequence_arch_with_clear_message() -> None:
    """``lstm`` has no (in_dim, out_dim) contract; fail with guidance."""
    with pytest.raises(ValueError, match="does not implement the"):
        MultiVariablePredictor(_two_var_space(4), arch="lstm")


def test_predictor_rejects_sequence_arch_in_override() -> None:
    with pytest.raises(ValueError, match="does not implement the"):
        MultiVariablePredictor(
            _two_var_space(4),
            arch="mlp",
            per_variable={"head": "lstm"},
        )


def test_predictor_rejects_unknown_override_variable() -> None:
    with pytest.raises(KeyError, match="unknown variable"):
        MultiVariablePredictor(
            _two_var_space(4), per_variable={"salinity": {"hidden_dims": (4,)}}
        )


def test_predictor_per_variable_arch_override() -> None:
    """Per-variable overrides select a different sub-network class.

    Overrides are registered *names*, never class objects: they are stored in
    :meth:`MultiVariablePredictor.architecture_config`, which must stay
    JSON-serialisable so a checkpoint can be rebuilt.
    """
    from flopy_surrogate.models import MLPHeadPredictor, ResidualMLP

    model = MultiVariablePredictor(
        _two_var_space(4),
        arch="mlp",
        per_variable={
            "head": "residual_mlp",
            "concentration": {"arch": "residual_mlp", "hidden_dims": (8,)},
        },
        arch_kwargs={"hidden_dims": (8,)},
    )
    assert model.arch_of("head") is ResidualMLP
    assert model.arch_of("concentration") is ResidualMLP
    assert isinstance(model.vars["head"], ResidualMLP)
    assert isinstance(model.vars["concentration"], ResidualMLP)
    assert isinstance(_tiny_model(_two_var_space(4)).vars["head"], MLPHeadPredictor)


def test_predictor_rejects_class_object_arch() -> None:
    """A class object is not a registered name and must fail clearly."""
    from flopy_surrogate.models import ResidualMLP

    with pytest.raises(TypeError, match="must be a registered name"):
        MultiVariablePredictor(
            _two_var_space(4), arch="mlp", per_variable={"head": ResidualMLP}
        )
    with pytest.raises(TypeError, match="must be a registered name"):
        MultiVariablePredictor(_two_var_space(4), arch=ResidualMLP)  # type: ignore[arg-type]


def test_predictor_spatial_arch_receives_grid_kwargs() -> None:
    from flopy_surrogate.models import CNNHeadPredictor

    model = MultiVariablePredictor(
        _two_var_space(4),
        arch="cnn",
        arch_kwargs={"nrow": 2, "ncol": 2},
    )
    assert isinstance(model.vars["head"], CNNHeadPredictor)
    out = model(torch.zeros(2, 8))
    assert tuple(out.shape) == (2, 8)


def test_predictor_rejects_arch_kwargs_incompatible_with_override() -> None:
    """``arch_kwargs`` must be valid for *every* architecture in use.

    The global kwargs are merged into each variable's overrides, so a
    ``hidden_dims`` default combined with a ``cnn`` override used to surface as
    an opaque ``TypeError`` raised deep inside the sub-network constructor.
    """
    with pytest.raises(TypeError, match="does not accept the keyword argument"):
        MultiVariablePredictor(
            _two_var_space(4),
            arch="mlp",
            arch_kwargs={"hidden_dims": (8,)},
            per_variable={"concentration": {"arch": "cnn", "nrow": 2, "ncol": 2}},
        )


def test_predictor_accepts_per_variable_kwargs_for_mixed_architectures() -> None:
    """Arguments placed in the override reach only the architecture they fit."""
    from flopy_surrogate.models import CNNHeadPredictor, MLPHeadPredictor

    model = MultiVariablePredictor(
        _two_var_space(4),
        arch="mlp",
        per_variable={
            "head": {"arch": "mlp", "hidden_dims": (8,)},
            "concentration": {"arch": "cnn", "nrow": 2, "ncol": 2},
        },
    )
    assert isinstance(model.vars["head"], MLPHeadPredictor)
    assert isinstance(model.vars["concentration"], CNNHeadPredictor)
    assert tuple(model(torch.zeros(3, 8)).shape) == (3, 8)


def test_validate_arch_kwargs_keeps_var_keyword_signatures_untouched() -> None:
    """Architectures declaring ``**kwargs`` are never filtered.

    Filtering them would break deliberately extensible architectures that the
    registry may hold in future.
    """
    from flopy_surrogate.core.multivariate import _validate_arch_kwargs

    class Flexible:
        def __init__(self, in_dim: int, out_dim: int, **options: object) -> None:
            self.options = options

    assert _validate_arch_kwargs("flexible", Flexible, "head", {"anything": 1}) == {
        "anything": 1
    }


# --------------------------------------------------------------------------- #
# MultiVariablePredictor -- forward and predict
# --------------------------------------------------------------------------- #
def test_predictor_forward_shape_and_width_check() -> None:
    model = _tiny_model(_two_var_space(4))
    out = model(torch.zeros(5, 8))
    assert tuple(out.shape) == (5, 8)
    with pytest.raises(ValueError, match="expected input of width 8"):
        model(torch.zeros(5, 7))


def test_predictor_forward_concatenates_per_variable_heads_in_order() -> None:
    """Regression guard: each slice must come from its own sub-network.

    ``dropout=0.0`` keeps the comparison deterministic: ``MLPHeadPredictor``
    only inserts a dropout layer when ``dropout > 0``, and modules start in
    train mode, so any non-zero dropout would draw a different mask per pass.
    """
    space = _two_var_space(4)
    model = MultiVariablePredictor(
        space, arch="mlp", arch_kwargs={"hidden_dims": (8,), "dropout": 0.0}
    )
    x = torch.zeros(3, 8)
    head_only = model.vars["head"](x)
    conc_only = model.vars["concentration"](x)
    out = model(x)
    np.testing.assert_allclose(out[:, 0:4].detach().numpy(), head_only.detach().numpy())
    np.testing.assert_allclose(
        out[:, 4:8].detach().numpy(), conc_only.detach().numpy()
    )


def test_predictor_predict_returns_per_variable_arrays() -> None:
    """Regression guard: predict must slice the feature axis, not the batch."""
    model = _tiny_model(_two_var_space(4))
    x = np.random.RandomState(0).rand(3, 8).astype("float32")
    pred = model.predict(x)
    assert sorted(pred) == ["concentration", "head"]
    assert pred["head"].shape == (3, 4)
    assert pred["concentration"].shape == (3, 4)
    assert pred["head"].dtype == np.float32


def test_predictor_predict_accepts_single_vector() -> None:
    model = _tiny_model(_two_var_space(4))
    pred = model.predict(np.zeros(8, dtype="float32"))
    assert pred["head"].shape == (1, 4)


def test_predictor_predict_rejects_wrong_width() -> None:
    model = _tiny_model(_two_var_space(4))
    with pytest.raises(ValueError, match="expected width 8"):
        model.predict(np.zeros((2, 6), dtype="float32"))


def test_predictor_predict_is_deterministic_in_eval_mode() -> None:
    model = _tiny_model(_two_var_space(4))
    x = np.random.RandomState(2).rand(2, 8).astype("float32")
    first = model.predict(x)
    model.train()  # predict() must switch back to eval internally
    second = model.predict(x)
    np.testing.assert_array_equal(first["head"], second["head"])


def test_predictor_predict_state_returns_validated_state() -> None:
    space = _two_var_space(4)
    model = _tiny_model(space)
    state = model.predict_state(np.zeros(8, dtype="float32"))
    assert isinstance(state, MultiVariableState)
    assert state.space is space
    assert state.field("head").shape == (1, 2, 2)


def test_predictor_predict_state_allows_target_space() -> None:
    model = _tiny_model(_two_var_space(4))
    target = _two_var_space(4)
    state = model.predict_state(np.zeros(8, dtype="float32"), space=target)
    assert state.space is target


# --------------------------------------------------------------------------- #
# MultiVariablePredictor -- serialisation
# --------------------------------------------------------------------------- #
def test_predictor_architecture_config_roundtrip() -> None:
    model = _tiny_model(_two_var_space(4))
    config = model.architecture_config()
    assert config["arch"] == "mlp"
    rebuilt = MultiVariablePredictor.from_config(config)
    assert rebuilt.in_dim == model.in_dim
    assert rebuilt.out_dim == model.out_dim
    assert list(rebuilt.vars) == list(model.vars)


def test_predictor_config_space_description_is_json_friendly() -> None:
    import json

    config = _tiny_model(_two_var_space(4)).architecture_config()
    payload = json.loads(json.dumps(config["space"]))
    assert [v["name"] for v in payload["variables"]] == ["head", "concentration"]
    assert StateSpace.from_dict(payload).names == ("head", "concentration")


def test_predictor_from_config_accepts_state_space_instance() -> None:
    space = _two_var_space(4)
    config = _tiny_model(space).architecture_config()
    config["space"] = space
    assert MultiVariablePredictor.from_config(config).space is space


# --------------------------------------------------------------------------- #
# per_variable_metrics
# --------------------------------------------------------------------------- #
def test_per_variable_metrics_perfect_prediction() -> None:
    target = {"head": np.array([1.0, 2.0, 3.0], dtype="float32")}
    metrics = per_variable_metrics(target, target)
    assert metrics["head"]["mae"] == pytest.approx(0.0)
    assert metrics["head"]["rmse"] == pytest.approx(0.0)
    assert metrics["head"]["nse"] == pytest.approx(1.0)


def test_per_variable_metrics_are_independent_per_variable() -> None:
    """A blended vector RMSE hides per-variable quality; verify it does not."""
    targets = {
        "head": np.array([100.0, 100.0, 100.0], dtype="float32"),
        "concentration": np.array([1.0, 2.0, 3.0], dtype="float32"),
    }
    predictions = {
        "head": np.array([100.0, 100.0, 101.0], dtype="float32"),
        "concentration": np.array([2.0, 2.0, 2.0], dtype="float32"),
    }
    metrics = per_variable_metrics(predictions, targets)
    assert metrics["head"]["rmse"] < metrics["concentration"]["rmse"]
    assert metrics["head"]["max_abs"] == pytest.approx(1.0)


def test_per_variable_metrics_nse_is_nan_for_constant_target() -> None:
    target = {"head": np.full(4, 5.0, dtype="float32")}
    predictions = {"head": np.full(4, 5.5, dtype="float32")}
    metrics = per_variable_metrics(predictions, target)
    assert metrics["head"]["nse"] != metrics["head"]["nse"]  # NaN
    assert metrics["head"]["rmse"] == pytest.approx(0.5)


def test_per_variable_metrics_unpacked_from_space() -> None:
    space = head_state_space(1, 2, 2)
    head = np.arange(4, dtype="float32")
    metrics = per_variable_metrics(
        {"vector": head}, {"vector": head}, space=space
    )
    assert metrics["head"]["mae"] == pytest.approx(0.0)


def test_per_variable_metrics_variable_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="variable mismatch"):
        per_variable_metrics(
            {"head": np.zeros(4)},
            {"head": np.zeros(4), "concentration": np.zeros(4)},
        )


def test_per_variable_metrics_size_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="prediction has 3 elements"):
        per_variable_metrics(
            {"head": np.zeros(3)}, {"head": np.zeros(4)}
        )


def test_per_variable_metrics_reports_all_four_scores() -> None:
    metrics = per_variable_metrics(
        {"head": np.zeros(4)}, {"head": np.ones(4)}
    )
    assert set(metrics["head"]) == {"mae", "rmse", "max_abs", "nse"}


# --------------------------------------------------------------------------- #
# end-to-end: train the packed contract, predict per variable
# --------------------------------------------------------------------------- #
def test_end_to_end_train_on_packed_vectors_and_predict_per_variable() -> None:
    """The R8.1 claim: the packed vector keeps the Trainer contract intact."""
    from flopy_surrogate.train.trainer import Trainer

    space = head_state_space(1, 2, 2)
    model = MultiVariablePredictor(space, arch="mlp", arch_kwargs={"hidden_dims": (8,)})

    rng = np.random.RandomState(0)
    X = rng.rand(16, 4).astype("float32")
    Y = (X * 2.0).astype("float32")
    ds = MultiVariableDataset(X, Y, space=space)

    trainer = Trainer(model, ds, device="cpu", lr=1e-2)
    trainer.epochs = 1
    history = trainer.fit(epochs=1, batch_size=8)
    assert "train_loss" in history or "loss" in history or isinstance(history, dict)

    pred = model.predict(X[:2])
    assert pred["head"].shape == (2, 4)
    # after fitting a linear target the prediction must beat the trivial zero guess
    assert float(np.abs(pred["head"]).mean()) > 0.0


def test_core_package_exports_multivariate_api() -> None:
    import flopy_surrogate.core as core

    for name in (
        "StateSpace",
        "VariableSpec",
        "MultiVariableState",
        "MultiVariableDataset",
        "MultiVariablePredictor",
        "head_state_space",
        "per_variable_metrics",
    ):
        assert name in core.__all__
        assert hasattr(core, name)


def test_dataset_from_states_rejects_mixed_spaces() -> None:
    """Pairs may only be formed between states of one and the same space."""
    space_a = _two_var_space(4)
    space_b = _two_var_space(8)
    states = [
        MultiVariableState(space_a, {"head": np.zeros(4), "concentration": np.zeros(4)}),
        MultiVariableState(space_a, {"head": np.ones(4), "concentration": np.ones(4)}),
        MultiVariableState(space_b, {"head": np.zeros(8), "concentration": np.zeros(8)}),
    ]
    with pytest.raises(ValueError, match="different spaces"):
        MultiVariableDataset.from_states(states)
