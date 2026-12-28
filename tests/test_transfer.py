"""Tests for cross-discretisation transfer (roadmap R8.2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flopy_surrogate import (
    CNNHeadPredictor,
    FNO3DHeadPredictor,
    FNOHeadPredictor,
    MLPHeadPredictor,
    UNetHeadPredictor,
    grid_capability,
    predict_on_grid,
    resample_state,
)
from flopy_surrogate.core.transfer import (
    CAPABILITY_EXACT,
    CAPABILITY_RESAMPLE,
    CAPABILITY_UNSUPPORTED,
)
from flopy_surrogate.models.base import BaseSurrogateModel


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _fno(nrow: int = 8, ncol: int = 8, modes: int = 2) -> FNOHeadPredictor:
    return FNOHeadPredictor(
        in_dim=nrow * ncol,
        out_dim=nrow * ncol,
        nrow=nrow,
        ncol=ncol,
        modes=modes,
        layers=1,
        width=8,
    )


def _fno3d(
    nlayer: int = 2, nrow: int = 4, ncol: int = 4, modes: int = 2
) -> FNO3DHeadPredictor:
    size = nlayer * nrow * ncol
    return FNO3DHeadPredictor(
        in_dim=size,
        out_dim=size,
        nlayer=nlayer,
        nrow=nrow,
        ncol=ncol,
        modes=modes,
        layers=1,
        width=8,
    )


def _unet(out_dim: int = 64, nrow: int = 8, ncol: int = 8) -> UNetHeadPredictor:
    return UNetHeadPredictor(
        in_dim=nrow * ncol,
        out_dim=out_dim,
        nrow=nrow,
        ncol=ncol,
        base_channels=4,
        depth=2,
    )


def _cnn(out_dim: int = 64, nrow: int = 8, ncol: int = 8) -> CNNHeadPredictor:
    return CNNHeadPredictor(
        in_dim=nrow * ncol,
        out_dim=out_dim,
        nrow=nrow,
        ncol=ncol,
        base_channels=4,
        depth=2,
    )


def _mlp(dim: int = 64) -> MLPHeadPredictor:
    return MLPHeadPredictor(in_dim=dim, out_dim=dim, hidden_dims=(8,))


class _FieldLyingModel(BaseSurrogateModel):
    """Declares an 8x8 field grid but emits only four values.

    Stands in for a custom architecture whose declaration and actual output
    disagree; the transfer layer must reject it rather than resample a dense
    vector as though it were spatial.
    """

    def __init__(self) -> None:
        super().__init__(64, 64)
        self.nrow = 8
        self.ncol = 8

    def field_grid(self) -> tuple[int, int]:
        return (self.nrow, self.ncol)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], 4)


class _WrongOutDimModel(BaseSurrogateModel):
    """Declares an 8x8 grid while ``out_dim`` describes a different cell count."""

    def __init__(self) -> None:
        super().__init__(64, 32)

    def field_grid(self) -> tuple[int, int]:
        return (8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], 32)


# --------------------------------------------------------------------------- #
# field_grid declarations
# --------------------------------------------------------------------------- #
class TestFieldGrid:
    def test_default_is_none_for_dense_models(self):
        assert _mlp().field_grid() is None
        assert _cnn().field_grid() is None

    def test_fno_declares_2d_grid(self):
        assert _fno(nrow=8, ncol=8).field_grid() == (8, 8)
        assert _fno(nrow=4, ncol=16).field_grid() == (4, 16)

    def test_fno3d_declares_3d_grid(self):
        assert _fno3d(nlayer=2, nrow=4, ncol=4).field_grid() == (2, 4, 4)

    def test_unet_declares_grid_only_without_dense_head(self):
        assert _unet(out_dim=64, nrow=8, ncol=8).field_grid() == (8, 8)
        assert _unet(out_dim=8, nrow=8, ncol=8).field_grid() is None

    def test_unet_field_sized_in_other_grid(self):
        assert _unet(out_dim=32, nrow=8, ncol=4).field_grid() == (8, 4)


# --------------------------------------------------------------------------- #
# native_grid / min_grid
# --------------------------------------------------------------------------- #
class TestGridIntrospection:
    def test_native_grid_fno(self):
        assert _fno(nrow=8, ncol=8).native_grid() == (8, 8)

    def test_native_grid_fno3d(self):
        assert _fno3d(nlayer=2, nrow=4, ncol=4).native_grid() == (2, 4, 4)

    def test_min_grid_fno_modes_two(self):
        assert _fno(modes=2).min_grid() == (2, 2)

    def test_min_grid_fno3d_modes_two(self):
        assert _fno3d(modes=2).min_grid() == (2, 2, 2)

    def test_min_grid_grows_with_modes(self):
        assert _fno(modes=2).min_grid() <= _fno(modes=4).min_grid()

    def test_min_grid_is_itself_serviceable(self):
        model = _fno(modes=2)
        min_r, min_c = model.min_grid()
        out = model.forward_at_grid(torch.zeros(1, min_r * min_c), min_r, min_c)
        assert tuple(out.shape) == (1, min_r * min_c)


# --------------------------------------------------------------------------- #
# forward_at_grid
# --------------------------------------------------------------------------- #
class TestForwardAtGrid:
    def test_native_and_upsampled_shapes(self):
        model = _fno()
        assert tuple(model.forward_at_grid(torch.zeros(1, 64), 8, 8).shape) == (1, 64)
        assert tuple(model.forward_at_grid(torch.zeros(3, 64), 8, 8).shape) == (3, 64)
        assert tuple(model.forward_at_grid(torch.zeros(1, 256), 16, 16).shape) == (
            1,
            256,
        )

    def test_native_and_downsampled_shapes(self):
        model = _fno()
        assert tuple(model.forward_at_grid(torch.zeros(1, 16), 4, 4).shape) == (1, 16)

    def test_fno3d_target_shapes(self):
        model = _fno3d()
        assert tuple(model.forward_at_grid(torch.zeros(1, 32), 2, 4, 4).shape) == (
            1,
            32,
        )
        assert tuple(model.forward_at_grid(torch.zeros(1, 128), 2, 8, 8).shape) == (
            1,
            128,
        )

    def test_rejects_non_field_sized_model(self):
        model = FNOHeadPredictor(in_dim=32, out_dim=32, nrow=8, ncol=8)
        with pytest.raises(ValueError, match="field-sized"):
            model.forward_at_grid(torch.zeros(1, 256), 16, 16)

    def test_rejects_input_length_mismatch(self):
        with pytest.raises(ValueError, match="needs 256"):
            _fno().forward_at_grid(torch.zeros(1, 64), 16, 16)

    @pytest.mark.parametrize("target", [(1, 8), (8, 1), (1, 1)])
    def test_rejects_grid_below_min(self, target):
        r, c = target
        with pytest.raises(ValueError, match="below the minimum"):
            _fno().forward_at_grid(torch.zeros(1, r * c), r, c)

    @pytest.mark.parametrize("target", [(0, 8), (8, 0), (-1, 4)])
    def test_rejects_non_positive_grid(self, target):
        r, c = target
        with pytest.raises(ValueError, match="must be positive"):
            _fno().forward_at_grid(torch.zeros(1, 64), r, c)

    def test_forward_at_grid_matches_forward_on_native_grid(self):
        model = _fno()
        x = torch.randn(1, 64)
        with torch.no_grad():
            native = model.forward_at_grid(x, 8, 8)
            plain = model.forward(x)
        assert torch.allclose(native, plain, atol=1e-6)

    def test_output_differs_between_target_grids(self):
        model = _fno()
        field = np.sin(np.linspace(0.0, 3.14, 64)).astype(np.float32)
        fine_in = resample_state(field, (8, 8), (16, 16))
        with torch.no_grad():
            fine = model.forward_at_grid(torch.tensor(fine_in).unsqueeze(0), 16, 16)
            coarse = model.forward_at_grid(torch.tensor(field).unsqueeze(0), 8, 8)
        assert tuple(fine.shape) == (1, 256)
        assert tuple(coarse.shape) == (1, 64)
        assert not torch.allclose(coarse, fine[:, :64])

    @pytest.mark.parametrize("target", [(0, 4, 4), (2, 0, 4), (2, 4, -1)])
    def test_fno3d_rejects_non_positive_grid(self, target):
        with pytest.raises(ValueError, match="must be positive"):
            _fno3d().forward_at_grid(torch.zeros(1, 32), *target)

    def test_fno3d_rejects_non_field_sized_model(self):
        # in_dim/out_dim of 64 disagree with the 2x4x4 = 32 native cell count
        model = FNO3DHeadPredictor(
            in_dim=64,
            out_dim=64,
            nlayer=2,
            nrow=4,
            ncol=4,
            modes=2,
            layers=1,
            width=8,
        )
        with pytest.raises(ValueError, match="field-sized"):
            model.forward_at_grid(torch.zeros(1, 32), 2, 4, 4)

    def test_fno3d_rejects_input_length_mismatch(self):
        with pytest.raises(ValueError, match="needs 128"):
            _fno3d().forward_at_grid(torch.zeros(1, 64), 2, 8, 8)

    def test_fno3d_rejects_grid_below_min(self):
        # 1x4x4 has a matching input length (16) but nlayer is under min_grid()
        with pytest.raises(ValueError, match="below the minimum"):
            _fno3d().forward_at_grid(torch.zeros(1, 16), 1, 4, 4)


# --------------------------------------------------------------------------- #
# resample_state
# --------------------------------------------------------------------------- #
class TestResampleState:
    def test_upsample_and_downsample_lengths(self):
        assert resample_state(np.zeros(16, np.float32), (4, 4), (8, 8)).shape == (64,)
        assert resample_state(np.zeros(64, np.float32), (8, 8), (4, 4)).shape == (16,)

    def test_identity_resample_preserves_values(self):
        field = np.arange(16, dtype=np.float32).reshape(4, 4)
        out = resample_state(field.ravel(), (4, 4), (4, 4))
        assert np.allclose(out, field.ravel())

    @pytest.mark.parametrize("mode", ["linear", "nearest", "area"])
    def test_constant_field_is_preserved(self, mode):
        out = resample_state(np.full(16, 3.5, np.float32), (4, 4), (8, 8), mode=mode)
        assert np.allclose(out, 3.5)

    def test_3d_resample(self):
        out = resample_state(np.zeros(32, np.float32), (2, 4, 4), (2, 8, 8))
        assert out.shape == (128,)

    def test_3d_to_2d_layer_collapse(self):
        out = resample_state(np.zeros(16, np.float32), (2, 2, 4), (1, 4, 4))
        assert out.shape == (16,)

    def test_numpy_in_numpy_out(self):
        assert isinstance(resample_state(np.zeros(16, np.float32), (4, 4), (8, 8)), np.ndarray)

    def test_torch_in_torch_out(self):
        out = resample_state(torch.zeros(16), (4, 4), (8, 8))
        assert isinstance(out, torch.Tensor)

    def test_list_input_returns_numpy(self):
        out = resample_state([0.0] * 16, (4, 4), (8, 8))
        assert isinstance(out, np.ndarray)
        assert out.shape == (64,)

    def test_upsample_then_downsample_round_trip(self):
        field = np.arange(64, dtype=np.float32)
        up = resample_state(field, (8, 8), (16, 16), mode="area")
        back = resample_state(up, (16, 16), (8, 8), mode="area")
        assert back.shape == (64,)
        assert np.array_equal(back, field)

    def test_nearest_upsample_then_area_downsample_recovers_field(self):
        field = np.arange(64, dtype=np.float32)
        up = resample_state(field, (8, 8), (16, 16), mode="nearest")
        back = resample_state(up, (16, 16), (8, 8), mode="area")
        assert np.array_equal(back, field)

    def test_rejects_field_length_mismatch(self):
        with pytest.raises(ValueError, match="flat vector of length"):
            resample_state(np.zeros(32, np.float32), (4, 4), (8, 8))

    def test_rejects_3d_field_length_mismatch(self):
        with pytest.raises(ValueError, match="flat vector of length"):
            resample_state(np.zeros(8, np.float32), (2, 2, 4), (2, 4, 8))

    def test_3d_grid_with_matching_length_is_accepted(self):
        # guards against a vacuous length check: 2*2*4 == 4*4, so a 3-D source
        # and a 2-D target of the same cell count must not raise on length
        assert resample_state(np.zeros(16, np.float32), (2, 2, 4), (4, 4, 1)).shape == (16,)

    def test_rejects_mixed_dimensionality(self):
        with pytest.raises(ValueError, match="same dimensionality"):
            resample_state(np.zeros(64, np.float32), (8, 8), (2, 4, 8))

    @pytest.mark.parametrize("grid", [(4,), (2, 2, 4, 2)])
    def test_rejects_wrong_grid_rank(self, grid):
        with pytest.raises(ValueError, match=r"must be \(nrow, ncol\)"):
            resample_state(np.zeros(16, np.float32), (4, 4), grid)

    @pytest.mark.parametrize("grid", [(0, 4), (4, -2)])
    def test_rejects_non_positive_grid(self, grid):
        with pytest.raises(ValueError, match="must be positive"):
            resample_state(np.zeros(16, np.float32), (4, 4), grid)

    def test_rejects_none_grid(self):
        with pytest.raises(ValueError, match="must be a sequence of ints"):
            resample_state(np.zeros(16, np.float32), (4, 4), None)

    def test_rejects_a_grid_whose_members_are_not_integers(self):
        """A list passes the iterability guard, so the coercion TypeError is caught."""
        with pytest.raises(ValueError, match="must be a sequence of ints"):
            resample_state(np.zeros(16, np.float32), (4, 4), [None, 4])

    def test_grid_values_are_coerced_to_int(self):
        out = resample_state(np.zeros(16, np.float32), (4.0, 4.0), (8.0, 8.0))
        assert out.shape == (64,)


# --------------------------------------------------------------------------- #
# mode resolution
# --------------------------------------------------------------------------- #
class TestModes:
    def test_linear_alias_works_for_2d_and_3d(self):
        out_2d = resample_state(np.zeros(64, np.float32), (8, 8), (16, 16), mode="linear")
        out_3d = resample_state(np.zeros(32, np.float32), (2, 4, 4), (2, 8, 8), mode="linear")
        assert out_2d.shape == (256,)
        assert out_3d.shape == (128,)

    def test_cubic_alias_works_for_2d_and_3d(self):
        out_2d = resample_state(np.zeros(64, np.float32), (8, 8), (16, 16), mode="cubic")
        out_3d = resample_state(np.zeros(32, np.float32), (2, 4, 4), (2, 8, 8), mode="cubic")
        assert out_2d.shape == (256,)
        assert out_3d.shape == (128,)

    @pytest.mark.parametrize("mode", ["nearest", "area"])
    def test_piecewise_modes_valid_for_both_ranks(self, mode):
        out_2d = resample_state(np.zeros(64, np.float32), (8, 8), (4, 4), mode=mode)
        out_3d = resample_state(np.zeros(32, np.float32), (2, 4, 4), (1, 2, 2), mode=mode)
        assert out_2d.shape == (16,)
        assert out_3d.shape == (4,)

    def test_2d_mode_rejected_for_3d_grid(self):
        with pytest.raises(ValueError, match="not valid for 3-D grids"):
            resample_state(np.zeros(32, np.float32), (2, 4, 4), (2, 8, 8), mode="bilinear")

    def test_3d_mode_rejected_for_2d_grid(self):
        with pytest.raises(ValueError, match="not valid for 2-D grids"):
            resample_state(np.zeros(64, np.float32), (8, 8), (16, 16), mode="trilinear")

    def test_unknown_mode_lists_requestable_modes(self):
        with pytest.raises(ValueError, match="linear, cubic, nearest, area"):
            resample_state(np.zeros(64, np.float32), (8, 8), (16, 16), mode="quadratic")


# --------------------------------------------------------------------------- #
# grid_capability
# --------------------------------------------------------------------------- #
class TestGridCapability:
    def test_spectral_models_are_exact(self):
        assert grid_capability(_fno()) == CAPABILITY_EXACT
        assert grid_capability(_fno3d()) == CAPABILITY_EXACT

    def test_field_sized_unet_is_resample(self):
        assert grid_capability(_unet(out_dim=64)) == CAPABILITY_RESAMPLE

    def test_dense_head_unet_is_unsupported(self):
        assert grid_capability(_unet(out_dim=8)) == CAPABILITY_UNSUPPORTED

    def test_cnn_is_unsupported_despite_field_sized_out_dim(self):
        assert grid_capability(_cnn(out_dim=64)) == CAPABILITY_UNSUPPORTED

    def test_mlp_is_unsupported(self):
        assert grid_capability(_mlp()) == CAPABILITY_UNSUPPORTED

    def test_declaration_ignored_when_out_dim_disagrees(self):
        assert grid_capability(_WrongOutDimModel()) == CAPABILITY_UNSUPPORTED

    def test_object_making_no_declaration_is_unsupported(self):
        """Nothing to place a grid on means no grid capability at all."""
        assert grid_capability(object()) == CAPABILITY_UNSUPPORTED

    def test_non_callable_field_grid_is_unsupported(self):
        """A ``field_grid`` attribute that is not callable declares nothing."""

        class NonCallableDeclaration(BaseSurrogateModel):
            def __init__(self) -> None:
                super().__init__(64, 64)
                self.field_grid = "8x8"

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.zeros(x.shape[0], 64)

        assert grid_capability(NonCallableDeclaration()) == CAPABILITY_UNSUPPORTED

    def test_capability_constants_are_distinct(self):
        assert len({CAPABILITY_EXACT, CAPABILITY_RESAMPLE, CAPABILITY_UNSUPPORTED}) == 3


# --------------------------------------------------------------------------- #
# predict_on_grid
# --------------------------------------------------------------------------- #
class TestPredictOnGrid:
    def test_fno_exact_path_shapes(self):
        model = _fno()
        field = np.zeros(64, np.float32)
        assert predict_on_grid(model, field, (8, 8), (8, 8)).shape == (64,)
        assert predict_on_grid(model, field, (8, 8), (16, 16)).shape == (256,)
        assert predict_on_grid(model, field, (8, 8), (4, 4)).shape == (16,)

    def test_fno_exact_path_matches_forward_at_grid(self):
        model = _fno()
        field = np.sin(np.linspace(0.0, 3.14, 64)).astype(np.float32)
        via_transfer = predict_on_grid(model, field, (8, 8), (16, 16))
        resampled = resample_state(field, (8, 8), (16, 16))
        with torch.no_grad():
            direct = model.forward_at_grid(torch.tensor(resampled).unsqueeze(0), 16, 16)
        assert np.allclose(via_transfer, direct.numpy().reshape(-1))

    def test_fno3d_exact_path(self):
        model = _fno3d()
        out = predict_on_grid(model, np.zeros(32, np.float32), (2, 4, 4), (2, 8, 8))
        assert out.shape == (128,)

    def test_unet_resample_path(self):
        model = _unet(out_dim=64)
        out = predict_on_grid(model, np.zeros(64, np.float32), (8, 8), (16, 16))
        assert out.shape == (256,)

    def test_unet_resample_path_coarser_target(self):
        model = _unet(out_dim=64)
        out = predict_on_grid(model, np.zeros(64, np.float32), (8, 8), (4, 4))
        assert out.shape == (16,)

    def test_numpy_in_numpy_out(self):
        out = predict_on_grid(_fno(), np.zeros(64, np.float32), (8, 8), (16, 16))
        assert isinstance(out, np.ndarray)

    def test_torch_in_torch_out(self):
        out = predict_on_grid(_fno(), torch.zeros(64), (8, 8), (16, 16))
        assert isinstance(out, torch.Tensor)

    @pytest.mark.parametrize("mode", ["linear", "nearest", "area"])
    def test_mode_is_forwarded(self, mode):
        out = predict_on_grid(
            _fno(), np.zeros(64, np.float32), (8, 8), (16, 16), mode=mode
        )
        assert out.shape == (256,)

    @pytest.mark.parametrize(
        "model",
        [_cnn(out_dim=64), _mlp(), _unet(out_dim=8), _WrongOutDimModel()],
    )
    def test_unsupported_models_raise(self, model):
        with pytest.raises(ValueError, match="does not emit a spatial field"):
            predict_on_grid(model, np.zeros(64, np.float32), (8, 8), (16, 16))

    def test_unsupported_error_names_the_model(self):
        with pytest.raises(ValueError, match="CNNHeadPredictor"):
            predict_on_grid(_cnn(), np.zeros(64, np.float32), (8, 8), (16, 16))

    def test_rejects_mixed_dimensionality(self):
        # observed message: "operates on a 2-D grid (8, 8), but the target
        # grid is 3-D (2, 4, 8)"
        with pytest.raises(ValueError, match="target grid is 3-D"):
            predict_on_grid(_fno(), np.zeros(64, np.float32), (8, 8), (2, 4, 8))

    def test_rejects_declaring_but_not_emitting_a_field(self):
        with pytest.raises(ValueError, match="is not a field on its native"):
            predict_on_grid(
                _FieldLyingModel(), np.zeros(64, np.float32), (8, 8), (16, 16)
            )

    def test_restores_training_mode(self):
        model = _fno()
        model.train()
        predict_on_grid(model, np.zeros(64, np.float32), (8, 8), (16, 16))
        assert model.training is True

    def test_restores_training_mode_on_error(self):
        model = _FieldLyingModel()
        model.train()
        with pytest.raises(ValueError):
            predict_on_grid(model, np.zeros(64, np.float32), (8, 8), (16, 16))
        assert model.training is True

    def test_leaves_eval_mode_model_in_eval_mode(self):
        model = _fno()
        model.eval()
        predict_on_grid(model, np.zeros(64, np.float32), (8, 8), (16, 16))
        assert model.training is False

    def test_does_not_train_on_caller_data(self):
        model = _fno()
        model.train()
        before = [p.clone() for p in model.parameters()]
        predict_on_grid(model, np.zeros(64, np.float32), (8, 8), (16, 16))
        for param, original in zip(model.parameters(), before):
            assert torch.equal(param, original)
