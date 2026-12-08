"""Tests for the architecture registry."""

from __future__ import annotations

import pytest

from flopy_surrogate.models import (
    CNNHeadPredictor,
    FNO3DHeadPredictor,
    FNOHeadPredictor,
    LSTMSurrogate,
    MLPHeadPredictor,
    ResidualMLP,
    UNetHeadPredictor,
    get_arch,
    list_archs,
    register_arch,
)


def test_all_seven_archs_registered() -> None:
    archs = list_archs()
    expected = {"mlp", "residual_mlp", "cnn", "unet", "fno", "fno3d", "lstm"}
    assert set(archs) == expected, f"got {archs}, expected {expected}"


def test_lookup_returns_correct_class() -> None:
    assert get_arch("mlp") is MLPHeadPredictor
    assert get_arch("fno") is FNOHeadPredictor
    assert get_arch("cnn") is CNNHeadPredictor
    assert get_arch("unet") is UNetHeadPredictor
    assert get_arch("residual_mlp") is ResidualMLP
    assert get_arch("fno3d") is FNO3DHeadPredictor
    assert get_arch("lstm") is LSTMSurrogate


def test_unknown_arch_raises_keyerror() -> None:
    with pytest.raises(KeyError, match="Unknown architecture"):
        get_arch("nonexistent")


def test_register_duplicate_raises() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_arch("mlp")(MLPHeadPredictor)
