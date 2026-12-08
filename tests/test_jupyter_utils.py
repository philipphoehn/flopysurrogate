"""Tests for Jupyter utilities."""

from __future__ import annotations

from flopy_surrogate.jupyter import display_surrogate
from flopy_surrogate.models import MLPHeadPredictor


def test_display_surrogate_returns_html_with_class_name() -> None:
    model = MLPHeadPredictor(in_dim=10, out_dim=10, hidden_dims=[32])
    html = display_surrogate(model, nrow=10, ncol=10)

    assert isinstance(html, str)
    assert "MLPHeadPredictor" in html
    assert "<table" in html
    assert "<th>" in html
