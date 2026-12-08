"""Tests for DDP training scaffolding."""

from __future__ import annotations

from flopy_surrogate.models import MLPHeadPredictor
from flopy_surrogate.train.ddp import DDPTrainer


def test_ddp_trainer_instantiation() -> None:
    """Verify DDPTrainer can be created with a tiny model."""
    model = MLPHeadPredictor(in_dim=10, out_dim=10, hidden_dims=[32])
    trainer = DDPTrainer(model=model, n_workers=1)
    assert trainer.model is model
    assert trainer.n_workers == 1


def test_ddp_setup_cleanup_world_size_1() -> None:
    """setup/cleanup with world_size=1 should work without errors."""
    model = MLPHeadPredictor(in_dim=10, out_dim=10, hidden_dims=[32])
    trainer = DDPTrainer(model=model, n_workers=1)
    trainer.setup(rank=0, world_size=1)
    assert trainer._ddp_model is model
    trainer.cleanup()
