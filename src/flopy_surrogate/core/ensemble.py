"""Ensemble surrogate for uncertainty-aware prediction.

Wraps N independently-seeded surrogate models and provides:
- Mean prediction (``forward``)
- Prediction + uncertainty (``predict_with_uncertainty``)

Compatible with :class:`BaseSurrogateModel` – can be passed directly
to :class:`AdaptiveRebaseSimulator` which will use ensemble variance
instead of MC-noise perturbation when available.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from flopy_surrogate.models.base import BaseSurrogateModel

logger = logging.getLogger(__name__)


class EnsembleSurrogate(nn.Module):
    """Ensemble of N surrogate models with uncertainty estimation.

    Parameters
    ----------
    model_cls : type
        A ``BaseSurrogateModel`` subclass (e.g. ``FNOHeadPredictor``).
    in_dim : int
        Input dimensionality.
    out_dim : int
        Output dimensionality.
    n_models : int
        Number of independently-seeded models in the ensemble.
    base_seed : int
        Base random seed; each member gets ``base_seed + i``.
    **model_kwargs
        Extra keyword arguments forwarded to ``model_cls`` constructor
        (e.g. ``hidden_dims``, ``nrow``, ``ncol``).

    Example
    -------
    >>> import torch
    >>> from flopy_surrogate import EnsembleSurrogate, FNOHeadPredictor
    >>> ens = EnsembleSurrogate(
    ...     model_cls=FNOHeadPredictor,
    ...     in_dim=102, out_dim=100,
    ...     n_models=5, base_seed=42,
    ...     nrow=10, ncol=10,
    ... )
    >>> mean, std = ens.predict_with_uncertainty(torch.randn(2, 102))
    >>> tuple(mean.shape)
    (2, 100)
    """

    def __init__(
        self,
        model_cls: type[BaseSurrogateModel],
        in_dim: int,
        out_dim: int,
        n_models: int = 5,
        base_seed: int = 42,
        **model_kwargs: Any,
    ) -> None:
        super().__init__()
        self.model_cls = model_cls
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_models = n_models
        self.base_seed = base_seed
        self.model_kwargs = model_kwargs

        self.models = nn.ModuleList()
        for i in range(n_models):
            torch.manual_seed(base_seed + i)
            self.models.append(model_cls(in_dim=in_dim, out_dim=out_dim, **model_kwargs))

    # ------------------------------------------------------------------ #
    # BaseSurrogateModel compatibility
    # ------------------------------------------------------------------ #

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the mean prediction across all ensemble members.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, out_dim)``.
        """
        outputs = [model(x) for model in self.models]
        return torch.stack(outputs, dim=0).mean(dim=0)

    def state_size(self) -> tuple[int, int]:
        return self.in_dim, self.out_dim

    # ------------------------------------------------------------------ #
    # uncertainty API
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict_with_uncertainty(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict with per-pixel standard deviation.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, in_dim)``.

        Returns
        -------
        mean : torch.Tensor
            Shape ``(B, out_dim)`` – mean prediction.
        std : torch.Tensor
            Shape ``(B, out_dim)`` – std across ensemble members.
        """
        self.eval()
        outputs = [model(x) for model in self.models]
        stacked = torch.stack(outputs, dim=0)  # (n_models, B, out_dim)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False)
        return mean, std

    # ------------------------------------------------------------------ #
    # training
    # ------------------------------------------------------------------ #

    def train_ensemble(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        epochs: int = 100,
        lr: float = 1e-3,
        batch_size: int = 8,
        seed: int = 42,
    ) -> list[float]:
        """Train all ensemble members on the same data.

        Each member is trained with its own Adam optimizer and its own
        seed (``base_seed + i``) for weight init reproducibility.

        Returns
        -------
        list[float]
            Per-epoch mean validation loss (last epoch per model, averaged).
        """
        criterion = nn.MSELoss()
        all_final_losses: list[float] = []

        for i, model in enumerate(self.models):
            torch.manual_seed(self.base_seed + i)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            model.train()

            n = X.shape[0]
            for epoch in range(epochs):
                # shuffle
                perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch + i))
                for start in range(0, n, batch_size):
                    idx = perm[start:start + batch_size]
                    if idx.numel() < 2:
                        # BatchNorm needs > 1; pad if necessary
                        idx = torch.cat([idx, idx[: max(0, 2 - idx.numel())]])
                    xb = X[idx]
                    yb = Y[idx]
                    opt.zero_grad()
                    pred = model(xb)
                    loss = criterion(pred, yb)
                    loss.backward()
                    opt.step()

            # final loss
            model.eval()
            with torch.no_grad():
                final_loss = criterion(model(X), Y).item()
            all_final_losses.append(final_loss)
            logger.debug("member %d/%d final loss=%.6f", i + 1, self.n_models, final_loss)

        return all_final_losses

    # ------------------------------------------------------------------ #
    # parameter inspection
    # ------------------------------------------------------------------ #

    @property
    def total_params(self) -> int:
        """Total parameter count across all ensemble members."""
        return sum(p.numel() for p in self.parameters())

    @property
    def per_model_params(self) -> int:
        """Parameter count of a single member (assumes uniform)."""
        return sum(p.numel() for p in self.models[0].parameters())



class DeepEnsemble(nn.Module):
    """Deep ensemble with independent training per member.

    Unlike :class:`EnsembleSurrogate` (which trains all members on the
    same data with the same optimizer schedule), ``DeepEnsemble`` allows
    each member to be trained independently with a different seed and
    potentially different hyper-parameters via a model factory callable.

    Parameters
    ----------
    n_members : int
        Number of ensemble members.
    model_factory : callable
        A zero-arg callable that returns a fresh, untrained
        ``BaseSurrogateModel`` instance.  Each member is created by
        calling ``model_factory()`` with a different random seed active.
    base_seed : int
        Base seed; member *i* uses ``base_seed + i``.

    Example
    -------
    >>> import torch
    >>> from flopy_surrogate.models import MLPHeadPredictor
    >>> def factory():
    ...     return MLPHeadPredictor(in_dim=10, out_dim=10, hidden_dims=[32])
    >>> ens = DeepEnsemble(n_members=2, model_factory=factory)
    >>> losses = ens.train_deep(
    ...     torch.randn(8, 10), torch.randn(8, 10), epochs=1, batch_size=4
    ... )
    >>> len(losses)
    2
    >>> mean, std = ens.predict(torch.randn(4, 10))
    >>> tuple(mean.shape)
    (4, 10)
    """

    def __init__(
        self,
        n_members: int = 5,
        model_factory: Any = None,
        base_seed: int = 42,
    ) -> None:
        super().__init__()
        if model_factory is None:
            raise ValueError("model_factory is required")
        self.n_members: int = n_members
        self.model_factory: Any = model_factory
        self.base_seed: int = base_seed
        self.models = nn.ModuleList()
        for i in range(n_members):
            torch.manual_seed(base_seed + i)
            self.models.append(model_factory())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the mean prediction across all members."""
        outputs = [model(x) for model in self.models]
        return torch.stack(outputs, dim=0).mean(dim=0)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict mean and standard deviation across members.

        Returns
        -------
        mean : torch.Tensor
        std : torch.Tensor
        """
        self.eval()
        outputs = [model(x) for model in self.models]
        stacked = torch.stack(outputs, dim=0)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False)
        return mean, std

    @torch.no_grad()
    def predict_uncertainty(self, x: torch.Tensor) -> dict[str, Any]:
        """Return per-member predictions and calibrated uncertainty.

        Returns
        -------
        dict with keys:
            ``"mean"``, ``"std"``, ``"members"`` (list of per-member preds),
            ``"p10"``, ``"p90"`` (percentile bounds).
        """
        self.eval()
        outputs = [model(x) for model in self.models]
        stacked = torch.stack(outputs, dim=0)  # (n, B, out_dim)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0, unbiased=False)
        p10 = stacked.quantile(0.1, dim=0)
        p90 = stacked.quantile(0.9, dim=0)
        return {
            "mean": mean,
            "std": std,
            "members": outputs,
            "p10": p10,
            "p90": p90,
        }

    def train_deep(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 8,
        seed: int = 42,
    ) -> list[float]:
        """Train each member independently.

        Returns
        -------
        list[float]
            Final loss per member.
        """
        criterion = nn.MSELoss()
        final_losses: list[float] = []

        for i, model in enumerate(self.models):
            torch.manual_seed(self.base_seed + i)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            model.train()
            n = X.shape[0]
            for epoch in range(epochs):
                perm = torch.randperm(
                    n, generator=torch.Generator().manual_seed(seed + epoch + i)
                )
                for start in range(0, n, batch_size):
                    idx = perm[start:start + batch_size]
                    if idx.numel() < 2:
                        idx = torch.cat([idx, idx[: max(0, 2 - idx.numel())]])
                    xb, yb = X[idx], Y[idx]
                    opt.zero_grad()
                    pred = model(xb)
                    loss = criterion(pred, yb)
                    loss.backward()
                    opt.step()

            model.eval()
            with torch.no_grad():
                final_losses.append(criterion(model(X), Y).item())

        return final_losses
