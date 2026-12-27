"""Abstract base class for all surrogate models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseSurrogateModel(nn.Module, ABC):
    """Base class that every surrogate model must subclass.

    Parameters
    ----------
    in_dim : int
        Dimensionality of the input state vector.
    out_dim : int
        Dimensionality of the predicted output (head field).

    Notes
    -----
    Subclasses must implement :meth:`forward`.
    The model maps a *state* (e.g. current heads + parameters)
    to the *next state* (e.g. heads after one or more time steps).
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map input state to output state.

        Parameters
        ----------
        x : torch.Tensor
            Batch of input states, shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            Batch of predicted states, shape ``(B, out_dim)``.
        """
        pass

    def state_size(self) -> tuple[int, int]:
        """Return (in_dim, out_dim) for serialization / inspection."""
        return self.in_dim, self.out_dim

    def field_grid(self) -> tuple[int, ...] | None:
        """Grid over which this model's output is a single field, or ``None``.

        Returning a grid declares that ``forward`` emits ``prod(grid)`` values
        arranged as one field on that grid, which is what makes cross-grid
        inference possible (see
        :mod:`flopy_surrogate.core.transfer`).  Returning ``None`` declares the
        output is a dense vector with no spatial arrangement, so it cannot be
        resampled onto another discretisation.

        The default is ``None``: an architecture whose head pools globally or
        projects through a dense layer does **not** produce a field even when
        ``out_dim`` happens to equal the cell count.  Declaring this
        explicitly prevents a pooled vector from being silently resampled as
        though it were spatial.

        Subclasses that do produce a field must override this.

        Returns
        -------
        tuple of int or None
            ``(nrow, ncol)`` for 2-D fields, ``(nlay, nrow, ncol)`` for 3-D
            fields, or ``None`` for dense outputs.
        """
        return None

    def architecture_config(self) -> dict:
        """Return a dict of constructor kwargs sufficient to rebuild this model.

        The returned dict can be unpacked into the subclass constructor::

            Model(**model.architecture_config())

        Subclasses must override this to include their specific hyperparameters
        (e.g. ``hidden_dims``, ``nrow``, ``ncol``, ``modes``, ``width``).

        Returns
        -------
        dict
            Always includes ``in_dim`` and ``out_dim``.
        """
        return {"in_dim": self.in_dim, "out_dim": self.out_dim}
