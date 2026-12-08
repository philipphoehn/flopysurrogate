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
