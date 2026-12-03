"""Dataset utilities for surrogate training."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SurrogateDataset(Dataset):
    """PyTorch Dataset wrapping numpy ``(X, Y)`` arrays.

    Parameters
    ----------
    X : np.ndarray
        Input states, shape ``(N, in_dim)``.
    Y : np.ndarray
        Target outputs (head fields), shape ``(N, out_dim)``.
    """

    def __init__(self, X: np.ndarray, Y: np.ndarray) -> None:
        super().__init__()
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.Y = torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]
