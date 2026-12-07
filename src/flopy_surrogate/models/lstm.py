"""LSTM-based time-series surrogate for multi-step head field prediction."""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMSurrogate(nn.Module):
    """Predict next *horizon* head fields from a window of past head fields.

    Parameters
    ----------
    input_size : int
        Flattened head field size per timestep (e.g. 100*100 = 10000).
    hidden_size : int
        LSTM hidden layer width. Default 128.
    num_layers : int
        Number of stacked LSTM layers. Default 2.
    horizon : int
        Number of future steps to predict. Default 10.
    dropout : float
        Dropout between LSTM layers. Default 0.1.

    Input : Tensor of shape ``(B, seq_len, input_size)``
    Output: Tensor of shape ``(B, horizon, input_size)``

    Notes
    -----
    The LSTM is called **once** to encode the full context window.
    The resulting hidden state is then carried through an autoregressive
    decode loop where each predicted step is fed back as the next input.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        horizon: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon = horizon
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, input_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode *x* then autoregressively decode *horizon* steps.

        Parameters
        ----------
        x : torch.Tensor
            Batch of sequences, shape ``(B, seq_len, input_size)``.

        Returns
        -------
        torch.Tensor
            Predicted future steps, shape ``(B, horizon, input_size)``.
        """
        # Single LSTM pass to encode the context window and capture hidden state
        lstm_out, hidden = self.lstm(x)
        last = lstm_out[:, -1, :]

        # Autoregressive decode loop – reuses the saved hidden state
        outputs: list[torch.Tensor] = []
        for _ in range(self.horizon):
            pred = self.head(last)
            outputs.append(pred)
            lstm_out, hidden = self.lstm(pred.unsqueeze(1), hidden)
            last = lstm_out[:, -1, :]

        return torch.stack(outputs, dim=1)
