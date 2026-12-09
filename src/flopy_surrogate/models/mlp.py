"""MLP head-field predictor – the default surrogate architecture."""

from __future__ import annotations

import torch
import torch.nn as nn

from flopy_surrogate.models.base import BaseSurrogateModel


class MLPHeadPredictor(BaseSurrogateModel):
    """Fully-connected MLP that maps input state to predicted head field.

    Parameters
    ----------
    in_dim : int
        Input vector length (e.g. 1 for a scalar pumping rate,
        or NLAY*NROW*NCOL for a full head field).
    out_dim : int
        Output vector length (typically NLAY*NROW*NCOL).
    hidden_dims : tuple[int, ...]
        Hidden layer widths.  Default ``(256, 512, 1024)``.
    activation : str
        Activation function name.  Default ``"relu"``.
    dropout : float
        Dropout probability after each hidden layer.  Default ``0.1``.
    norm : str
        Normalisation applied after the activation: ``"layernorm"``
        (default), ``"batchnorm"`` or ``"none"``.  ``BatchNorm1d`` raises
        ``ValueError`` on a trailing batch of size 1 while the model is in
        training mode, which any dataset whose size is not a multiple of
        ``batch_size`` produces; ``LayerNorm`` is batch-size independent and
        is therefore the safe default.

    Examples
    --------
    >>> m = MLPHeadPredictor(in_dim=10, out_dim=10, hidden_dims=(32,))
    >>> x = torch.randn(2, 10)
    >>> y = m(x)
    >>> y.shape
    torch.Size([2, 10])
    """

    _NORM_MAP = {"layernorm": nn.LayerNorm, "batchnorm": nn.BatchNorm1d, "none": None}

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: tuple[int, ...] = (256, 512, 1024),
        activation: str = "relu",
        dropout: float = 0.1,
        norm: str = "layernorm",
    ) -> None:
        super().__init__(in_dim, out_dim)
        _ACT_MAP = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh,
                    "sigmoid": nn.Sigmoid, "leaky_relu": nn.LeakyReLU, "elu": nn.ELU}
        act_cls = _ACT_MAP.get(activation.lower())
        if act_cls is None:
            raise ValueError(f"Unknown activation '{activation}'. Use one of {list(_ACT_MAP)}")
        act = act_cls()

        norm_key = norm.lower()
        if norm_key not in self._NORM_MAP:
            raise ValueError(f"Unknown norm '{norm}'. Use one of {list(self._NORM_MAP)}")
        norm_cls = self._NORM_MAP[norm_key]

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                act,
            ])
            if norm_cls is not None:
                layers.append(norm_cls(h))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def architecture_config(self) -> dict:
        cfg = super().architecture_config()
        # Reconstruct hidden_dims from the Sequential layers
        dims: list[int] = []
        for layer in self.net.children():
            if isinstance(layer, nn.Linear):
                dims.append(layer.out_features)
        if dims and dims[-1] == self.out_dim:
            dims = dims[:-1]
        cfg["hidden_dims"] = tuple(dims)
        return cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
