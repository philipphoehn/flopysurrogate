"""Spatial architecture models: Residual MLP, CNN head, and U-Net head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from flopy_surrogate.models.base import BaseSurrogateModel


class _ConditionalMaxPool(nn.Module):
    """MaxPool2d that is a no-op when spatial size is already 1×1.

    Prevents 0-size tensors when the grid is too small for further pooling.
    """

    def __init__(self, kernel_size: int = 2) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] <= 1 or x.shape[-2] <= 1:
            return x
        return self.pool(x)


class ResidualMLP(BaseSurrogateModel):
    """MLP with residual skip connections between hidden layers.

    When consecutive hidden dimensions match, the residual connection is an
    identity (x + F(x)).  When they differ, a linear projection is used
    to align shapes before the addition.

    Parameters
    ----------
    in_dim : int
        Input vector length.
    out_dim : int
        Output vector length.
    hidden_dims : tuple[int, ...]
        Hidden layer widths.  Default ``(256, 512)``.
    dropout : float
        Dropout probability after each residual block.  Default ``0.0``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dims: tuple[int, ...] = (256, 512),
        dropout: float = 0.0,
    ) -> None:
        super().__init__(in_dim, out_dim)

        blocks: list[nn.Module] = []
        prev = in_dim

        for h in hidden_dims:
            blocks.append(
                _ResidualBlock(
                    prev,
                    h,
                    dropout=dropout,
                )
            )
            prev = h

        blocks.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*blocks)

    def architecture_config(self) -> dict:
        cfg = super().architecture_config()
        dims: list[int] = []
        for layer in self.net.children():
            if isinstance(layer, nn.Linear):
                dims.append(layer.out_features)
            elif isinstance(layer, _ResidualBlock):
                dims.append(layer.fc1.out_features)
        if dims and dims[-1] == self.out_dim:
            dims = dims[:-1]
        cfg["hidden_dims"] = tuple(dims)
        return cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the residual MLP output.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, out_dim)``.
        """
        return self.net(x)


class _ResidualBlock(nn.Module):
    """Single residual block: BN → Linear → ReLU → Linear → residual add.

    A projection shortcut is learned when input/output dims differ.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(in_dim)
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.shortcut = (
            nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.fc1(self.bn(x))
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return residual + out


class CNNHeadPredictor(BaseSurrogateModel):
    """CNN-based predictor that reshapes the input vector into a 2-D grid.

    If ``in_dim`` does not equal ``nrow * ncol``, a linear projection maps
    the input to the grid size before reshaping.

    Parameters
    ----------
    in_dim : int
        Input vector length.
    out_dim : int
        Output vector length.
    nrow : int
        Number of rows in the spatial grid.
    ncol : int
        Number of columns in the spatial grid.
    base_channels : int
        Number of channels in the first conv layer.  Default ``32``.
    depth : int
        Number of conv blocks (channels double each stage).  Default ``4``.
    kernel_size : int
        Convolution kernel size.  Default ``3``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        nrow: int,
        ncol: int,
        base_channels: int = 32,
        depth: int = 4,
        kernel_size: int = 3,
    ) -> None:
        super().__init__(in_dim, out_dim)
        self.nrow = nrow
        self.ncol = ncol

        grid_size = nrow * ncol

        # Optional input projection
        if in_dim != grid_size:
            self.input_proj: nn.Module | None = nn.Linear(in_dim, grid_size)
        else:
            self.input_proj = None

        # Conv blocks with conditional pooling
        blocks: list[nn.Module] = []
        channels = 1  # single-channel input (one head field)
        for i in range(depth):
            out_ch = base_channels * (2**i)
            pad = kernel_size // 2
            blocks.extend([
                nn.Conv2d(channels, out_ch, kernel_size, padding=pad),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                _ConditionalMaxPool(2),
            ])
            channels = out_ch
        self.conv_blocks = nn.Sequential(*blocks)

        # Adaptive pool to (1,1) then linear head
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(channels, out_dim)

    def architecture_config(self) -> dict:
        cfg = super().architecture_config()
        cfg["nrow"] = self.nrow
        cfg["ncol"] = self.ncol
        return cfg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the CNN prediction.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, out_dim)``.
        """
        B = x.shape[0]

        if self.input_proj is not None:
            x = self.input_proj(x)

        # Reshape to (B, 1, nrow, ncol)
        x = x.view(B, 1, self.nrow, self.ncol)

        x = self.conv_blocks(x)
        x = self.pool(x)  # (B, C, 1, 1)
        x = x.flatten(1)  # (B, C)
        x = self.head(x)
        return x


class UNetHeadPredictor(BaseSurrogateModel):
    """U-Net style encoder-decoder with skip connections.

    The input vector is reshaped to a 2-D grid (projected first if needed),
    processed by a symmetric U-Net, and the output is mapped to
    ``(B, out_dim)``.

    Skip connections are spatially resized (nearest-neighbour interpolation)
    when the encoder and decoder feature maps do not align, which can happen
    with non-power-of-2 grid sizes.

    Parameters
    ----------
    in_dim : int
        Input vector length.
    out_dim : int
        Output vector length.
    nrow : int
        Number of rows in the spatial grid.
    ncol : int
        Number of columns in the spatial grid.
    base_channels : int
        Channels in the first encoder stage.  Default ``32``.
    depth : int
        Number of encoder stages.  Default ``3``.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        nrow: int,
        ncol: int,
        base_channels: int = 32,
        depth: int = 3,
    ) -> None:
        super().__init__(in_dim, out_dim)
        self.nrow = nrow
        self.ncol = ncol

        grid_size = nrow * ncol

        # Optional input projection
        if in_dim != grid_size:
            self.input_proj: nn.Module | None = nn.Linear(in_dim, grid_size)
        else:
            self.input_proj = None

        # --- Encoder stages ---
        self.enc_blocks = nn.ModuleList()
        self.enc_pools = nn.ModuleList()
        ch = 1  # single input channel
        for i in range(depth):
            out_ch = base_channels * (2**i)
            self.enc_blocks.append(nn.Sequential(
                nn.Conv2d(ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
            ))
            self.enc_pools.append(_ConditionalMaxPool(2))
            ch = out_ch
        self._enc_channels = [base_channels * (2**i) for i in range(depth)]

        # --- Bottleneck ---
        self.bottleneck = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.BatchNorm2d(ch),
            nn.ReLU(),
        )

        # --- Decoder stages ---
        # Each stage: Upsample → Conv → BN → ReLU
        # Skip from the corresponding encoder stage is added after the conv.
        self.dec_blocks = nn.ModuleList()
        dec_ch_in = ch
        for i in range(depth - 1, -1, -1):
            out_ch = base_channels * (2**i)
            self.dec_blocks.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(dec_ch_in, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
            ))
            dec_ch_in = out_ch

        # --- Output head ---
        # After the last decoder stage the spatial size is
        # nrow*2^depth / 2^depth rounded by floor division, which may not
        # equal nrow.  Compute the actual surviving size.
        final_r, final_c = self._surviving_size(nrow, ncol, depth)
        self._final_spatial = (final_r, final_c)

        self.out_channels = max(1, out_dim // (nrow * ncol))
        self.final_conv = nn.Conv2d(dec_ch_in, self.out_channels, 1)
        self.output_pool = nn.AdaptiveAvgPool2d((nrow, ncol))
        if out_dim != nrow * ncol:
            flat_dim = self.out_channels * nrow * ncol
            self.head: nn.Linear | None = nn.Linear(flat_dim, out_dim)
        else:
            self.head = None

    @staticmethod
    def _surviving_size(
        nrow: int, ncol: int, depth: int
    ) -> tuple[int, int]:
        """Compute the spatial size after *depth* pools then *depth* upsamples."""
        r, c = nrow, ncol
        for _ in range(depth):
            r = max(1, r // 2)
            c = max(1, c // 2)
        for _ in range(depth):
            r = r * 2
            c = c * 2
        return r, c

    def architecture_config(self) -> dict:
        cfg = super().architecture_config()
        cfg["nrow"] = self.nrow
        cfg["ncol"] = self.ncol
        return cfg

    def field_grid(self) -> tuple[int, int] | None:
        """Grid over which the output is a single field, or ``None``.

        ``__init__`` builds a dense ``head`` whenever ``out_dim`` differs from
        ``nrow * ncol``, and that layer collapses the spatial arrangement into
        an unstructured vector.  Only when the head is absent — which happens
        exactly when ``out_dim == nrow * ncol`` — does ``forward`` emit one
        value per grid cell.

        Declaring the grid conditionally is what stops
        :func:`flopy_surrogate.core.transfer.predict_on_grid` from resampling a
        dense vector as though it were spatial.

        Examples
        --------
        >>> m = UNetHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8)
        >>> m.field_grid()
        (8, 8)
        >>> UNetHeadPredictor(in_dim=64, out_dim=8, nrow=8, ncol=8).field_grid() is None
        True
        """
        if self.head is None:
            return (self.nrow, self.ncol)
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the U-Net prediction.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, out_dim)``.
        """
        B = x.shape[0]

        if self.input_proj is not None:
            x = self.input_proj(x)

        # (B, grid_size) → (B, 1, nrow, ncol)
        x = x.view(B, 1, self.nrow, self.ncol)

        # --- Encoder: collect skip feature maps ---
        skips: list[torch.Tensor] = []
        h = x
        for enc, pool in zip(self.enc_blocks, self.enc_pools):
            h = enc(h)
            skips.append(h)  # skip before pooling
            h = pool(h)

        # --- Bottleneck ---
        h = self.bottleneck(h)

        # --- Decoder with skip connections ---
        # skips are in encoder order [stage0, stage1, ..., stage_{d-1}]
        # Decoder processes stage_{d-1} first → stage0 last
        skip_idx = len(skips) - 1
        for dec in self.dec_blocks:
            h = dec(h)
            if skip_idx >= 0:
                skip = skips[skip_idx]
                # Resize skip to match decoder spatial size if needed
                if skip.shape[-2:] != h.shape[-2:]:
                    skip = F.interpolate(
                        skip, size=h.shape[-2:], mode="nearest"
                    )
                h = h + skip
                skip_idx -= 1

        # --- Output ---
        h = self.final_conv(h)  # (B, out_channels, H, W)
        h = self.output_pool(h)  # (B, out_channels, nrow, ncol)
        h = h.flatten(1)  # (B, out_channels * nrow * ncol)
        if self.head is not None:
            h = self.head(h)  # (B, out_dim)
        return h
