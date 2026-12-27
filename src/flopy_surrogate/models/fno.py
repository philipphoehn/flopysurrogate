"""Fourier Neural Operator (FNO) head-field predictor."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from flopy_surrogate.models.base import BaseSurrogateModel


class SpectralConv2d(nn.Module):
    """2D spectral convolution using truncated complex Fourier modes.

    Parameters
    ----------
    in_ch : int
        Input channel count.
    out_ch : int
        Output channel count.
    modes1 : int
        Number of retained modes along the height axis.
    modes2 : int
        Number of retained modes along the width axis.
    """

    def __init__(self, in_ch: int, out_ch: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        scale = (2.0 / (in_ch * out_ch)) ** 0.5
        self.w1_real = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w1_imag = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w2_real = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.w2_imag = nn.Parameter(scale * torch.randn(in_ch, out_ch, modes1, modes2))
        self.in_ch = in_ch
        self.out_ch = out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply truncated Fourier convolution.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(B, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(B, out_ch, H, W)``.
        """
        B, C, H, W = x.shape
        x_f = torch.fft.rfft2(x)  # (B, C, H, W//2+1) complex64
        out = torch.zeros(
            B, self.out_ch, H, W // 2 + 1,
            dtype=torch.complex64, device=x.device,
        )
        m1, m2 = self.modes1, self.modes2

        if m1 > 0 and m2 > 0:
            # Region 1: top-left corner [0:m1, 0:m2]
            x1 = x_f[:, :, :m1, :m2]
            a, b = x1.real, x1.imag
            c, d = self.w1_real, self.w1_imag
            out_r = torch.einsum("bcij,coij->boij", a, c) - torch.einsum("bcij,coij->boij", b, d)
            out_i = torch.einsum("bcij,coij->boij", a, d) + torch.einsum("bcij,coij->boij", b, c)
            out[:, :, :m1, :m2] = out_r + 1j * out_i

            # Region 2: bottom-left corner [H-m1:, 0:m2]
            x2 = x_f[:, :, H - m1:, :m2]
            a2, b2 = x2.real, x2.imag
            c2, d2 = self.w2_real, self.w2_imag
            out_r2 = (torch.einsum("bcij,coij->boij", a2, c2)
                      - torch.einsum("bcij,coij->boij", b2, d2))
            out_i2 = (torch.einsum("bcij,coij->boij", a2, d2)
                      + torch.einsum("bcij,coij->boij", b2, c2))
            out[:, :, H - m1:, :m2] = out_r2 + 1j * out_i2

        return torch.fft.irfft2(out, s=(H, W))


class FNOHeadPredictor(BaseSurrogateModel):
    """Fourier Neural Operator surrogate for head-field prediction.

    Architecture
    ------------
    1. **Lifting** – map the flat input vector to a 2D feature map
       of shape ``(B, width, nrow, ncol)``.
    2. **FNO blocks** (× ``layers``) – spectral convolution in Fourier
       space + 1×1 pointwise convolution, with a residual skip and GELU.
    3. **Projection** – flatten and project to ``out_dim``.

    Parameters
    ----------
    in_dim : int
        Input vector length (e.g. nrow * ncol for a single-layer head,
        or larger when extra parameters are concatenated).
    out_dim : int
        Output vector length (typically nrow * ncol).
    nrow : int
        Number of rows in the model grid.
    ncol : int
        Number of columns in the model grid.
    n_params : int
        Number of extra scalar parameters appended to the head field
        (informational; the lifting logic keys off ``in_dim``).
    modes : int
        Number of Fourier modes to retain per axis.  Clamped to
        ``nrow // 2`` and ``ncol // 2`` respectively.
    layers : int
        Number of spectral convolution blocks.
    width : int
        Channel width (embedding dimension) of the FNO.

    Examples
    --------
    >>> m = FNOHeadPredictor(in_dim=100, out_dim=100, nrow=10, ncol=10, modes=2, layers=1, width=8)
    >>> x = torch.randn(1, 100)
    >>> y = m(x)
    >>> y.shape
    torch.Size([1, 100])
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        nrow: int,
        ncol: int,
        n_params: int = 0,
        modes: int = 4,
        layers: int = 3,
        width: int = 32,
    ) -> None:
        super().__init__(in_dim, out_dim)
        self.nrow = nrow
        self.ncol = ncol
        self.n_params = n_params
        self.modes = modes
        self.layers = layers
        self.width = width

        m1 = min(modes, nrow // 2)
        m2 = min(modes, ncol // 2)

        # --- Lifting ---
        if in_dim == nrow * ncol:
            self.lift: nn.Module = nn.Conv2d(1, width, kernel_size=1)
        else:
            self.lift = nn.Linear(in_dim, width * nrow * ncol)

        # --- FNO blocks ---
        self.spectral_convs = nn.ModuleList(
            [SpectralConv2d(width, width, m1, m2) for _ in range(layers)]
        )
        self.pointwise_convs = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(layers)]
        )

        # --- Projection head (resolution-independent 1x1 conv) ---
        out_ch = max(1, out_dim // (nrow * ncol))
        self.proj = nn.Conv2d(width, out_ch, kernel_size=1)
        self.proj_linear = (
            nn.Linear(out_ch * nrow * ncol, out_dim)
            if out_dim != nrow * ncol
            else None
        )

    def architecture_config(self) -> dict:
        cfg = super().architecture_config()
        cfg["nrow"] = self.nrow
        cfg["ncol"] = self.ncol
        cfg["n_params"] = self.n_params
        cfg["modes"] = self.modes
        cfg["layers"] = self.layers
        cfg["width"] = self.width
        return cfg

    def field_grid(self) -> tuple[int, int]:
        """Output is a single field on the ``(nrow, ncol)`` grid.

        The projection is a 1x1 convolution over the feature map, so every
        output cell is one grid cell.  Unlike the convolutional models in
        :mod:`flopy_surrogate.models.spatial`, this class never pools
        spatially, which is what makes
        :meth:`forward_at_grid` meaningful.

        Examples
        --------
        >>> m = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8, modes=2)
        >>> m.field_grid()
        (8, 8)
        """
        return (self.nrow, self.ncol)

    def native_grid(self) -> tuple[int, int]:
        """Return the grid this model was constructed for as ``(nrow, ncol)``.

        Examples
        --------
        >>> m = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8, modes=2)
        >>> m.native_grid()
        (8, 8)
        """
        return (self.nrow, self.ncol)

    def min_grid(self) -> tuple[int, int]:
        """Smallest grid the retained spectral modes can serve.

        ``SpectralConv2d`` slices the real FFT as ``[:m1, :m2]`` where ``m1``
        and ``m2`` are frozen at construction.  The real-FFT width is
        ``ncol // 2 + 1``, so a target grid is servable when
        ``nrow >= m1`` and ``ncol // 2 + 1 >= m2``.  Below that the
        einsum operand sizes disagree and torch raises an opaque error;
        this method lets callers check first.

        Examples
        --------
        >>> m = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8, modes=2)
        >>> m.min_grid()
        (2, 2)
        """
        conv = self.spectral_convs[0] if len(self.spectral_convs) else None
        m1 = getattr(conv, "modes1", 0) or 0
        m2 = getattr(conv, "modes2", 0) or 0
        ncol_min = max(1, 2 * (m2 - 1)) if m2 > 1 else 1
        return (max(1, m1), ncol_min)

    def forward_at_grid(self, x: torch.Tensor, nrow: int, ncol: int) -> torch.Tensor:
        """Evaluate the operator on an arbitrary target grid.

        The spectral convolution allocates its output from the *input* shape and
        the lifting, pointwise and projection layers are 1x1 convolutions, so
        none of them depend on the construction grid.  This method exposes that
        by skipping the fixed reshape in :meth:`forward` and using the target
        grid directly, which makes a trained surrogate usable on a different
        discretisation of the same physical domain.

        The input must already be expressed on the target grid; use
        :func:`flopy_surrogate.core.transfer.resample_state` to move a field
        there first.  No interpolation happens inside the network.

        Parameters
        ----------
        x : torch.Tensor
            Batch of fields on the target grid, shape ``(B, nrow * ncol)``.
        nrow, ncol : int
            Target grid dimensions.

        Returns
        -------
        torch.Tensor
            Fields on the target grid, shape ``(B, nrow * ncol)``.

        Raises
        ------
        ValueError
            If the model is not field-sized, the input length does not match
            ``nrow * ncol``, or the target grid is smaller than the retained
            spectral modes.

        Examples
        --------
        >>> _ = torch.manual_seed(0)
        >>> m = FNOHeadPredictor(in_dim=64, out_dim=64, nrow=8, ncol=8, modes=2)
        >>> m.forward_at_grid(torch.randn(1, 256), 16, 16).shape
        torch.Size([1, 256])
        >>> m.forward_at_grid(torch.randn(1, 64), 8, 8).shape
        torch.Size([1, 64])
        """
        nrow = int(nrow)
        ncol = int(ncol)
        if nrow <= 0 or ncol <= 0:
            raise ValueError(f"target grid must be positive, got {nrow}x{ncol}")

        native = self.nrow * self.ncol
        if self.in_dim != native or self.out_dim != native:
            raise ValueError(
                "forward_at_grid supports field-sized models only "
                f"(in_dim == out_dim == nrow * ncol); got in_dim={self.in_dim}, "
                f"out_dim={self.out_dim}, native grid {self.nrow}x{self.ncol}"
            )
        if x.shape[-1] != nrow * ncol:
            raise ValueError(
                f"input has {x.shape[-1]} features but target grid "
                f"{nrow}x{ncol} needs {nrow * ncol}"
            )

        min_r, min_c = self.min_grid()
        if nrow < min_r or ncol < min_c:
            raise ValueError(
                f"target grid {nrow}x{ncol} is below the minimum "
                f"{min_r}x{min_c} supported by {self.modes} retained spectral "
                f"modes (needs nrow >= {min_r} and ncol // 2 + 1 >= modes)"
            )

        B = x.shape[0]
        y = x.reshape(B, 1, nrow, ncol)
        y = self.lift(y)
        for spec, pw in zip(self.spectral_convs, self.pointwise_convs):
            y = y + spec(y) + pw(y)
            y = F.gelu(y)
        y = self.proj(y)
        return y.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map input state to output head field.

        Parameters
        ----------
        x : torch.Tensor
            Batch of input states, shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            Batch of predicted head fields, shape ``(B, out_dim)``.
        """
        B = x.shape[0]

        # Lifting to 2D feature map
        if self.in_dim == self.nrow * self.ncol:
            x = x.view(B, 1, self.nrow, self.ncol)
            x = self.lift(x)  # (B, width, nrow, ncol)
        else:
            x = self.lift(x)  # (B, width * nrow * ncol)
            x = x.view(B, self.width, self.nrow, self.ncol)

        # FNO blocks: spectral + pointwise + residual + GELU
        for spec, pw in zip(self.spectral_convs, self.pointwise_convs):
            x = x + spec(x) + pw(x)
            x = F.gelu(x)

        # Projection: 1x1 conv on 2D map (resolution-independent)
        x = self.proj(x)  # (B, out_ch, nrow, ncol)
        if self.proj_linear is not None:
            x = x.flatten(1)  # (B, out_ch * nrow * ncol)
            x = self.proj_linear(x)  # (B, out_dim)
        else:
            x = x.flatten(1)  # (B, out_dim)
        return x
