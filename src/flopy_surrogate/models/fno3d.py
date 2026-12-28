"""3-D Fourier Neural Operator for multi-layer aquifer head prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from flopy_surrogate.models.base import BaseSurrogateModel


class SpectralConv3d(nn.Module):
    """3-D spectral convolution using truncated complex Fourier modes.

    Parameters
    ----------
    in_ch : int
        Input channel count.
    out_ch : int
        Output channel count.
    modes1 : int
        Number of retained modes along the D (depth/layer) axis.
    modes2 : int
        Number of retained modes along the H (row) axis.
    modes3 : int
        Number of retained modes along the W (column) axis.

    Notes
    -----
    The weight tensors have fixed shape ``(in_ch, out_ch, modes1, modes2, modes3)``
    and do **not** depend on the spatial input size, making the operator
    resolution-independent.  The caller must ensure that the spatial dimensions
    are at least ``2 * modes`` along each axis.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        modes1: int,
        modes2: int,
        modes3: int,
    ) -> None:
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.in_ch = in_ch
        self.out_ch = out_ch
        scale = (2.0 / (in_ch * out_ch)) ** 0.5
        self.w1_real = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes1, modes2, modes3)
        )
        self.w1_imag = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes1, modes2, modes3)
        )
        self.w2_real = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes1, modes2, modes3)
        )
        self.w2_imag = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes1, modes2, modes3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply truncated 3-D Fourier convolution.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(B, C, D, H, W)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(B, out_ch, D, H, W)``.
        """
        B, C, D, H, W = x.shape
        Wf = W // 2 + 1  # real-FFT size along W
        x_f = torch.fft.rfftn(x, dim=(2, 3, 4))  # (B, C, D, H, Wf)
        m1, m2, m3 = self.modes1, self.modes2, self.modes3

        if m1 > 0 and m2 > 0 and m3 > 0:
            # Region 1: front-top-left corner [0:m1, 0:m2, 0:m3]
            x1 = x_f[:, :, :m1, :m2, :m3]
            a, b = x1.real, x1.imag
            c, d = self.w1_real, self.w1_imag
            r1 = (torch.einsum("bcijk,coijk->boijk", a, c)
                  - torch.einsum("bcijk,coijk->boijk", b, d))
            i1 = (torch.einsum("bcijk,coijk->boijk", a, d)
                  + torch.einsum("bcijk,coijk->boijk", b, c))

            # Region 2: back-top-left corner [D-m1:, 0:m2, 0:m3]
            x2 = x_f[:, :, D - m1:, :m2, :m3]
            a2, b2 = x2.real, x2.imag
            c2, d2 = self.w2_real, self.w2_imag
            r2 = (torch.einsum("bcijk,coijk->boijk", a2, c2)
                  - torch.einsum("bcijk,coijk->boijk", b2, d2))
            i2 = (torch.einsum("bcijk,coijk->boijk", a2, d2)
                  + torch.einsum("bcijk,coijk->boijk", b2, c2))

            # Pad each region to full frequency-space size (differentiable)
            # Region 1 is at the origin → pad the trailing side of each axis
            r1_full = F.pad(r1, (0, Wf - m3, 0, H - m2, 0, D - m1))
            i1_full = F.pad(i1, (0, Wf - m3, 0, H - m2, 0, D - m1))
            # Region 2 is at [D-m1:, 0:m2, 0:m3] → pad leading D, trailing H/W
            r2_full = F.pad(r2, (0, Wf - m3, 0, H - m2, D - m1, 0))
            i2_full = F.pad(i2, (0, Wf - m3, 0, H - m2, D - m1, 0))

            out = (r1_full + r2_full) + 1j * (i1_full + i2_full)
        else:
            out = torch.zeros(
                B, self.out_ch, D, H, Wf,
                dtype=torch.complex64, device=x.device,
            )

        return torch.fft.irfftn(out, s=(D, H, W), dim=(2, 3, 4))


class FNO3DHeadPredictor(BaseSurrogateModel):
    """3-D Fourier Neural Operator surrogate for multi-layer head-field prediction.

    Architecture
    ------------
    1. **Lifting** – map the flat input vector to a 3-D feature map of shape
       ``(B, width, nlayer, nrow, ncol)`` via a 1×1×1 convolution.
    2. **FNO blocks** (× ``layers``) – 3-D spectral convolution + 1×1×1
       pointwise convolution, with a residual skip and GELU.
    3. **Projection** – 1×1×1 convolution to ``out_ch`` channels, flatten
       and (optionally) a linear layer to ``out_dim``.

    Resolution-independent: all convolutions are 1×1×1 and spectral weights
    have fixed size, so ``state_dict`` shapes do not depend on D/H/W.

    Parameters
    ----------
    in_dim : int
        Input vector length (typically ``nlayer * nrow * ncol``, or larger
        when extra parameters are concatenated).
    out_dim : int
        Output vector length (typically ``nlayer * nrow * ncol``).
    nlayer : int
        Number of vertical aquifer layers (D-axis).
    nrow : int
        Number of rows (H-axis).
    ncol : int
        Number of columns (W-axis).
    n_params : int
        Number of extra scalar parameters (informational).
    modes : int
        Number of Fourier modes to retain per axis.
    layers : int
        Number of spectral convolution blocks.
    width : int
        Channel width (embedding dimension).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        nlayer: int,
        nrow: int,
        ncol: int,
        n_params: int = 0,
        modes: int = 4,
        layers: int = 3,
        width: int = 32,
    ) -> None:
        super().__init__(in_dim, out_dim)
        self.nlayer = nlayer
        self.nrow = nrow
        self.ncol = ncol
        self.n_params = n_params
        self.modes = modes
        self.layers = layers
        self.width = width

        # --- Lifting (resolution-independent 1x1x1 conv) ---
        if in_dim == nlayer * nrow * ncol:
            self.lift: nn.Module = nn.Conv3d(1, width, kernel_size=1)
        else:
            self.lift = nn.Linear(in_dim, width * nlayer * nrow * ncol)

        # --- FNO blocks ---
        self.spectral_convs = nn.ModuleList(
            [SpectralConv3d(width, width, modes, modes, modes) for _ in range(layers)]
        )
        self.pointwise_convs = nn.ModuleList(
            [nn.Conv3d(width, width, kernel_size=1) for _ in range(layers)]
        )

        # --- Projection (resolution-independent 1x1x1 conv) ---
        out_ch = max(1, out_dim // (nlayer * nrow * ncol))
        self.proj = nn.Conv3d(width, out_ch, kernel_size=1)
        self.proj_linear: nn.Linear | None = (
            nn.Linear(out_ch * nlayer * nrow * ncol, out_dim)
            if out_dim != nlayer * nrow * ncol
            else None
        )

    def architecture_config(self) -> dict:
        cfg = super().architecture_config()
        cfg["nlayer"] = self.nlayer
        cfg["nrow"] = self.nrow
        cfg["ncol"] = self.ncol
        cfg["n_params"] = self.n_params
        cfg["modes"] = self.modes
        cfg["layers"] = self.layers
        cfg["width"] = self.width
        return cfg

    def field_grid(self) -> tuple[int, int, int]:
        """Output is a single field on the ``(nlayer, nrow, ncol)`` grid.

        The projection is a 1x1x1 convolution over the feature volume, so
        every output cell is one grid cell.  This class never pools spatially,
        which is what makes :meth:`forward_at_grid` meaningful.

        Examples
        --------
        >>> m = FNO3DHeadPredictor(in_dim=32, out_dim=32, nlayer=2, nrow=4,
        ...                        ncol=4, modes=2)
        >>> m.field_grid()
        (2, 4, 4)
        """
        return (self.nlayer, self.nrow, self.ncol)

    def native_grid(self) -> tuple[int, int, int]:
        """Return the grid this model was built for as ``(nlayer, nrow, ncol)``.

        Examples
        --------
        >>> m = FNO3DHeadPredictor(in_dim=32, out_dim=32, nlayer=2, nrow=4,
        ...                        ncol=4, modes=2)
        >>> m.native_grid()
        (2, 4, 4)
        """
        return (self.nlayer, self.nrow, self.ncol)

    def min_grid(self) -> tuple[int, int, int]:
        """Conservative smallest grid the retained spectral modes can serve.

        ``SpectralConv3d`` slices the real FFT as ``[:m1, :m2, :m3]`` where all
        three equal the construction ``modes`` value (3-D modes are *not*
        clamped, unlike the 2-D model).  A target grid is safely servable when
        ``nlayer >= modes``, ``nrow >= modes`` and ``ncol // 2 + 1 >= modes``.
        This is a guard, not an exact boundary: smaller grids may still run
        because size-one axes broadcast, but the result is not meaningful.

        Examples
        --------
        >>> m = FNO3DHeadPredictor(in_dim=32, out_dim=32, nlayer=2, nrow=4,
        ...                        ncol=4, modes=2)
        >>> m.min_grid()
        (2, 2, 2)
        """
        conv = self.spectral_convs[0] if len(self.spectral_convs) else None
        m1 = getattr(conv, "modes1", 0) or 0
        m2 = getattr(conv, "modes2", 0) or 0
        m3 = getattr(conv, "modes3", 0) or 0
        ncol_min = max(1, 2 * (m3 - 1)) if m3 > 1 else 1
        return (max(1, m1), max(1, m2), ncol_min)

    def forward_at_grid(
        self, x: torch.Tensor, nlayer: int, nrow: int, ncol: int
    ) -> torch.Tensor:
        """Evaluate the operator on an arbitrary target grid.

        The 3-D spectral convolution allocates its output from the *input*
        shape and the lifting, pointwise and projection layers are 1x1x1
        convolutions, so none of them depend on the construction grid.  This
        method skips the fixed reshape in :meth:`forward` and uses the target
        grid directly.

        The input must already be expressed on the target grid; no
        interpolation happens inside the network.

        Parameters
        ----------
        x : torch.Tensor
            Batch of fields on the target grid, shape ``(B, nlayer*nrow*ncol)``.
        nlayer, nrow, ncol : int
            Target grid dimensions.

        Returns
        -------
        torch.Tensor
            Fields on the target grid, shape ``(B, nlayer * nrow * ncol)``.

        Raises
        ------
        ValueError
            If the model is not field-sized, the input length does not match
            the target grid, or the grid is below the retained modes.

        Examples
        --------
        >>> m = FNO3DHeadPredictor(in_dim=32, out_dim=32, nlayer=2, nrow=4,
        ...                        ncol=4, modes=2, layers=1, width=8)
        >>> m.forward_at_grid(torch.zeros(1, 128), 2, 8, 8).shape
        torch.Size([1, 128])
        >>> m.forward_at_grid(torch.zeros(1, 32), 2, 4, 4).shape
        torch.Size([1, 32])
        """
        nlayer = int(nlayer)
        nrow = int(nrow)
        ncol = int(ncol)
        if nlayer <= 0 or nrow <= 0 or ncol <= 0:
            raise ValueError(
                f"target grid must be positive, got {nlayer}x{nrow}x{ncol}"
            )

        native = self.nlayer * self.nrow * self.ncol
        if self.in_dim != native or self.out_dim != native:
            raise ValueError(
                "forward_at_grid supports field-sized models only "
                f"(in_dim == out_dim == nlayer * nrow * ncol); got in_dim="
                f"{self.in_dim}, out_dim={self.out_dim}"
            )
        if x.shape[-1] != nlayer * nrow * ncol:
            raise ValueError(
                f"input has {x.shape[-1]} features but target grid "
                f"{nlayer}x{nrow}x{ncol} needs {nlayer * nrow * ncol}"
            )

        min_d, min_r, min_c = self.min_grid()
        if nlayer < min_d or nrow < min_r or ncol < min_c:
            raise ValueError(
                f"target grid {nlayer}x{nrow}x{ncol} is below the minimum "
                f"{min_d}x{min_r}x{min_c} supported by {self.modes} retained "
                f"spectral modes"
            )

        B = x.shape[0]
        y = x.reshape(B, 1, nlayer, nrow, ncol)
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

        # Lifting to 3-D feature map
        if self.in_dim == self.nlayer * self.nrow * self.ncol:
            x = x.view(B, 1, self.nlayer, self.nrow, self.ncol)
            x = self.lift(x)  # (B, width, D, H, W)
        else:
            x = self.lift(x)  # (B, width * D * H * W)
            x = x.view(B, self.width, self.nlayer, self.nrow, self.ncol)

        # FNO blocks: spectral + pointwise + residual + GELU
        for spec, pw in zip(self.spectral_convs, self.pointwise_convs):
            x = x + spec(x) + pw(x)
            x = F.gelu(x)

        # Projection: 1x1x1 conv on 3-D map (resolution-independent)
        x = self.proj(x)  # (B, out_ch, D, H, W)
        if self.proj_linear is not None:
            x = x.flatten(1)  # (B, out_ch * D * H * W)
            x = self.proj_linear(x)  # (B, out_dim)
        else:
            x = x.flatten(1)  # (B, out_dim)
        return x
