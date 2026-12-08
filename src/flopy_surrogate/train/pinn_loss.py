"""Physics-informed neural network (PINN) loss for groundwater head fields."""

from __future__ import annotations

import torch
import torch.nn as nn


class PINNHeadLoss(nn.Module):
    """Combined data + PDE residual + well-balance loss."""

    def __init__(self, w_data=1.0, w_pde=0.1, w_well=1.0, cell_size=1.0):
        super().__init__()
        self.w_data = w_data
        self.w_pde = w_pde
        self.w_well = w_well
        self.cell_size = cell_size

    def forward(self, pred, target, well_locs=None, well_rates=None, mask=None):
        data_loss = torch.nn.functional.mse_loss(pred, target)
        lap = self._laplacian(pred)
        if mask is not None:
            pde_loss = (lap * mask).pow(2).mean()
        else:
            pde_loss = lap.pow(2).mean()
        well_loss = torch.tensor(0.0, device=pred.device)
        if well_locs is not None and well_rates is not None:
            well_loss = self._well_balance(pred, well_locs, well_rates)
        return self.w_data * data_loss + self.w_pde * pde_loss + self.w_well * well_loss

    def _laplacian(self, h):
        """Interior-only central-difference Laplacian."""
        cs = self.cell_size
        d2x = (h[:, 1:-1, 2:] - 2 * h[:, 1:-1, 1:-1] + h[:, 1:-1, :-2]) / (cs * cs)
        d2y = (h[:, 2:, 1:-1] - 2 * h[:, 1:-1, 1:-1] + h[:, :-2, 1:-1]) / (cs * cs)
        interior = d2x + d2y
        result = torch.zeros_like(h)
        result[:, 1:-1, 1:-1] = interior
        return result

    def _well_balance(self, pred, well_locs, well_rates):
        B = pred.shape[0]
        loss = torch.tensor(0.0, device=pred.device)
        for i in range(B):
            for j in range(well_locs.shape[1]):
                r = int(well_locs[i, j, 0].item())
                c = int(well_locs[i, j, 1].item())
                if 0 <= r < pred.shape[1] and 0 <= c < pred.shape[2]:
                    loss = loss + (pred[i, r, c] * well_rates[i, j]).pow(2)
        return loss
