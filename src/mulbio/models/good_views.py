"""Projector and queue-stabilized second-order anti-collapse head for good-view JEPAs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _scale_grad(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Keep forward scalar unchanged for logging while scaling backward gradient by `factor`."""
    if factor == 1.0:
        return x
    return x * factor + x.detach() * (1.0 - factor)


class GoodViewHead(nn.Module):
    """MLP projector + symmetric MSE invariance + queue-augmented VICReg anti-collapse."""

    # Declared so `nn.Module.__getattr__` (typed `Tensor | Module`) does not erase them.
    _queue: torch.Tensor
    _queue_filled: torch.Tensor
    _queue_ptr: torch.Tensor

    def __init__(
        self,
        embed_dim: int,
        proj_dim: int | None = None,
        queue_size: int = 64,
        sim_weight: float = 1.0,
        var_weight: float = 1.0,
        cov_weight: float = 0.04,
        var_target: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        out_dim = proj_dim or embed_dim
        hidden_dim = embed_dim * 2
        self.out_dim = out_dim
        self.queue_size = queue_size
        self.sim_weight = sim_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.var_target = var_target
        self.eps = eps

        self.projector = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.register_buffer("_queue", torch.zeros(queue_size, out_dim))
        self.register_buffer("_queue_filled", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_queue_ptr", torch.tensor(0, dtype=torch.long))

    def _var_cov_reg(self, p_active: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        filled = int(self._queue_filled.item())
        if filled > 0:
            z_pool = torch.cat([p_active, self._queue[:filled].detach().float()], dim=0)
        else:
            z_pool = p_active

        n_total = z_pool.shape[0]
        if n_total < 2:
            zero = p_active.new_tensor(0.0)
            return zero, zero

        zc = z_pool - z_pool.mean(dim=0, keepdim=True)
        std = torch.sqrt(zc.var(dim=0, unbiased=False) + self.eps)
        var_loss = F.relu(self.var_target - std).mean()

        cov = (zc.T @ zc) / float(max(n_total - 1, 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / float(zc.shape[1])

        grad_factor = float(n_total) / float(max(p_active.shape[0], 1))
        return _scale_grad(var_loss, grad_factor), _scale_grad(cov_loss, grad_factor)

    @torch.no_grad()
    def _enqueue(self, p_single_view: torch.Tensor) -> None:
        if self.queue_size <= 0 or p_single_view.numel() == 0:
            return
        rows = p_single_view.detach().to(self._queue.dtype)
        n = rows.shape[0]
        if n >= self.queue_size:
            self._queue.copy_(rows[-self.queue_size :])
            self._queue_filled.fill_(self.queue_size)
            self._queue_ptr.fill_(0)
            return

        ptr = int(self._queue_ptr.item())
        end = ptr + n
        if end <= self.queue_size:
            self._queue[ptr:end].copy_(rows)
        else:
            first = self.queue_size - ptr
            self._queue[ptr:].copy_(rows[:first])
            self._queue[: end - self.queue_size].copy_(rows[first:])

        self._queue_ptr.fill_(end % self.queue_size)
        self._queue_filled.fill_(
            min(self.queue_size, int(self._queue_filled.item()) + n)
        )

    def forward(
        self, z1: torch.Tensor, z2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(total_loss, p1, p2)` in fp32 for numerical stability under AMP."""
        p1 = self.projector(z1).float()
        p2 = self.projector(z2).float()

        sim_loss = F.mse_loss(p1, p2)
        var1, cov1 = self._var_cov_reg(p1)
        var2, cov2 = self._var_cov_reg(p2)
        var_loss = 0.5 * (var1 + var2)
        cov_loss = 0.5 * (cov1 + cov2)

        if self.training:
            self._enqueue(p1)

        total = (
            self.sim_weight * sim_loss
            + self.var_weight * var_loss
            + self.cov_weight * cov_loss
        )
        return total, p1, p2
