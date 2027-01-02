"""Continuous-time latent predictor for MulBio longitudinal aging and rollouts.

Matches the call signature expected by `mulbio.api.MulbioPipeline.age_nifti`:
    z_out = predictor(
        z_in,
        t_in,
        t_out,
        static_values=...,
        static_mask=...,
        context=...,
    )

Key properties:
  - **Exact `age + 0` identity:** Zero-initialized residual output projection plus
    an explicit `|t_out - t_in| < 1e-8` gate guarantee `z_out == z_in` at `dt == 0`.
  - **Static covariate conditioning:** Optional FiLM modulation from
    `(static_values, static_mask)` (e.g., demographics, APOE status, baseline labs).
  - **Multi-step ODE rollout:** Integrates `dz/dt = f(z, t, cond)` over `ode_steps`
    midpoint steps so arbitrary horizons (forward or backward) compose smoothly.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from mulbio.dims import DEFAULT_LATENT_DIM
from mulbio.models.base import last_linear


class FiLMConditioner(nn.Module):
    """Maps masked static covariates `(static_values, static_mask)` to FiLM `(gamma, beta)`."""

    def __init__(self, static_dim: int, latent_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.static_dim = static_dim
        self.net = nn.Sequential(
            nn.Linear(static_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        # Initialize to identity modulation (gamma=0 -> 1 + 0, beta=0)
        _final = last_linear(self.net)
        nn.init.zeros_(_final.weight)
        nn.init.zeros_(_final.bias)

    def forward(
        self,
        static_values: torch.Tensor,
        static_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if static_mask is None:
            mask = torch.ones_like(static_values)
        else:
            mask = static_mask.to(
                dtype=static_values.dtype, device=static_values.device
            )
        masked_vals = static_values * mask
        params = self.net(torch.cat([masked_vals, mask], dim=-1))
        gamma, beta = params.chunk(2, dim=-1)
        return gamma, beta


class ContinuousTimePredictor(nn.Module):
    """Residual continuous-time latent predictor for `MulbioPipeline.age_nifti`.

    Integrates a learned velocity field `f(z, t, dt, cond)` from `t_in` to `t_out`
    using midpoint (RK2) steps. When `t_out == t_in`, it returns `z_in` unchanged.

    Args:
        latent_dim: Dimension of the shared patient latent space `Z`.
        hidden_dim: Hidden width of the velocity MLP.
        static_dim: Optional number of static demographic/covariate channels.
        ode_steps: Number of RK2 integration steps per rollout (matches `MulbioConfig.ode_steps`).
        age_scale: Scaling divisor for ages in years (default `100.0`).
        dt_scale: Scaling divisor for elapsed time in years (default `10.0`).
    """

    def __init__(
        self,
        latent_dim: int = DEFAULT_LATENT_DIM,
        hidden_dim: int | None = None,
        static_dim: int = 0,
        ode_steps: int = 8,
        age_scale: float = 100.0,
        dt_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        h_dim = int(hidden_dim or latent_dim)
        self.static_dim = int(static_dim)
        self.ode_steps = max(1, int(ode_steps))
        self.age_scale = float(age_scale)
        self.dt_scale = float(dt_scale)

        self.film: FiLMConditioner | None = (
            FiLMConditioner(
                static_dim=self.static_dim,
                latent_dim=self.latent_dim,
                hidden_dim=min(h_dim, 256),
            )
            if self.static_dim > 0
            else None
        )

        # Input features: [z, t_cur / age_scale, dt / dt_scale]
        self.in_norm = nn.LayerNorm(self.latent_dim)
        self.velocity = nn.Sequential(
            nn.Linear(self.latent_dim + 2, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Linear(h_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, self.latent_dim),
        )
        # Zero-init final layer so initial rollouts preserve z_in exactly
        _final = last_linear(self.velocity)
        nn.init.zeros_(_final.weight)
        nn.init.zeros_(_final.bias)

    def _velocity_field(
        self,
        z: torch.Tensor,
        t_cur: torch.Tensor,
        dt_total: torch.Tensor,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.in_norm(z)
        if gamma is not None and beta is not None:
            h = h * (1.0 + gamma) + beta
        feat = torch.cat([h, t_cur / self.age_scale, dt_total / self.dt_scale], dim=-1)
        return self.velocity(feat)

    def forward(
        self,
        z_in: torch.Tensor,
        t_in: torch.Tensor,
        t_out: torch.Tensor,
        static_values: torch.Tensor | None = None,
        static_mask: torch.Tensor | None = None,
        context: Any = None,
    ) -> torch.Tensor:
        """Roll latent state `z_in` from `t_in` to `t_out` (in years).

        Args:
            z_in: Input latent tensor of shape `(B, latent_dim)`.
            t_in: Input age tensor of shape `(B,)` or `(B, 1)`.
            t_out: Target age tensor of shape `(B,)` or `(B, 1)`.
            static_values: Optional static covariate tensor `(B, static_dim)`.
            static_mask: Optional binary observation mask `(B, static_dim)`.
            context: Optional `ConditioningBundle` (accepted for `MulbioPipeline` API parity).

        Returns:
            Predicted latent tensor of shape `(B, latent_dim)`.
        """
        del context
        bsz = z_in.shape[0]
        t0 = t_in.to(device=z_in.device, dtype=z_in.dtype).reshape(bsz, 1)
        t1 = t_out.to(device=z_in.device, dtype=z_in.dtype).reshape(bsz, 1)
        dt = t1 - t0

        if bool((dt.abs() < 1e-8).all()):
            return z_in

        gamma: torch.Tensor | None = None
        beta: torch.Tensor | None = None
        if self.film is not None and static_values is not None:
            sv = static_values.to(device=z_in.device, dtype=z_in.dtype)
            if sv.shape[-1] == self.static_dim:
                gamma, beta = self.film(sv, static_mask)

        step_dt = dt / float(self.ode_steps)
        z = z_in
        t_cur = t0
        for _ in range(self.ode_steps):
            k1 = self._velocity_field(z, t_cur, dt, gamma=gamma, beta=beta)
            z_mid = z + 0.5 * step_dt * k1
            k2 = self._velocity_field(
                z_mid, t_cur + 0.5 * step_dt, dt, gamma=gamma, beta=beta
            )
            z = z + step_dt * k2
            t_cur = t_cur + step_dt

        # Preserve exact identity for any individual row in a mixed batch with dt == 0
        is_zero = dt.abs() < 1e-8
        return torch.where(is_zero, z_in, z)
