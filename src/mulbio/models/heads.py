"""Downstream outcome heads for right-censored survival analysis and clinical probing."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.dims import DEFAULT_LATENT_DIM


class CensoredSurvivalHead(nn.Module):
    """Discrete-time censored survival hazard head over the shared patient latent space `Z`.

    Models conditional interval hazards `h(t_k | z) = P(T = t_k | T >= t_k, z)` across `num_bins`
    follow-up intervals and derives cumulative survival curves `S(t_k | z) = prod_{j<=k} (1 - h_j)`,
    supporting right-censored clinical follow-up without proportional-hazards assumptions.

    Args:
        latent_dim: Dimension of the shared patient latent space `Z`.
        num_bins: Number of discrete follow-up time horizons (e.g., 12 monthly or quarterly bins).
        hidden_dim: Intermediate MLP hidden size.
    """

    def __init__(
        self, latent_dim: int = DEFAULT_LATENT_DIM, num_bins: int = 12, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_bins = num_bins
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_bins),
        )

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict interval hazards, cumulative survival curve, and scalar summary risk score.

        Args:
            z: Shared patient latent vector `(batch, latent_dim)`.

        Returns:
            Dictionary with keys:
                - `"hazards"`: Interval hazard probabilities `(batch, num_bins)` in `(0, 1)`.
                - `"survival"`: Cumulative survival probabilities `S(t)` `(batch, num_bins)`.
                - `"risk_score"`: Summary cumulative mortality/event risk `1 - S(t_max)` `(batch,)`.
        """
        hazards = torch.sigmoid(self.net(z))
        # Log-space cumulative product for numerical stability
        log_survival = torch.cumsum(torch.log((1.0 - hazards).clamp(min=1e-7)), dim=-1)
        survival = torch.exp(log_survival)
        risk_score = 1.0 - survival[:, -1]
        return {
            "hazards": hazards,
            "survival": survival,
            "risk_score": risk_score,
        }

    def negative_log_likelihood(
        self,
        z: torch.Tensor,
        time_bins: torch.Tensor,
        events: torch.Tensor,
        eps: float = 1e-7,
    ) -> torch.Tensor:
        """Compute right-censored discrete-time survival negative log-likelihood (NLL).

        Args:
            z: Shared patient latent representation `(batch, latent_dim)`.
            time_bins: Observed event or censoring interval index `(batch,)` in `[0, num_bins - 1]`.
            events: Binary event indicator `(batch,)` (`1` = uncensored event occurred, `0` = right-censored).
            eps: Numerical clamping floor for logarithms.

        Returns:
            Mean censored survival negative log-likelihood across the batch.
        """
        out = self.forward(z)
        hazards = out["hazards"]
        bsz, k = hazards.shape

        grid = torch.arange(k, device=z.device).unsqueeze(0).expand(bsz, -1)
        t_idx = time_bins.clamp(min=0, max=k - 1).unsqueeze(1)
        e_flag = events.float().unsqueeze(1)

        # Survive all intervals strictly prior to t_idx
        prior_mask = (grid < t_idx).float()
        at_mask = (grid == t_idx).float()

        log_survive_prior = (
            prior_mask * torch.log((1.0 - hazards).clamp(min=eps))
        ).sum(dim=-1)
        log_at_bin = (
            at_mask
            * (
                e_flag * torch.log(hazards.clamp(min=eps))
                + (1.0 - e_flag) * torch.log((1.0 - hazards).clamp(min=eps))
            )
        ).sum(dim=-1)

        return -(log_survive_prior + log_at_bin).mean()


class PhenotypeProbeHead(nn.Module):
    """Linear or shallow MLP readout head for binary/multi-label clinical outcome probing.

    Args:
        latent_dim: Shared latent dimension.
        num_targets: Number of clinical classification or regression endpoints.
    """

    def __init__(self, latent_dim: int = DEFAULT_LATENT_DIM, num_targets: int = 1) -> None:
        super().__init__()
        self.proj = nn.Linear(latent_dim, num_targets)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return raw outcome logits `(batch, num_targets)`.

        Args:
            z: Patient latent vectors `(B, embed_dim)`, typically the pooled
                output of a trunk's `encode`.

        Returns:
            Unnormalized logits `(B, num_targets)`. These are raw scores, not
            probabilities -- pair them with a loss that applies its own sigmoid
            or softmax rather than activating them here and again in the loss.
        """
        return self.proj(F.layer_norm(z, (z.shape[-1],)))
