#!/usr/bin/env python3
"""
mulbio/models/fusion.py

Mask-aware multimodal fusion block mapping modality latents (`im`, `ehr_tab`,
`note`, `gen`) into a single shared-space latent `z_fused` in R^d.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mulbio.models.base import last_linear


class ModalityFusionBlock(nn.Module):
    """
    Pools available modality latents into `z_fused` (same `latent_dim` as inputs)
    via multihead attention (PMA-style), with optional inverse-variance weighting.
    """

    def __init__(
        self,
        modalities: tuple[str, ...] = ("im", "ehr_tab", "note", "gen"),
        latent_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.0,
        use_precision_weighting: bool = False,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.latent_dim = latent_dim
        self.use_precision_weighting = use_precision_weighting

        self.mod_emb = nn.ParameterDict(
            {m: nn.Parameter(torch.zeros(latent_dim)) for m in self.modalities}
        )
        for p in self.mod_emb.values():
            nn.init.normal_(p, std=0.02)

        self.query = nn.Parameter(torch.zeros(1, 1, latent_dim))
        nn.init.normal_(self.query, std=0.02)

        self.attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_in = nn.LayerNorm(latent_dim)
        self.proj_out = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
        )
        _final = last_linear(self.proj_out)
        nn.init.zeros_(_final.weight)
        nn.init.zeros_(_final.bias)

    def forward(
        self,
        latents: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor] | None = None,
        log_vars: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            latents: modality -> `(B, D)` tensors.
            masks: optional modality -> `(B,)` availability masks (`> 0` = present).
            log_vars: optional modality -> `(B, D)` log-variances for precision scaling.

        Returns:
            `z_fused` of shape `(B, D)`.
        """
        present_mods = [m for m in self.modalities if m in latents]
        if not present_mods:
            raise ValueError("At least one modality latent must be provided to ModalityFusionBlock.")

        ref = latents[present_mods[0]]
        bsz, dim = ref.shape
        device, dtype = ref.device, ref.dtype

        tokens = []
        avail = []
        fallback_weights = []

        for m in present_mods:
            z = latents[m].to(device=device, dtype=dtype)
            if masks is not None and m in masks:
                avail_m = (masks[m].to(device=device) > 0).view(bsz, 1)
            else:
                avail_m = torch.ones((bsz, 1), device=device, dtype=torch.bool)

            if self.use_precision_weighting and log_vars is not None and m in log_vars:
                prec = torch.exp(-log_vars[m].to(device=device, dtype=dtype).clamp(-8.0, 8.0))
                z = z * (prec / prec.mean(dim=-1, keepdim=True).clamp_min(1e-6))

            tok = self.norm_in(z + self.mod_emb[m].to(device=device, dtype=dtype))
            tokens.append(tok)
            avail.append(avail_m)
            fallback_weights.append(avail_m.to(dtype=dtype))

        # (B, M, D)
        kv = torch.stack(tokens, dim=1)
        avail_mat = torch.stack([a.squeeze(-1) for a in avail], dim=1)  # (B, M)
        key_padding_mask = ~avail_mat

        # Guard against rows where every modality is masked out.
        all_missing = ~avail_mat.any(dim=1)
        if all_missing.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_missing] = False

        q = self.query.expand(bsz, -1, -1).to(device=device, dtype=dtype)
        pooled, _ = self.attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        pooled = pooled.squeeze(1)

        # Fallback mean over available latents in case MHA outputs NaN on edge masks.
        w = torch.stack(fallback_weights, dim=1).unsqueeze(-1)  # (B, M, 1, 1) -> broadcast with (B, M, D)
        w_sum = w.sum(dim=1).clamp_min(1.0)                     # (B, 1, 1)
        mean_fallback = (kv * w.squeeze(-1)).sum(dim=1) / w_sum.squeeze(-1)
        pooled = torch.where(torch.isfinite(pooled), pooled, mean_fallback)

        # Residual stay-in-space projection.
        return mean_fallback + self.proj_out(pooled)
