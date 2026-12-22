"""Medical Imaging JEPA model over 3D neuroimaging (OASIS/ABIDE) and 2D scans."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.data.imaging import extract_3d_patches
from mulbio.models.base import (
    JEPAForwardOutput,
    LatentPredictor,
    clone_as_ema_target,
    update_ema_encoder,
    vicreg_variance_floor,
)


class _ViTPatchEncoder(nn.Module):
    """Vision Transformer trunk encoding 3D medical volume patches (or DINO patch features)."""

    def __init__(
        self,
        patch_dim: int,
        embed_dim: int = 256,
        num_heads: int = 4,
        depth: int = 4,
        max_patches: int = 1024,
    ) -> None:
        super().__init__()
        self.patch_proj = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_patches, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, patches: torch.Tensor, patch_indices: torch.Tensor | None = None) -> torch.Tensor:
        """Encode patch vectors `(batch, num_patches, patch_dim)` into `(batch, num_patches, embed_dim)`."""
        bsz, n, _ = patches.shape
        x = self.patch_proj(patches)
        if patch_indices is None:
            pos = self.pos_embed[:, :n, :]
        else:
            pos_bank = self.pos_embed.expand(bsz, -1, -1)
            pos = torch.gather(pos_bank, 1, patch_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        return self.norm(self.encoder(x + pos))


class ImagingJEPA(nn.Module):
    """Modality-specific I-JEPA for 3D structural/functional brain MRI and radiological volumes.

    Predicts masked spatial target block representations in latent space from visible
    surrounding anatomical context patches (trained on cohorts such as OASIS and ABIDE).

    Args:
        in_channels: Input image channels (e.g., `1` for T1w MRI).
        patch_size: Cubic 3D patch edge length in voxels.
        embed_dim: Output dimension of the imaging representation (`z_i`).
        num_heads: Number of ViT attention heads.
        depth: Number of ViT Transformer blocks.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 8,
        embed_dim: int = 256,
        num_heads: int = 4,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patch_dim = in_channels * (patch_size**3)
        self.embed_dim = embed_dim

        self.context_encoder = _ViTPatchEncoder(
            patch_dim=self.patch_dim, embed_dim=embed_dim, num_heads=num_heads, depth=depth
        )
        self.target_encoder = clone_as_ema_target(self.context_encoder)
        self.predictor = LatentPredictor(embed_dim=embed_dim, predictor_dim=embed_dim // 2)

    def _to_patches(self, volume_or_patches: torch.Tensor) -> torch.Tensor:
        if volume_or_patches.ndim == 5:
            return extract_3d_patches(volume_or_patches, patch_size=self.patch_size)
        if volume_or_patches.ndim == 3:
            return volume_or_patches
        raise ValueError(
            f"Expected 5D volume (B, C, D, H, W) or 3D patches (B, N, P), got {tuple(volume_or_patches.shape)}."
        )

    def encode(self, volume_or_patches: torch.Tensor) -> torch.Tensor:
        """Encode a 3D MRI volume or patch sequence into scan-level latent vector `z_i`.

        Args:
            volume_or_patches: Either `(B, C, D, H, W)` volume or `(B, N, patch_dim)` patches.

        Returns:
            Pooled imaging latent `z_i` of shape `(batch, embed_dim)`.
        """
        patches = self._to_patches(volume_or_patches)
        tokens = self.context_encoder(patches)
        return tokens.mean(dim=1)

    def forward_jepa(
        self,
        volume_or_patches: torch.Tensor,
        mask_ratio: float = 0.30,
    ) -> JEPAForwardOutput:
        """Compute self-supervised spatial masked-patch JEPA loss on 3D medical scans.

        Args:
            volume_or_patches: `(B, C, D, H, W)` volume or `(B, N, patch_dim)` patch tokens.
            mask_ratio: Fraction of 3D spatial patches masked as prediction targets.

        Returns:
            `JEPAForwardOutput` with smooth-L1 latent prediction loss and pooled `z_i`.
        """
        patches = self._to_patches(volume_or_patches)
        bsz, num_patches, _ = patches.shape
        num_tgt = max(1, int(num_patches * mask_ratio))
        num_ctx = num_patches - num_tgt

        perm = torch.argsort(torch.rand(bsz, num_patches, device=patches.device), dim=1)
        ctx_idx = torch.sort(perm[:, :num_ctx], dim=1).values
        tgt_idx = torch.sort(perm[:, num_ctx:], dim=1).values

        with torch.no_grad():
            full_targets = self.target_encoder(patches)
            gt_targets = torch.gather(
                full_targets, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            )

        ctx_patches = torch.gather(
            patches, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, patches.shape[-1])
        )
        ctx_tokens = self.context_encoder(ctx_patches, patch_indices=ctx_idx)
        pred_targets = self.predictor(ctx_tokens, ctx_idx, tgt_idx)
        pooled = ctx_tokens.mean(dim=1)

        loss = F.smooth_l1_loss(pred_targets, gt_targets) + 0.05 * vicreg_variance_floor(pooled)
        return JEPAForwardOutput(
            loss=loss,
            predicted_targets=pred_targets,
            ground_truth_targets=gt_targets,
            pooled_embedding=pooled,
        )

    def step_ema(self, momentum: float = 0.996) -> None:
        """Update the stop-gradient EMA imaging target encoder."""
        update_ema_encoder(self.context_encoder, self.target_encoder, momentum=momentum)
