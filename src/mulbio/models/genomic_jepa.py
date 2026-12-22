"""Genomic JEPA model encoding variant windows and hierarchical variant sets."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.data.genomics import compress_variant_sets
from mulbio.models.base import (
    JEPAForwardOutput,
    LatentPredictor,
    clone_as_ema_target,
    update_ema_encoder,
    vicreg_variance_floor,
)


class _GenomicSetEncoder(nn.Module):
    """Internal Transformer trunk over compressed variant set blocks (or precomputed NTv3 tokens)."""

    def __init__(self, in_features: int = 4, embed_dim: int = 256, num_heads: int = 4, depth: int = 3) -> None:
        super().__init__()
        self.feature_proj = nn.Linear(in_features, embed_dim)
        self.coord_mlp = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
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

    def forward(self, block_centers: torch.Tensor, block_features: torch.Tensor) -> torch.Tensor:
        """Encode variant blocks into token embeddings `(batch, num_blocks, embed_dim)`."""
        scaled_coords = (block_centers.unsqueeze(-1) / 1e8).float()
        x = self.feature_proj(block_features) + self.coord_mlp(scaled_coords)
        return self.norm(self.encoder(x))


class GenomicJEPA(nn.Module):
    """Modality-specific JEPA for whole-genome variant windows and NTv3/set representations.

    Pretrained via masked latent block prediction on 1000 Genomes 30x GRCh38 profiles
    without requiring a nucleotide-level generative decoder.

    Args:
        embed_dim: Output dimension of the genomic representation (`z_g`).
        block_size: Number of variants aggregated into each set token.
        num_heads: Attention heads in the genomic context/target encoders.
        depth: Number of Transformer layers in the encoder trunk.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        block_size: int = 64,
        num_heads: int = 4,
        depth: int = 3,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.block_size = block_size

        self.context_encoder = _GenomicSetEncoder(
            in_features=4, embed_dim=embed_dim, num_heads=num_heads, depth=depth
        )
        self.target_encoder = clone_as_ema_target(self.context_encoder)
        self.predictor = LatentPredictor(embed_dim=embed_dim, predictor_dim=embed_dim // 2)

    def encode(self, positions: torch.Tensor, dosages: torch.Tensor) -> torch.Tensor:
        """Encode a batch of genomic variant windows into patient-level embeddings `z_g`.

        Args:
            positions: Base-pair coordinates of shape `(batch, seq_len)`.
            dosages: Alternate allele dosages (`0`, `1`, `2`) of shape `(batch, seq_len)`.

        Returns:
            Pooled genomic representation `z_g` of shape `(batch, embed_dim)`.
        """
        centers, feats = compress_variant_sets(positions, dosages, block_size=self.block_size)
        tokens = self.context_encoder(centers, feats)
        return tokens.mean(dim=1)

    def forward_jepa(
        self,
        positions: torch.Tensor,
        dosages: torch.Tensor,
        mask_ratio: float = 0.25,
    ) -> JEPAForwardOutput:
        """Run self-supervised masked latent prediction on genomic variant blocks.

        Args:
            positions: Base-pair coordinates `(batch, seq_len)`.
            dosages: Alternate allele dosages `(batch, seq_len)`.
            mask_ratio: Fraction of variant set blocks held out as prediction targets.

        Returns:
            `JEPAForwardOutput` containing the JEPA loss, predicted/target latents, and pooled `z_g`.
        """
        centers, feats = compress_variant_sets(positions, dosages, block_size=self.block_size)
        bsz, num_blocks, _ = feats.shape
        num_tgt = max(1, int(num_blocks * mask_ratio))
        num_ctx = num_blocks - num_tgt

        noise = torch.rand(bsz, num_blocks, device=dosages.device)
        perm = torch.argsort(noise, dim=1)
        ctx_idx = torch.sort(perm[:, :num_ctx], dim=1).values
        tgt_idx = torch.sort(perm[:, num_ctx:], dim=1).values

        with torch.no_grad():
            full_target_tokens = self.target_encoder(centers, feats)
            gt_targets = torch.gather(
                full_target_tokens, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            )

        ctx_centers = torch.gather(centers, 1, ctx_idx)
        ctx_feats = torch.gather(feats, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, feats.shape[-1]))
        ctx_tokens = self.context_encoder(ctx_centers, ctx_feats)

        pred_targets = self.predictor(ctx_tokens, ctx_idx, tgt_idx)
        pooled = ctx_tokens.mean(dim=1)

        pred_loss = F.smooth_l1_loss(pred_targets, gt_targets)
        var_loss = 0.05 * vicreg_variance_floor(pooled)
        return JEPAForwardOutput(
            loss=pred_loss + var_loss,
            predicted_targets=pred_targets,
            ground_truth_targets=gt_targets,
            pooled_embedding=pooled,
        )

    def step_ema(self, momentum: float = 0.996) -> None:
        """Update the stop-gradient target genomic encoder via exponential moving average."""
        update_ema_encoder(self.context_encoder, self.target_encoder, momentum=momentum)
