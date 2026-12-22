"""Longitudinal EHR JEPA model predicting future latent clinical states."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.models.base import (
    JEPAForwardOutput,
    LatentPredictor,
    clone_as_ema_target,
    update_ema_encoder,
    vicreg_variance_floor,
)


class _TemporalEHREncoder(nn.Module):
    """Continuous-time clinical event Transformer encoder."""

    def __init__(
        self,
        vocab_size: int = 4096,
        embed_dim: int = 256,
        num_heads: int = 4,
        depth: int = 3,
    ) -> None:
        super().__init__()
        self.code_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.value_proj = nn.Linear(1, embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.SiLU(),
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

    def forward(
        self,
        code_ids: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode clinical events into contextualized token representations `(B, L, D)`."""
        scaled_time = torch.log1p(timestamps.clamp(min=0.0)).unsqueeze(-1)
        x = (
            self.code_embed(code_ids)
            + self.value_proj(values.unsqueeze(-1))
            + self.time_mlp(scaled_time)
        )
        out = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.norm(out)


class EHRJEPA(nn.Module):
    """Modality-specific JEPA for longitudinal electronic health record (EHR) trajectories.

    Learns predictive representations of patient physiology across hospital and ICU stays
    (MIMIC-IV, eICU-CRD) by predicting future/masked clinical event embeddings in latent space.

    Args:
        vocab_size: Number of clinical concept IDs (labs, vitals, ICD diagnoses, medications).
        embed_dim: Output dimension of the EHR representation (`z_e`).
        num_heads: Attention heads in the temporal Transformer.
        depth: Number of Transformer layers.
    """

    def __init__(
        self,
        vocab_size: int = 4096,
        embed_dim: int = 256,
        num_heads: int = 4,
        depth: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.context_encoder = _TemporalEHREncoder(
            vocab_size=vocab_size, embed_dim=embed_dim, num_heads=num_heads, depth=depth
        )
        self.target_encoder = clone_as_ema_target(self.context_encoder)
        self.predictor = LatentPredictor(embed_dim=embed_dim, predictor_dim=embed_dim // 2)

    def encode(
        self,
        code_ids: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a batch of patient EHR sequences into trajectory-level embeddings `z_e`.

        Args:
            code_ids: Long tensor of clinical concept IDs `(batch, seq_len)`.
            values: Float tensor of standardized measurement values `(batch, seq_len)`.
            timestamps: Float tensor of hours since admission `(batch, seq_len)`.
            padding_mask: Optional boolean mask `(batch, seq_len)` (`True` = padded).

        Returns:
            Mask-aware mean-pooled EHR embedding `z_e` of shape `(batch, embed_dim)`.
        """
        tokens = self.context_encoder(code_ids, values, timestamps, padding_mask=padding_mask)
        if padding_mask is None:
            return tokens.mean(dim=1)
        valid = (~padding_mask).float().unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (tokens * valid).sum(dim=1) / denom

    def forward_jepa(
        self,
        code_ids: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        forecast_horizon_ratio: float = 0.25,
    ) -> JEPAForwardOutput:
        """Predict future horizon clinical latent states from earlier visit history.

        Args:
            code_ids: Concept IDs `(batch, seq_len)`.
            values: Standardized measurements `(batch, seq_len)`.
            timestamps: Elapsed hours `(batch, seq_len)`.
            forecast_horizon_ratio: Tail fraction of the timeline masked as future targets.

        Returns:
            `JEPAForwardOutput` with temporal latent forecasting loss and pooled `z_e`.
        """
        bsz, seq_len = code_ids.shape
        num_tgt = max(1, int(seq_len * forecast_horizon_ratio))
        num_ctx = seq_len - num_tgt

        ctx_idx = torch.arange(num_ctx, device=code_ids.device).unsqueeze(0).expand(bsz, -1)
        tgt_idx = torch.arange(num_ctx, seq_len, device=code_ids.device).unsqueeze(0).expand(bsz, -1)

        with torch.no_grad():
            full_targets = self.target_encoder(code_ids, values, timestamps)
            gt_targets = full_targets[:, num_ctx:, :]

        ctx_tokens = self.context_encoder(
            code_ids[:, :num_ctx],
            values[:, :num_ctx],
            timestamps[:, :num_ctx],
        )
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
        """Update the stop-gradient EMA EHR target encoder."""
        update_ema_encoder(self.context_encoder, self.target_encoder, momentum=momentum)
