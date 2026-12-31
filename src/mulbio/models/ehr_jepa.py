"""Longitudinal EHR JEPA model supporting multi-view visit invariance and temporal forecasting."""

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
from mulbio.models.good_views import GoodViewHead


def _ensure_at_least_one_valid(padding_mask: torch.Tensor) -> torch.Tensor:
    """Prevent all-True padding rows from producing NaNs in multi-head attention."""
    all_padded = padding_mask.all(dim=1)
    if not bool(all_padded.any()):
        return padding_mask
    safe = padding_mask.clone()
    safe[all_padded, 0] = False
    return safe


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
        # enable_nested_tensor=False: the nested-tensor fast path is incompatible with
        # norm_first=True, so PyTorch disables it anyway and warns. Saying so explicitly
        # keeps the behaviour identical and the output clean.
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        code_ids: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        token_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode clinical events into contextualized token representations `(B, L, D)`.

        `token_embeds` replaces the learned lookup table when a pretrained text
        trunk supplies contextual embeddings for the same ids. The value and time
        pathways are unchanged either way.
        """
        if padding_mask is not None:
            padding_mask = _ensure_at_least_one_valid(padding_mask)
        scaled_time = torch.log1p(timestamps.clamp(min=0.0)).unsqueeze(-1)
        base = self.code_embed(code_ids) if token_embeds is None else token_embeds
        x = base + self.value_proj(values.unsqueeze(-1)) + self.time_mlp(scaled_time)
        out = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.norm(out)


class EHRJEPA(nn.Module):
    """Modality-specific JEPA for longitudinal electronic health record (EHR) trajectories."""

    def __init__(
        self,
        vocab_size: int = 4096,
        embed_dim: int = 256,
        num_heads: int = 4,
        depth: int = 3,
        text_embedder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # Held here rather than inside context_encoder: `clone_as_ema_target` deep-copies
        # the encoder, which would duplicate a ~110M-param frozen trunk. One copy, shared
        # by both encoders, and the EMA clone covers only the trainable temporal stack.
        self.text_embedder = text_embedder

        self.context_encoder = _TemporalEHREncoder(
            vocab_size=vocab_size, embed_dim=embed_dim, num_heads=num_heads, depth=depth
        )
        self.target_encoder = clone_as_ema_target(self.context_encoder)
        self.predictor = LatentPredictor(
            embed_dim=embed_dim, predictor_dim=embed_dim // 2
        )
        self.good_view_head = GoodViewHead(embed_dim=embed_dim)

    def _embed_text(
        self, code_ids: torch.Tensor, padding_mask: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Contextual embeddings from the pretrained trunk, or None to use the lookup table."""
        if self.text_embedder is None:
            return None
        attn = None if padding_mask is None else (~padding_mask).long()
        return self.text_embedder(code_ids, attn)

    def encode(
        self,
        code_ids: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a batch of patient EHR sequences into mask-aware pooled embeddings `z_e`."""
        if padding_mask is None:
            padding_mask = code_ids == 0
        safe_mask = _ensure_at_least_one_valid(padding_mask)
        embeds = self._embed_text(code_ids, safe_mask)
        tokens = self.context_encoder(
            code_ids, values, timestamps, padding_mask=safe_mask, token_embeds=embeds
        )
        valid = (~safe_mask).float().unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (tokens * valid).sum(dim=1) / denom

    def _encode_trimmed_view(
        self,
        code_ids: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        trim_scale: tuple[float, float] = (0.50, 1.0),
        mask_ratio: float = 0.15,
        view_slot: int = 0,
    ) -> torch.Tensor:
        """Trim each sequence's non-pad events to a random contiguous span with light token dropout."""
        bsz, seq_len = code_ids.shape
        device = code_ids.device

        gen = (
            None
            if self.training
            else torch.Generator(device="cpu").manual_seed(2027 + view_slot * 991 + bsz)
        )

        out_codes = torch.zeros_like(code_ids)
        out_vals = torch.zeros_like(values)
        out_times = torch.zeros_like(timestamps)
        out_pad = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

        for b in range(bsz):
            valid_idx = (code_ids[b] != 0).nonzero(as_tuple=False).squeeze(-1)
            n_valid = int(valid_idx.numel())
            if n_valid == 0:
                out_codes[b, 0] = 1
                out_pad[b, 0] = False
                continue

            if gen is not None:
                frac = float(
                    torch.empty(())
                    .uniform_(trim_scale[0], trim_scale[1], generator=gen)
                    .item()
                )
            else:
                frac = float(
                    torch.empty((), device=device)
                    .uniform_(trim_scale[0], trim_scale[1])
                    .item()
                )

            span_len = max(1, min(n_valid, int(round(n_valid * frac))))
            max_start = n_valid - span_len
            if max_start > 0:
                start = int(
                    torch.randint(0, max_start + 1, (1,), generator=gen).item()
                    if gen is not None
                    else torch.randint(0, max_start + 1, (1,), device=device).item()
                )
            else:
                start = 0

            span_idx = valid_idx[start : start + span_len]
            keep_len = max(1, int(round(span_len * (1.0 - mask_ratio))))
            if keep_len < span_len:
                noise = (
                    torch.rand((span_len,), generator=gen).to(device)
                    if gen is not None
                    else torch.rand((span_len,), device=device)
                )
                sub = torch.sort(torch.argsort(noise)[:keep_len]).values
                kept_idx = span_idx[sub]
            else:
                kept_idx = span_idx

            k = int(kept_idx.numel())
            out_codes[b, :k] = code_ids[b, kept_idx]
            out_vals[b, :k] = values[b, kept_idx]
            t_sel = timestamps[b, kept_idx]
            out_times[b, :k] = (t_sel - t_sel[0]).clamp(min=0.0)
            out_pad[b, :k] = False

        max_k = max(1, int((~out_pad).sum(dim=1).max().item()))
        return self.encode(
            out_codes[:, :max_k],
            out_vals[:, :max_k],
            out_times[:, :max_k],
            padding_mask=out_pad[:, :max_k],
        )

    def forward_views(
        self,
        code_ids_1: torch.Tensor,
        values_1: torch.Tensor,
        timestamps_1: torch.Tensor,
        code_ids_2: torch.Tensor,
        values_2: torch.Tensor,
        timestamps_2: torch.Tensor,
        trim_scale: tuple[float, float] = (0.50, 1.0),
        mask_ratio: float = 0.15,
    ) -> JEPAForwardOutput:
        """Train on two co-occurring EHR/note views with contiguous span trimming and light masking."""
        z1 = self._encode_trimmed_view(
            code_ids_1,
            values_1,
            timestamps_1,
            trim_scale=trim_scale,
            mask_ratio=mask_ratio,
            view_slot=0,
        )
        z2 = self._encode_trimmed_view(
            code_ids_2,
            values_2,
            timestamps_2,
            trim_scale=trim_scale,
            mask_ratio=mask_ratio,
            view_slot=1,
        )
        loss, proj1, proj2 = self.good_view_head(z1, z2)
        pooled = 0.5 * (z1 + z2)
        return JEPAForwardOutput(
            loss=loss,
            predicted_targets=proj1,
            ground_truth_targets=proj2.detach(),
            pooled_embedding=pooled,
        )

    def forward_jepa(
        self,
        code_ids: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        forecast_horizon_ratio: float = 0.25,
    ) -> JEPAForwardOutput:
        """Predict future horizon clinical latent states from non-padded earlier visit history."""
        bsz, seq_len = code_ids.shape
        device = code_ids.device

        pad_mask = code_ids == 0
        valid_counts = (~pad_mask).sum(dim=1)
        max_valid = max(2, min(seq_len, int(valid_counts.max().item())))

        codes = code_ids[:, :max_valid]
        vals = values[:, :max_valid]
        times = timestamps[:, :max_valid]
        full_pad = _ensure_at_least_one_valid(pad_mask[:, :max_valid])

        eff_lens = valid_counts.clamp(min=2, max=max_valid)
        tgt_lens = (eff_lens.float() * forecast_horizon_ratio).long().clamp(min=1)
        tgt_lens = torch.minimum(tgt_lens, eff_lens - 1)
        split_pos = eff_lens - tgt_lens

        max_ctx = int(split_pos.max().item())
        max_tgt = int(tgt_lens.max().item())

        pos_ctx = torch.arange(max_ctx, device=device).unsqueeze(0)
        ctx_pad = _ensure_at_least_one_valid(
            full_pad[:, :max_ctx] | (pos_ctx >= split_pos.unsqueeze(1))
        )
        ctx_idx = pos_ctx.expand(bsz, -1)

        tgt_offsets = torch.arange(max_tgt, device=device).unsqueeze(0)
        tgt_idx = (split_pos.unsqueeze(1) + tgt_offsets).clamp(max=max_valid - 1)
        tgt_valid = (tgt_offsets < tgt_lens.unsqueeze(1)).float().unsqueeze(-1)

        # Embed the full span once; the context view is a prefix slice of it, so the
        # frozen trunk runs a single time per batch rather than once per view.
        full_embeds = self._embed_text(codes, full_pad)
        ctx_embeds = None if full_embeds is None else full_embeds[:, :max_ctx]

        with torch.no_grad():
            full_targets = self.target_encoder(
                codes, vals, times, padding_mask=full_pad, token_embeds=full_embeds
            )
            gt_targets = torch.gather(
                full_targets, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            )

        ctx_tokens = self.context_encoder(
            codes[:, :max_ctx],
            vals[:, :max_ctx],
            times[:, :max_ctx],
            padding_mask=ctx_pad,
            token_embeds=ctx_embeds,
        )
        pred_targets = self.predictor(ctx_tokens, ctx_idx, tgt_idx)

        ctx_valid = (~ctx_pad).float().unsqueeze(-1)
        pooled = (ctx_tokens * ctx_valid).sum(dim=1) / ctx_valid.sum(dim=1).clamp(
            min=1.0
        )

        elem_err = F.smooth_l1_loss(pred_targets, gt_targets, reduction="none").mean(
            dim=-1, keepdim=True
        )
        recon_loss = (elem_err * tgt_valid).sum() / tgt_valid.sum().clamp(min=1.0)
        loss = recon_loss + 0.05 * vicreg_variance_floor(pooled)

        return JEPAForwardOutput(
            loss=loss,
            predicted_targets=pred_targets,
            ground_truth_targets=gt_targets,
            pooled_embedding=pooled,
        )

    def step_ema(self, momentum: float = 0.996) -> None:
        """Update the stop-gradient EMA EHR target encoder."""
        update_ema_encoder(self.context_encoder, self.target_encoder, momentum=momentum)
