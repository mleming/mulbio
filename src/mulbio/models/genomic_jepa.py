"""
src/mulbio/models/genomic_jepa.py

Hierarchical 50 kb Window Set-Pooling `GenomicJEPA` with dual-view Set-BPE
dropout + NTv3 functional prior integration, plus backward-compatible 1D
`(positions, dosages)` support for synthetic smoke tests.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GenomicJEPAOutput:
    loss: torch.Tensor
    pooled_embedding: torch.Tensor
    pred_latents: torch.Tensor
    target_latents: torch.Tensor


class ContinuousGenomicPosEmbed(nn.Module):
    """Multi-scale Fourier positional encoding over linearized genomic coordinates."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        half = max(2, embed_dim // 2)
        # Span wavelengths from 1 window (50 kb) up to multi-chromosome scales (1e5 windows)
        freqs = torch.exp(torch.linspace(0.0, -math.log(100_000.0), steps=half))
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Linear(half * 2, embed_dim)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        angles = coords.float().unsqueeze(-1) * self.freqs
        sin_cos = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.proj(sin_cos)


class WindowSetPooler(nn.Module):
    """
    Embeds mixed haplotype macro-tokens (ID + additive NTv3 delta) and ID-free
    one-off/rare variants (pure NTv3 delta + dosage MLP), then pools each 50 kb
    window's active set `[B, W, M, D]` into `[B, W, D]` via masked attention pooling.
    """

    def __init__(self, vocab_size: int, ntv3_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.ntv3_dim = ntv3_dim
        self.id_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.ntv3_linear = nn.Linear(ntv3_dim, embed_dim, bias=False)
        self.rare_mlp = nn.Sequential(
            nn.Linear(ntv3_dim + 1, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.attn_gate = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        token_ids: torch.Tensor,      # [B, W, M]
        dosages: torch.Tensor,        # [B, W, M]
        ntv3_deltas: torch.Tensor,    # [B, W, M, K]
        is_ntv3_only: torch.Tensor,   # [B, W, M] bool
        token_mask: torch.Tensor,     # [B, W, M] bool
    ) -> torch.Tensor:
        clamped_ids = token_ids.clamp(0, self.vocab_size - 1)
        dos_exp = dosages.unsqueeze(-1)  # [B, W, M, 1]

        # Align ntv3 feature width cleanly if config K differs from saved tensor K
        if ntv3_deltas.shape[-1] < self.ntv3_dim:
            ntv3_in = F.pad(ntv3_deltas, (0, self.ntv3_dim - ntv3_deltas.shape[-1]))
        elif ntv3_deltas.shape[-1] > self.ntv3_dim:
            ntv3_in = ntv3_deltas[..., : self.ntv3_dim]
        else:
            ntv3_in = ntv3_deltas

        # Pathway A: Common / haplotype macro-tokens (learned ID + additive functional shift)
        h_id = dos_exp * (self.id_embed(clamped_ids) + self.ntv3_linear(ntv3_in))

        # Pathway B: Rare & stochastically demoted variants (pure NTv3 perturbation + dosage)
        rare_feat = torch.cat([dos_exp * ntv3_in, dos_exp], dim=-1)
        h_rare = self.rare_mlp(rare_feat)

        h = torch.where(is_ntv3_only.unsqueeze(-1), h_rare, h_id)
        h = h.masked_fill(~token_mask.unsqueeze(-1), 0.0)

        # Masked gated attention pooling over the M items in each window -> [B, W, D]
        logits = self.attn_gate(h).squeeze(-1)  # [B, W, M]
        has_any = token_mask.any(dim=-1, keepdim=True)  # [B, W, 1]
        safe_mask = torch.where(has_any, token_mask, torch.ones_like(token_mask))
        logits = logits.masked_fill(~safe_mask, -1e4)
        weights = torch.softmax(logits, dim=-1) * token_mask.float()

        pooled = torch.sum(h * weights.unsqueeze(-1), dim=2)  # [B, W, D]
        return self.out_norm(pooled)


class GenomicWindowBackbone(nn.Module):
    """Window Set-Pooler + Chromosomal Transformer Encoder."""

    def __init__(
        self,
        vocab_size: int,
        ntv3_dim: int,
        embed_dim: int,
        block_size: int,
        num_heads: int,
        depth: int,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.set_pooler = WindowSetPooler(vocab_size=vocab_size, ntv3_dim=ntv3_dim, embed_dim=embed_dim)
        self.pos_embed = ContinuousGenomicPosEmbed(embed_dim)
        # Legacy 1D `(positions, dosages)` stem for backward compatibility with SyntheticSmokeDataset
        self.legacy_dos_proj = nn.Linear(2, embed_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.final_norm = nn.LayerNorm(embed_dim)

    def encode_windows(
        self,
        window_coords: torch.Tensor,  # [B, W]
        token_ids: torch.Tensor,      # [B, W, M]
        dosages: torch.Tensor,        # [B, W, M]
        ntv3_deltas: torch.Tensor,    # [B, W, M, K]
        is_ntv3_only: torch.Tensor,   # [B, W, M]
        token_mask: torch.Tensor,     # [B, W, M]
        keep_indices: torch.Tensor | None = None,  # Optional [B, W_ctx] unmasked window indices
    ) -> torch.Tensor:
        z_win = self.set_pooler(token_ids, dosages, ntv3_deltas, is_ntv3_only, token_mask)
        z_win = z_win + self.pos_embed(window_coords)

        if keep_indices is not None:
            gather_idx = keep_indices.unsqueeze(-1).expand(-1, -1, z_win.shape[-1])
            z_win = torch.gather(z_win, dim=1, index=gather_idx)

        return self.final_norm(self.encoder(z_win))

    def encode_legacy_1d(self, positions: torch.Tensor, dosages: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Group flat `[B, L]` positions/dosages into `[B, L // block_size, D]` blocks."""
        b_sz, seq_len = dosages.shape
        blk = min(self.block_size, seq_len)
        trim = (seq_len // blk) * blk
        pos_b = positions[:, :trim].reshape(b_sz, -1, blk).float()
        dos_b = dosages[:, :trim].reshape(b_sz, -1, blk).float()

        blk_coord = pos_b.mean(dim=-1) / 50_000.0
        feat = torch.stack([dos_b.mean(dim=-1), dos_b.std(dim=-1, unbiased=False)], dim=-1)
        x = self.legacy_dos_proj(feat) + self.pos_embed(blk_coord)
        return self.final_norm(self.encoder(x)), blk_coord


class GenomicJEPA(nn.Module):
    """
    Dual-view 50 kb Window Set-Pooling GenomicJEPA:
      - Online Student encodes sparse context windows from an augmented/shattered view.
      - Predictor infers masked window latents conditioned on target `window_coords`.
      - EMA Teacher encodes all windows from an intact haplotype view (`stop_grad`).
    """

    def __init__(
        self,
        embed_dim: int = 256,
        block_size: int = 64,
        num_heads: int = 4,
        depth: int = 3,
        predictor_depth: int = 2,
        vocab_size: int = 65536,
        ntv3_dim: int = 64,
        var_reg_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.var_reg_weight = var_reg_weight

        self.online_encoder = GenomicWindowBackbone(
            vocab_size=vocab_size,
            ntv3_dim=ntv3_dim,
            embed_dim=embed_dim,
            block_size=block_size,
            num_heads=num_heads,
            depth=depth,
        )
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.mask_query_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pred_pos_embed = ContinuousGenomicPosEmbed(embed_dim)
        pred_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(pred_layer, num_layers=predictor_depth)
        self.pred_proj = nn.Linear(embed_dim, embed_dim)

    @torch.no_grad()
    def step_ema(self, momentum: float = 0.996) -> None:
        for p_online, p_target in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            p_target.data.mul_(momentum).add_(p_online.data, alpha=1.0 - momentum)

    def _sample_contiguous_window_split(
        self, batch_size: int, num_windows: int, mask_ratio: float, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample 2–3 contiguous chromosomal spans covering `mask_ratio` of the `W` windows."""
        n_mask = max(1, min(num_windows - 1, int(round(num_windows * mask_ratio))))
        n_keep = num_windows - n_mask

        keep_list: list[torch.Tensor] = []
        mask_list: list[torch.Tensor] = []
        n_spans = min(3, n_mask)
        span_len = max(1, n_mask // n_spans)

        for _ in range(batch_size):
            is_masked = torch.zeros((num_windows,), dtype=torch.bool, device=device)
            for _ in range(n_spans):
                if int(is_masked.sum().item()) >= n_mask:
                    break
                start = int(torch.randint(0, max(1, num_windows - span_len + 1), (1,), device=device).item())
                end = min(num_windows, start + span_len)
                is_masked[start:end] = True

            # Top up or trim to exact `n_mask` so batch tensors stack without padding
            cur = int(is_masked.sum().item())
            if cur < n_mask:
                unmasked_idx = torch.nonzero(~is_masked, as_tuple=False).squeeze(-1)
                perm = unmasked_idx[torch.randperm(unmasked_idx.numel(), device=device)[: (n_mask - cur)]]
                is_masked[perm] = True
            elif cur > n_mask:
                masked_idx = torch.nonzero(is_masked, as_tuple=False).squeeze(-1)
                drop = masked_idx[n_mask:]
                is_masked[drop] = False

            keep_list.append(torch.nonzero(~is_masked, as_tuple=False).squeeze(-1))
            mask_list.append(torch.nonzero(is_masked, as_tuple=False).squeeze(-1))

        return torch.stack(keep_list, dim=0)[:, :n_keep], torch.stack(mask_list, dim=0)[:, :n_mask]

    def _jepa_loss(
        self,
        pred_masked: torch.Tensor,    # [B, W_mask, D]
        target_masked: torch.Tensor,  # [B, W_mask, D]
        pooled_ctx: torch.Tensor,     # [B, D]
    ) -> torch.Tensor:
        pred_norm = F.normalize(pred_masked, dim=-1)
        tgt_norm = F.normalize(target_masked.detach(), dim=-1)
        pred_loss = F.smooth_l1_loss(pred_norm, tgt_norm, beta=0.05)

        # Batch variance floor (VICReg-style hinge) when B > 1 to prevent dimensional collapse
        if pooled_ctx.shape[0] > 1 and self.var_reg_weight > 0.0:
            std = torch.sqrt(pooled_ctx.var(dim=0, unbiased=False) + 1e-4)
            var_hinge = torch.mean(F.relu(1.0 - std))
            return pred_loss + self.var_reg_weight * var_hinge
        return pred_loss

    def forward_window_jepa(
        self,
        window_coords: torch.Tensor,       # [B, W]
        window_valid_mask: torch.Tensor,   # [B, W]
        student_token_ids: torch.Tensor,   # [B, W, M]
        student_dosages: torch.Tensor,     # [B, W, M]
        student_ntv3_deltas: torch.Tensor, # [B, W, M, K]
        student_is_ntv3_only: torch.Tensor,# [B, W, M]
        student_token_mask: torch.Tensor,  # [B, W, M]
        teacher_token_ids: torch.Tensor,   # [B, W, M]
        teacher_dosages: torch.Tensor,     # [B, W, M]
        teacher_ntv3_deltas: torch.Tensor, # [B, W, M, K]
        teacher_is_ntv3_only: torch.Tensor,# [B, W, M]
        teacher_token_mask: torch.Tensor,  # [B, W, M]
        mask_ratio: float = 0.35,
    ) -> GenomicJEPAOutput:
        b_sz, n_win = window_coords.shape
        keep_idx, mask_idx = self._sample_contiguous_window_split(
            b_sz, n_win, mask_ratio=mask_ratio, device=window_coords.device
        )

        # 1. Online Student encodes unmasked context windows from the augmented/shattered view
        z_ctx = self.online_encoder.encode_windows(
            window_coords=window_coords,
            token_ids=student_token_ids,
            dosages=student_dosages,
            ntv3_deltas=student_ntv3_deltas,
            is_ntv3_only=student_is_ntv3_only,
            token_mask=student_token_mask,
            keep_indices=keep_idx,
        )
        ctx_coords = torch.gather(window_coords, dim=1, index=keep_idx)
        tgt_coords = torch.gather(window_coords, dim=1, index=mask_idx)

        # 2. Predictor receives context latents + coordinate-stamped mask tokens for masked windows
        ctx_tokens = z_ctx + self.pred_pos_embed(ctx_coords)
        qry_tokens = self.mask_query_token.expand(b_sz, mask_idx.shape[1], -1) + self.pred_pos_embed(tgt_coords)
        joint = self.predictor(torch.cat([ctx_tokens, qry_tokens], dim=1))
        z_pred = self.pred_proj(joint[:, z_ctx.shape[1] :, :])

        # 3. EMA Teacher encodes all windows from the cleaner intact-haplotype view
        with torch.no_grad():
            z_teacher_all = self.target_encoder.encode_windows(
                window_coords=window_coords,
                token_ids=teacher_token_ids,
                dosages=teacher_dosages,
                ntv3_deltas=teacher_ntv3_deltas,
                is_ntv3_only=teacher_is_ntv3_only,
                token_mask=teacher_token_mask,
                keep_indices=None,
            )
            gather_t = mask_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            z_target = torch.gather(z_teacher_all, dim=1, index=gather_t)

        # Masked validity weighting so empty right-padded genomic windows don't skew loss
        valid_masked = torch.gather(window_valid_mask, dim=1, index=mask_idx).unsqueeze(-1)
        if bool(valid_masked.any()):
            z_pred_eff = torch.where(valid_masked, z_pred, z_target.detach())
        else:
            z_pred_eff = z_pred

        pooled = z_ctx.mean(dim=1)
        loss = self._jepa_loss(z_pred_eff, z_target, pooled)
        return GenomicJEPAOutput(
            loss=loss,
            pooled_embedding=pooled,
            pred_latents=z_pred,
            target_latents=z_target,
        )

    def forward_jepa(
        self,
        positions: torch.Tensor,
        dosages: torch.Tensor,
        mask_ratio: float = 0.25,
    ) -> GenomicJEPAOutput:
        """Backward-compatible 1D `(positions, dosages)` entry point for SyntheticSmokeDataset."""
        z_online_all, blk_coord = self.online_encoder.encode_legacy_1d(positions, dosages)
        b_sz, n_blk, _ = z_online_all.shape
        keep_idx, mask_idx = self._sample_contiguous_window_split(
            b_sz, n_blk, mask_ratio=mask_ratio, device=positions.device
        )

        gather_k = keep_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        z_ctx = torch.gather(z_online_all, dim=1, index=gather_k)
        ctx_coords = torch.gather(blk_coord, dim=1, index=keep_idx)
        tgt_coords = torch.gather(blk_coord, dim=1, index=mask_idx)

        ctx_tokens = z_ctx + self.pred_pos_embed(ctx_coords)
        qry_tokens = self.mask_query_token.expand(b_sz, mask_idx.shape[1], -1) + self.pred_pos_embed(tgt_coords)
        joint = self.predictor(torch.cat([ctx_tokens, qry_tokens], dim=1))
        z_pred = self.pred_proj(joint[:, z_ctx.shape[1] :, :])

        with torch.no_grad():
            z_t_all, _ = self.target_encoder.encode_legacy_1d(positions, dosages)
            gather_m = mask_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            z_target = torch.gather(z_t_all, dim=1, index=gather_m)

        pooled = z_ctx.mean(dim=1)
        loss = self._jepa_loss(z_pred, z_target, pooled)
        return GenomicJEPAOutput(loss=loss, pooled_embedding=pooled, pred_latents=z_pred, target_latents=z_target)