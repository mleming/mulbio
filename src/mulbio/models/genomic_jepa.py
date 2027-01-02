"""Hierarchical Set-Token Genomic JEPA over 50 kb Variant-BPE and NTv3 window sets."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.dims import DEFAULT_LATENT_DIM
from mulbio.models.base import (
    JEPAForwardOutput,
    clone_as_ema_target,
    linear_at,
    update_ema_encoder,
    vicreg_variance_floor,
)

try:
    from mulbio.models.good_views import GoodViewHead
except ImportError:
    GoodViewHead = None  # type: ignore[assignment,misc]


# Discrete intra-window set-token type codes
SET_TYPE_PAD = 0
SET_TYPE_MACRO_ID = 1
SET_TYPE_HYBRID_ID_NTV3 = 2
SET_TYPE_RARE_NTV3 = 3
SET_TYPE_REF_EMPTY = 4
NUM_SET_TOKEN_TYPES = 5

# Discrete zygosity / dosage set-state codes
ZYG_PAD_OR_REF = 0
ZYG_HET = 1
ZYG_HOM_ALT = 2
NUM_ZYGOSITY_STATES = 3


class _FallbackGoodViewHead(nn.Module):
    """Self-contained projector + VICReg variance/covariance head if `good_views.py` is absent."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        hidden = embed_dim * 2
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(
        self, z1: torch.Tensor, z2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p1 = self.projector(z1).float()
        p2 = self.projector(z2).float()
        sim = F.mse_loss(p1, p2)
        if p1.shape[0] < 2:
            return sim, p1, p2

        def _vc(p: torch.Tensor) -> torch.Tensor:
            pc = p - p.mean(dim=0, keepdim=True)
            std = torch.sqrt(pc.var(dim=0, unbiased=False) + 1e-4)
            var_l = F.relu(1.0 - std).mean()
            cov = (pc.T @ pc) / float(max(pc.shape[0] - 1, 1))
            off = cov - torch.diag(torch.diag(cov))
            cov_l = off.pow(2).sum() / float(pc.shape[1])
            return var_l + 0.04 * cov_l

        return sim + 0.5 * (_vc(p1) + _vc(p2)), p1, p2


class _LocusCoordEmbedder(nn.Module):
    """Multi-scale physical locus embedder supporting `[B, W]` or `[B, W, 2..3]` coordinates."""

    _freqs: torch.Tensor

    def __init__(
        self, embed_dim: int, num_bands: int = 16, max_chroms: int = 32
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.max_chroms = max_chroms
        # Log-spaced frequencies spanning ~50 kb window resolution up to ~250 Mb chromosome scale
        freqs = torch.exp(torch.linspace(math.log(1e-8), math.log(1e-2), num_bands))
        self.register_buffer("_freqs", freqs, persistent=False)
        self.chrom_embed = nn.Embedding(max_chroms, embed_dim)
        self.coord_mlp = nn.Sequential(
            nn.Linear(num_bands * 2, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def _fourier(self, pos: torch.Tensor) -> torch.Tensor:
        # Compute sinusoidal features in fp32 so base-pair coordinates never overflow fp16
        angles = pos.float().unsqueeze(-1) * self._freqs.view(1, 1, -1)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, window_coords: torch.Tensor) -> torch.Tensor:
        target_dtype = linear_at(self.coord_mlp, 0).weight.dtype
        if window_coords.ndim == 2:
            feats = self._fourier(window_coords).to(target_dtype)
            return self.coord_mlp(feats)

        if window_coords.ndim == 3 and window_coords.shape[-1] >= 2:
            chrom_ids = window_coords[..., 0].long().clamp(0, self.max_chroms - 1)
            if window_coords.shape[-1] >= 3:
                pos_mid = 0.5 * (
                    window_coords[..., 1].float() + window_coords[..., 2].float()
                )
            else:
                pos_mid = window_coords[..., 1].float()
            feats = self._fourier(pos_mid).to(target_dtype)
            return self.chrom_embed(chrom_ids) + self.coord_mlp(feats)

        raise ValueError(
            f"Expected `window_coords` with shape (B, W) or (B, W, 2..3), got {tuple(window_coords.shape)}."
        )


class TypedSetTokenEmbedder(nn.Module):
    """Embeds heterogeneous intra-window genomic set elements into a unified latent space.

    Learned set-token components:
      1. Discrete Variant-BPE / LD haplotype set tokens (`token_embed`)
      2. Gated hybrid fusion between learned haplotype IDs and NTv3 functional deltas
      3. ID-free rare/shattered variant prototype (`rare_set_token`) + NTv3 delta stream
      4. Wildtype reference window prototype (`ref_set_token`) for empty valid windows
      5. Learned set-token type (`set_type_embed`) and zygosity state (`zygosity_embed`) tables
    """

    def __init__(self, vocab_size: int, ntv3_dim: int, embed_dim: int) -> None:
        """Build the two-stream element embedder.

        Args:
            vocab_size: Size of the learned grammar-token table. A variant seen
                often enough across the cohort earns an id here; id 0 is padding.
            ntv3_dim: Width of the per-variant functional vector. This is the
                only channel through which a variant with no learned id carries
                identity, so a zero vector makes all such variants
                indistinguishable.
            embed_dim: Output width per set element.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.ntv3_dim = ntv3_dim
        self.embed_dim = embed_dim

        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.set_type_embed = nn.Embedding(
            NUM_SET_TOKEN_TYPES, embed_dim, padding_idx=SET_TYPE_PAD
        )
        self.zygosity_embed = nn.Embedding(
            NUM_ZYGOSITY_STATES, embed_dim, padding_idx=ZYG_PAD_OR_REF
        )

        self.rare_set_token = nn.Parameter(torch.randn(1, 1, 1, embed_dim) * 0.02)
        self.ref_set_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        self.ntv3_proj = nn.Sequential(
            nn.LayerNorm(ntv3_dim),
            nn.Linear(ntv3_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.ntv3_gate = nn.Linear(embed_dim * 2, embed_dim)
        self.dosage_mlp = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def _align_ntv3_dim(self, ntv3_deltas: torch.Tensor) -> torch.Tensor:
        k = ntv3_deltas.shape[-1]
        if k == self.ntv3_dim:
            return ntv3_deltas.float()
        if k > self.ntv3_dim:
            return ntv3_deltas[..., : self.ntv3_dim].float()
        return F.pad(ntv3_deltas.float(), (0, self.ntv3_dim - k))

    def forward(
        self,
        token_ids: torch.Tensor,
        dosages: torch.Tensor,
        ntv3_deltas: torch.Tensor,
        is_ntv3_only: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(element_embeddings [B, W, M, D], safe_token_mask [B, W, M])`.

        Routes each variant down one of three paths, which is the core of the
        two-stream design:

        - a variant with a learned grammar id and no functional vector uses the
          id embedding alone (type `SET_TYPE_MACRO_ID`);
        - a variant with both is a gated sum of the two (type hybrid), the gate
          being learned per element;
        - a variant with no usable id falls back to a single shared `rare` token
          plus its functional vector (type rare/shattered). That vector is the
          only thing distinguishing one such variant from another, so a zeroed
          `ntv3_deltas` collapses them all onto the same point.

        Ids on rare and padded slots are zeroed and clamped before the embedding
        lookup, so an id past `vocab_size` cannot index out of range here -- it
        is silently treated as absent rather than raising.

        Args:
            token_ids: Learned grammar ids `(B, W, M)`, long. 0 means the variant
                has no learned id and belongs to the functional-vector stream.
            dosages: Allele dosages `(B, W, M)`, float.
            ntv3_deltas: Per-variant functional vectors `(B, W, M, ntv3_dim)`,
                float. A vector is treated as present when its largest absolute
                component exceeds 1e-6, so exact zeros read as absent.
            is_ntv3_only: Bool `(B, W, M)`, True to force a variant onto the
                functional stream even if it carries an id.
            token_mask: Bool `(B, W, M)`, True at real variants; False is padding.

        Returns:
            A tuple of element embeddings `(B, W, M, embed_dim)` and
            `safe_token_mask` `(B, W, M)`. The mask is the input mask with at
            least one position kept valid per window, because a window that is
            entirely padding makes attention over it undefined.
        """
        active = token_mask.bool()
        ntv3_only = is_ntv3_only.bool() & active
        has_valid_id = active & (~ntv3_only) & (token_ids > 0)
        rare_or_shattered = active & (~has_valid_id)

        # Zero out IDs on rare/padded slots before lookup to prevent out-of-range indexing
        safe_ids = torch.where(
            has_valid_id,
            token_ids.long(),
            torch.zeros_like(token_ids, dtype=torch.long),
        )
        safe_ids = safe_ids.clamp(min=0, max=max(1, self.vocab_size - 1))
        e_id = self.token_embed(safe_ids)

        aligned_deltas = self._align_ntv3_dim(ntv3_deltas).to(e_id.dtype)
        has_ntv3 = aligned_deltas.abs().amax(dim=-1) > 1e-6
        e_ntv3 = self.ntv3_proj(aligned_deltas)

        # Hybrid gate when both learned haplotype ID and NTv3 delta are present
        gate = torch.sigmoid(self.ntv3_gate(torch.cat([e_id, e_ntv3], dim=-1)))
        e_core = torch.where(
            rare_or_shattered.unsqueeze(-1),
            self.rare_set_token.to(e_id.dtype) + e_ntv3,
            e_id
            + torch.where(
                has_ntv3.unsqueeze(-1), gate * e_ntv3, torch.zeros_like(e_ntv3)
            ),
        )

        # Assign learned set-token type codes (1=macro ID, 2=hybrid ID+NTv3, 3=rare/shattered NTv3)
        type_ids = torch.zeros_like(safe_ids)
        type_ids = torch.where(
            has_valid_id & (~has_ntv3),
            torch.full_like(type_ids, SET_TYPE_MACRO_ID),
            type_ids,
        )
        type_ids = torch.where(
            has_valid_id & has_ntv3,
            torch.full_like(type_ids, SET_TYPE_HYBRID_ID_NTV3),
            type_ids,
        )
        type_ids = torch.where(
            rare_or_shattered, torch.full_like(type_ids, SET_TYPE_RARE_NTV3), type_ids
        )

        # Assign zygosity set-state codes (1=het, 2=hom-alt) + continuous dosage modulation
        dos = torch.where(
            active,
            dosages.float().clamp(min=0.0),
            torch.zeros_like(dosages, dtype=torch.float32),
        )
        zyg_ids = torch.zeros_like(safe_ids)
        zyg_ids = torch.where(
            active & (dos > 0.25) & (dos < 1.5),
            torch.full_like(zyg_ids, ZYG_HET),
            zyg_ids,
        )
        zyg_ids = torch.where(
            active & (dos >= 1.5), torch.full_like(zyg_ids, ZYG_HOM_ALT), zyg_ids
        )

        elem = (
            e_core
            + self.set_type_embed(type_ids)
            + self.zygosity_embed(zyg_ids)
            + self.dosage_mlp(dos.to(e_id.dtype).unsqueeze(-1))
        )
        elem = elem * active.unsqueeze(-1).to(elem.dtype)

        # Inject learned wildtype/reference set token at slot 0 whenever a window has 0 active variants
        empty_win = ~active.any(dim=-1)  # [B, W]
        safe_mask = active.clone()
        if bool(empty_win.any()):
            ref_type = torch.full(
                (), SET_TYPE_REF_EMPTY, dtype=torch.long, device=elem.device
            )
            ref_vec = (
                (self.ref_set_token.to(elem.dtype) + self.set_type_embed(ref_type))
                .squeeze(0)
                .squeeze(0)
            )
            elem_slot0 = torch.where(empty_win.unsqueeze(-1), ref_vec, elem[:, :, 0, :])
            elem = elem.clone()
            elem[:, :, 0, :] = elem_slot0
            safe_mask[:, :, 0] = safe_mask[:, :, 0] | empty_win

        return self.norm(elem), safe_mask


class WindowSetPooler(nn.Module):
    """Permutation-invariant intra-window Set Attention + Multi-Query PMA set pooling."""

    def __init__(
        self, embed_dim: int, num_heads: int = 4, num_set_queries: int = 4
    ) -> None:
        """Build the permutation-invariant window pooler.

        Args:
            embed_dim: Width of the element tokens and of the pooled output.
            num_heads: Attention heads. Must divide `embed_dim`.
            num_set_queries: Learned pooling queries per window. Each attends
                over the window independently, so this is how many distinct
                summaries a window can express; 1 collapses it to a single
                aspect.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_set_queries = num_set_queries

        # Permutation-equivariant intra-set interaction block (no positional bias inside unordered sets)
        self.sab_norm1 = nn.LayerNorm(embed_dim)
        self.sab_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=0.1, batch_first=True
        )
        self.sab_norm2 = nn.LayerNorm(embed_dim)
        self.sab_ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

        # Learned multi-aspect set-query tokens (Pooling by Multihead Attention)
        self.window_set_queries = nn.Parameter(
            torch.randn(1, num_set_queries, embed_dim) * 0.02
        )
        self.pma_norm_q = nn.LayerNorm(embed_dim)
        self.pma_norm_kv = nn.LayerNorm(embed_dim)
        self.pma_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=0.1, batch_first=True
        )
        self.query_fuse = nn.Sequential(
            nn.LayerNorm(num_set_queries * embed_dim),
            nn.Linear(num_set_queries * embed_dim, embed_dim),
        )

    def forward(
        self, elem_tokens: torch.Tensor, safe_token_mask: torch.Tensor
    ) -> torch.Tensor:
        """Pool `[B, W, M, D]` unordered set tokens into `[B, W, D]` window representations.

        Set attention followed by multi-query pooling, so the result does not
        depend on the order variants happen to appear in within a window -- which
        matters because a window is a set of co-located variants, not a sequence.

        Args:
            elem_tokens: Element embeddings `(B, W, M, embed_dim)`, as returned by
                `TypedSetTokenEmbedder`.
            safe_token_mask: Bool `(B, W, M)`, True at real variants. Pass the
                mask returned alongside the embeddings rather than the raw input
                mask: an all-padding window would otherwise mask every key and
                produce NaNs out of the attention.

        Returns:
            Window representations `(B, W, embed_dim)`.
        """
        bsz, num_win, max_tok, dim = elem_tokens.shape
        flat_x = elem_tokens.reshape(bsz * num_win, max_tok, dim)
        flat_pad = ~safe_token_mask.reshape(bsz * num_win, max_tok)

        h = self.sab_norm1(flat_x)
        sab_out, _ = self.sab_attn(
            h, h, h, key_padding_mask=flat_pad, need_weights=False
        )
        flat_x = flat_x + sab_out
        flat_x = flat_x + self.sab_ffn(self.sab_norm2(flat_x))

        kv = self.pma_norm_kv(flat_x)
        q = self.pma_norm_q(self.window_set_queries).expand(bsz * num_win, -1, -1)
        pooled_q, _ = self.pma_attn(
            q, kv, kv, key_padding_mask=flat_pad, need_weights=False
        )

        fused = self.query_fuse(
            pooled_q.reshape(bsz * num_win, self.num_set_queries * dim)
        )
        return fused.reshape(bsz, num_win, dim)


class _GenomicSetEncoder(nn.Module):
    """Full hierarchical genomic encoder with learned window & global set-summary tokens."""

    def __init__(
        self,
        vocab_size: int = 65536,
        ntv3_dim: int = 64,
        embed_dim: int = DEFAULT_LATENT_DIM,
        num_heads: int = 4,
        depth: int = 4,
        num_window_set_queries: int = 4,
        num_global_set_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_global_set_tokens = num_global_set_tokens

        self.coord_embedder = _LocusCoordEmbedder(embed_dim=embed_dim)
        self.token_embedder = TypedSetTokenEmbedder(
            vocab_size=vocab_size, ntv3_dim=ntv3_dim, embed_dim=embed_dim
        )
        self.window_pooler = WindowSetPooler(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_set_queries=num_window_set_queries,
        )

        # Learned genome-wide set-summary register tokens prepended across active windows
        self.global_set_tokens = nn.Parameter(
            torch.randn(1, num_global_set_tokens, embed_dim) * 0.02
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
        self.trunk = nn.TransformerEncoder(
            layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.global_pool_proj = nn.Sequential(
            nn.LayerNorm(num_global_set_tokens * embed_dim),
            nn.Linear(num_global_set_tokens * embed_dim, embed_dim),
        )

    def pool_windows(
        self,
        window_coords: torch.Tensor,
        window_valid_mask: torch.Tensor,
        token_ids: torch.Tensor,
        dosages: torch.Tensor,
        ntv3_deltas: torch.Tensor,
        is_ntv3_only: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(window_set_latents [B, W, D], coord_emb [B, W, D])` prior to cross-locus attention."""
        elem, safe_mask = self.token_embedder(
            token_ids=token_ids,
            dosages=dosages,
            ntv3_deltas=ntv3_deltas,
            is_ntv3_only=is_ntv3_only,
            token_mask=token_mask,
        )
        win_latents = self.window_pooler(elem, safe_mask)
        coord_emb = self.coord_embedder(window_coords)
        valid_f = window_valid_mask.bool().unsqueeze(-1).to(win_latents.dtype)
        return (win_latents + coord_emb) * valid_f, coord_emb

    def encode_from_window_latents(
        self,
        win_latents: torch.Tensor,
        win_valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run cross-locus Transformer over `(global_set_tokens + win_latents)`."""
        bsz = win_latents.shape[0]
        g_tok = self.global_set_tokens.expand(bsz, -1, -1).to(win_latents.dtype)
        seq = torch.cat([g_tok, win_latents], dim=1)

        g_pad = torch.zeros(
            (bsz, self.num_global_set_tokens),
            dtype=torch.bool,
            device=win_latents.device,
        )
        seq_pad = torch.cat([g_pad, ~win_valid_mask.bool()], dim=1)

        out = self.norm(self.trunk(seq, src_key_padding_mask=seq_pad))
        global_out = out[:, : self.num_global_set_tokens, :]
        window_out = out[:, self.num_global_set_tokens :, :]
        pooled = self.global_pool_proj(
            global_out.reshape(bsz, self.num_global_set_tokens * self.embed_dim)
        )
        return pooled, global_out, window_out

    def forward(
        self,
        window_coords: torch.Tensor,
        window_valid_mask: torch.Tensor,
        token_ids: torch.Tensor,
        dosages: torch.Tensor,
        ntv3_deltas: torch.Tensor,
        is_ntv3_only: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        win_latents, coord_emb = self.pool_windows(
            window_coords=window_coords,
            window_valid_mask=window_valid_mask,
            token_ids=token_ids,
            dosages=dosages,
            ntv3_deltas=ntv3_deltas,
            is_ntv3_only=is_ntv3_only,
            token_mask=token_mask,
        )
        pooled, global_out, window_out = self.encode_from_window_latents(
            win_latents, window_valid_mask
        )
        return pooled, global_out, window_out, coord_emb


class _GenomicSetPredictor(nn.Module):
    """Narrow `predictor_depth`-layer latent predictor conditioned on target locus coordinates."""

    def __init__(self, embed_dim: int, num_heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        pred_dim = max(num_heads, ((embed_dim // 2) // num_heads) * num_heads)
        self.in_proj = nn.Linear(embed_dim, pred_dim)
        self.coord_proj = nn.Linear(embed_dim, pred_dim)
        self.mask_window_token = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=pred_dim,
            nhead=num_heads,
            dim_feedforward=pred_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # enable_nested_tensor=False: the nested-tensor fast path is incompatible with
        # norm_first=True, so PyTorch disables it anyway and warns. Saying so explicitly
        # keeps the behaviour identical and the output clean.
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=max(1, depth), enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, embed_dim)

    def forward(
        self,
        ctx_global_tokens: torch.Tensor,
        ctx_window_tokens: torch.Tensor,
        ctx_valid_mask: torch.Tensor,
        tgt_coord_emb: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_global, _ = ctx_global_tokens.shape
        n_tgt = tgt_coord_emb.shape[1]

        ctx_seq = self.in_proj(torch.cat([ctx_global_tokens, ctx_window_tokens], dim=1))
        tgt_queries = self.mask_window_token.to(ctx_seq.dtype) + self.coord_proj(
            tgt_coord_emb
        )
        full_seq = torch.cat([ctx_seq, tgt_queries], dim=1)

        g_pad = torch.zeros((bsz, n_global), dtype=torch.bool, device=ctx_seq.device)
        t_pad = torch.zeros((bsz, n_tgt), dtype=torch.bool, device=ctx_seq.device)
        pad_mask = torch.cat([g_pad, ~ctx_valid_mask.bool(), t_pad], dim=1)

        out = self.norm(self.blocks(full_seq, src_key_padding_mask=pad_mask))
        return self.out_proj(out[:, -n_tgt:, :])


class GenomicJEPA(nn.Module):
    """Hierarchical Set-Token JEPA for whole-genome variant sets and NTv3 functional deltas.

    Combines three pretraining signals over learned set tokens:
      1. Cross-locus masked 50 kb window-set prediction against an EMA haplotype teacher
      2. Same-locus cross-granularity set-decomposition alignment (shattered/NTv3 student sets
         matched to intact Variant-BPE macro-haplotype teacher sets)
      3. Chromosomal span-trimmed good-view invariance with second-order variance/covariance
         anti-collapse on the global genome set summary
    """

    def __init__(
        self,
        embed_dim: int = DEFAULT_LATENT_DIM,
        block_size: int = 64,
        num_heads: int = 4,
        depth: int = 4,
        predictor_depth: int = 2,
        vocab_size: int = 65536,
        ntv3_dim: int = 64,
        num_window_set_queries: int = 4,
        num_global_set_tokens: int = 4,
        decomp_weight: float = 0.5,
        good_view_weight: float = 0.5,
    ) -> None:
        """Build the hierarchical set-token genomic trunk.

        Args:
            embed_dim: Latent width, shared with the other trunks so the common
                patient latent space is defined.
            block_size: Maximum variants retained per genomic window. Denser
                windows are truncated, so this bounds how much of a dense locus
                survives.
            num_heads: Attention heads per layer. Must divide `embed_dim`.
            depth: Transformer layers in the across-window trunk.
            predictor_depth: Layers in the latent predictor used by the masked
                objectives.
            vocab_size: Size of the learned grammar-token table. Variants without
                an id fall back to the functional-vector stream rather than being
                hashed into this table.
            ntv3_dim: Width of the per-variant functional vector
                (`ntv3_deltas`). This carries identity for variants with no
                learned token, so passing zeros collapses every such variant onto
                one representation -- measured at a maximum pairwise distance of
                0.0 across four distinct rare variants.
            num_window_set_queries: Pooling queries per window.
            num_global_set_tokens: Learned set tokens summarising the whole
                genome across windows.
            decomp_weight: Weight on the set-decomposition alignment term, which
                ties the two streams to a common space.
            good_view_weight: Weight on the multi-view agreement term.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.block_size = block_size
        self.num_heads = num_heads
        self.depth = depth
        self.predictor_depth = predictor_depth
        self.vocab_size = vocab_size
        self.ntv3_dim = ntv3_dim
        self.decomp_weight = decomp_weight
        self.good_view_weight = good_view_weight

        self.context_encoder = _GenomicSetEncoder(
            vocab_size=vocab_size,
            ntv3_dim=ntv3_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            num_window_set_queries=num_window_set_queries,
            num_global_set_tokens=num_global_set_tokens,
        )
        self.target_encoder = clone_as_ema_target(self.context_encoder)
        self.predictor = _GenomicSetPredictor(
            embed_dim=embed_dim, num_heads=num_heads, depth=predictor_depth
        )
        head_cls = GoodViewHead if GoodViewHead is not None else _FallbackGoodViewHead
        self.good_view_head = head_cls(embed_dim=embed_dim)

    def _flat_to_window_sets(
        self,
        positions: torch.Tensor,
        dosages: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Convert legacy flat `(positions [B, L], dosages [B, L])` into window-set tensors."""
        if positions.ndim == 1:
            positions = positions.unsqueeze(0)
            dosages = dosages.unsqueeze(0)
        if positions.shape[-1] < 2:
            positions = F.pad(positions, (0, 2 - positions.shape[-1]))
            dosages = F.pad(dosages, (0, 2 - dosages.shape[-1]))

        bsz, seq_len = positions.shape
        eff_block = (
            self.block_size
            if seq_len >= self.block_size * 2
            else max(1, seq_len // max(2, min(4, seq_len)))
        )
        num_win = math.ceil(seq_len / eff_block)
        pad_len = num_win * eff_block - seq_len

        pos_pad = F.pad(positions, (0, pad_len), value=0)
        dos_pad = F.pad(dosages.float(), (0, pad_len), value=0.0)
        valid_slots = (
            torch.arange(num_win * eff_block, device=positions.device).unsqueeze(0)
            < seq_len
        )

        pos_w = pos_pad.view(bsz, num_win, eff_block)
        dos_w = dos_pad.view(bsz, num_win, eff_block)
        slot_m = valid_slots.expand(bsz, -1).view(bsz, num_win, eff_block)

        window_valid = slot_m.any(dim=-1)
        window_coords = pos_w[:, :, 0].float()
        token_mask = slot_m & (dos_w > 0.0)

        hashed_ids = (pos_w.long().abs() % max(1, self.vocab_size - 1)) + 1
        token_ids = torch.where(token_mask, hashed_ids, torch.zeros_like(hashed_ids))
        ntv3_deltas = dos_w.new_zeros((bsz, num_win, eff_block, self.ntv3_dim))
        is_ntv3_only = torch.zeros_like(token_mask)

        return {
            "window_coords": window_coords,
            "window_valid_mask": window_valid,
            "token_ids": token_ids,
            "dosages": dos_w,
            "ntv3_deltas": ntv3_deltas,
            "is_ntv3_only": is_ntv3_only,
            "token_mask": token_mask,
        }

    def _partition_valid_windows(
        self,
        window_valid_mask: torch.Tensor,
        mask_ratio: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized split of active windows into `(ctx_idx, ctx_valid, tgt_idx, tgt_valid)`."""
        bsz, num_win = window_valid_mask.shape
        device = window_valid_mask.device
        valid_b = window_valid_mask.bool()

        if self.training:
            scores = torch.rand((bsz, num_win), device=device)
        else:
            g = torch.Generator(device="cpu").manual_seed(4099 + bsz * 37 + num_win)
            scores = torch.rand((bsz, num_win), generator=g, dtype=torch.float32).to(
                device
            )

        scores = scores.masked_fill(~valid_b, -1.0)
        order = torch.argsort(scores, dim=1, descending=True)

        n_valid = valid_b.sum(dim=1)
        eff_valid = n_valid.clamp(min=2, max=num_win)
        n_tgt = (eff_valid.float() * mask_ratio).round().long().clamp(min=1)
        n_tgt = torch.minimum(n_tgt, (eff_valid - 1).clamp(min=1))
        n_ctx = (eff_valid - n_tgt).clamp(min=1)

        max_tgt = int(n_tgt.max().item())
        max_ctx = int(n_ctx.max().item())

        tgt_idx = order[:, :max_tgt]
        tgt_pos = torch.arange(max_tgt, device=device).unsqueeze(0)
        tgt_valid = (tgt_pos < n_tgt.unsqueeze(1)) & torch.gather(valid_b, 1, tgt_idx)

        ctx_pos = torch.arange(max_ctx, device=device).unsqueeze(0)
        ctx_offsets = (n_tgt.unsqueeze(1) + ctx_pos).clamp(max=num_win - 1)
        ctx_idx = torch.gather(order, 1, ctx_offsets)
        ctx_valid = (ctx_pos < n_ctx.unsqueeze(1)) & torch.gather(valid_b, 1, ctx_idx)

        return ctx_idx, ctx_valid, tgt_idx, tgt_valid

    def _trim_window_span(
        self,
        win_latents: torch.Tensor,
        window_valid_mask: torch.Tensor,
        trim_scale: tuple[float, float] = (0.50, 0.90),
        view_slot: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Crop a contiguous chromosomal span of windows to strip window-boundary nuisance."""
        bsz, num_win, dim = win_latents.shape
        device = win_latents.device

        if self.training:
            frac = float(
                torch.empty((), device=device)
                .uniform_(trim_scale[0], trim_scale[1])
                .item()
            )
            span = max(2, min(num_win, int(round(num_win * frac))))
            start = int(
                torch.randint(0, max(1, num_win - span + 1), (1,), device=device).item()
            )
        else:
            g = torch.Generator(device="cpu").manual_seed(7919 + view_slot * 613 + bsz)
            frac = float(
                torch.empty(())
                .uniform_(trim_scale[0], trim_scale[1], generator=g)
                .item()
            )
            span = max(2, min(num_win, int(round(num_win * frac))))
            start = int(
                torch.randint(0, max(1, num_win - span + 1), (1,), generator=g).item()
            )

        sub_latents = win_latents[:, start : start + span, :]
        sub_valid = window_valid_mask[:, start : start + span].bool()
        # Fall back to full valid mask for any row whose trimmed span landed on all-padded slots
        empty_rows = ~sub_valid.any(dim=1)
        if bool(empty_rows.any()):
            return win_latents, window_valid_mask.bool()
        return sub_latents, sub_valid

    def encode_windows(
        self,
        window_coords: torch.Tensor,
        window_valid_mask: torch.Tensor,
        token_ids: torch.Tensor,
        dosages: torch.Tensor,
        ntv3_deltas: torch.Tensor,
        is_ntv3_only: torch.Tensor,
        token_mask: torch.Tensor,
        *,
        return_set_tokens: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode compiled 50 kb genomic window sets into `z_g` (plus optional set token states).

        The real inference path. Expects window sets as compiled at Tier-3, with
        both streams populated.

        Args:
            window_coords: Window start coordinates `(B, W)`, used as continuous
                genomic position rather than an index.
            window_valid_mask: Bool `(B, W)`, True for windows holding data.
            token_ids: Grammar-token ids `(B, W, block_size)`, long; 0 is padding.
                A variant with no learned id carries 0 here and is represented
                through `ntv3_deltas` instead.
            dosages: Allele dosages `(B, W, block_size)`, float.
            ntv3_deltas: Per-variant functional vectors
                `(B, W, block_size, ntv3_dim)`, float. The sole identity channel
                for variants with no learned id.
            is_ntv3_only: Bool `(B, W, block_size)`, True where a variant is
                represented only by its functional vector.
            token_mask: Bool `(B, W, block_size)`, True at real variants.
            return_set_tokens: When True, also return per-window and global
                set-token states, which the training objectives consume.

        Returns:
            Genome-level embeddings `(B, embed_dim)`, or those plus the window
            set tokens and global set tokens when `return_set_tokens` is True.
        """
        pooled, global_tokens, window_tokens, _ = self.context_encoder(
            window_coords=window_coords,
            window_valid_mask=window_valid_mask,
            token_ids=token_ids,
            dosages=dosages,
            ntv3_deltas=ntv3_deltas,
            is_ntv3_only=is_ntv3_only,
            token_mask=token_mask,
        )
        if return_set_tokens:
            return pooled, global_tokens, window_tokens
        return pooled

    def encode(
        self,
        positions: torch.Tensor,
        dosages: torch.Tensor,
    ) -> torch.Tensor:
        """Encode flat `(positions, dosages)` variant sequences into `z_g` `(batch, embed_dim)`.

        Legacy convenience path, kept for callers holding only positions and
        dosages.

        Warning:
            This is **not** equivalent to `encode_windows`. It fabricates the
            missing fields: token ids become `(|position| % (vocab_size - 1)) + 1`
            and `ntv3_deltas` is filled with zeros. Both are wrong for a model
            trained through the window path -- the hashed ids do not correspond
            to the learned grammar, and zeroed functional vectors make every
            variant lacking a learned id identical. Evaluating a window-trained
            trunk through here yields latents with almost no variance. Use
            `encode_windows` with compiled window sets whenever the output is
            compared against training.

        Args:
            positions: Variant coordinates `(B, L)` or `(L,)`. Padded to at least
                two entries.
            dosages: Allele dosages matching `positions`.

        Returns:
            Genome-level embeddings `(B, embed_dim)`.
        """
        packed = self._flat_to_window_sets(positions, dosages)
        out = self.encode_windows(**packed, return_set_tokens=False)
        assert isinstance(out, torch.Tensor)
        return out

    def forward_views(
        self,
        window_coords: torch.Tensor,
        window_valid_mask: torch.Tensor,
        view1_token_ids: torch.Tensor,
        view1_dosages: torch.Tensor,
        view1_ntv3_deltas: torch.Tensor,
        view1_is_ntv3_only: torch.Tensor,
        view1_token_mask: torch.Tensor,
        view2_token_ids: torch.Tensor,
        view2_dosages: torch.Tensor,
        view2_ntv3_deltas: torch.Tensor,
        view2_is_ntv3_only: torch.Tensor,
        view2_token_mask: torch.Tensor,
        trim_scale: tuple[float, float] = (0.50, 0.90),
    ) -> JEPAForwardOutput:
        """Pure multi-view set-decomposition invariance objective with chromosomal span trimming.

        Two independently compiled views of the same genome are each trimmed to a
        contiguous chromosomal span and required to agree. Trimming is contiguous
        rather than a random subset, so each view stays a coherent stretch.

        Args:
            window_coords: Window start coordinates `(B, W)`, shared by both
                views.
            window_valid_mask: Bool `(B, W)`, True for windows holding data.
            view1_token_ids: First view grammar ids `(B, W, block_size)`.
            view1_dosages: First view dosages `(B, W, block_size)`.
            view1_ntv3_deltas: First view functional vectors
                `(B, W, block_size, ntv3_dim)`.
            view1_is_ntv3_only: First view functional-only flags.
            view1_token_mask: First view real-variant mask.
            view2_token_ids: Second view grammar ids, same shapes as view 1.
            view2_dosages: Second view dosages.
            view2_ntv3_deltas: Second view functional vectors.
            view2_is_ntv3_only: Second view functional-only flags.
            view2_token_mask: Second view real-variant mask.
            trim_scale: `(low, high)` bounds on the fraction of windows each
                trimmed span covers, sampled per example.

        Returns:
            A `JEPAForwardOutput` whose `loss` combines the view-agreement and
            set-decomposition terms under `good_view_weight` and `decomp_weight`.
        """
        w1, _ = self.context_encoder.pool_windows(
            window_coords,
            window_valid_mask,
            view1_token_ids,
            view1_dosages,
            view1_ntv3_deltas,
            view1_is_ntv3_only,
            view1_token_mask,
        )
        w2, _ = self.context_encoder.pool_windows(
            window_coords,
            window_valid_mask,
            view2_token_ids,
            view2_dosages,
            view2_ntv3_deltas,
            view2_is_ntv3_only,
            view2_token_mask,
        )

        sub1, val1 = self._trim_window_span(
            w1, window_valid_mask, trim_scale=trim_scale, view_slot=0
        )
        sub2, val2 = self._trim_window_span(
            w2, window_valid_mask, trim_scale=trim_scale, view_slot=1
        )

        z1, _, _ = self.context_encoder.encode_from_window_latents(sub1, val1)
        z2, _, _ = self.context_encoder.encode_from_window_latents(sub2, val2)

        loss_gv, proj1, proj2 = self.good_view_head(z1, z2)
        valid_f = window_valid_mask.bool().float().unsqueeze(-1)
        decomp_err = F.smooth_l1_loss(w1, w2, reduction="none").mean(
            dim=-1, keepdim=True
        )
        loss_decomp = (decomp_err * valid_f).sum() / valid_f.sum().clamp(min=1.0)

        return JEPAForwardOutput(
            loss=loss_gv + self.decomp_weight * loss_decomp,
            predicted_targets=proj1,
            ground_truth_targets=proj2.detach(),
            pooled_embedding=0.5 * (z1 + z2),
        )

    def forward_window_jepa(
        self,
        *,
        window_coords: torch.Tensor,
        window_valid_mask: torch.Tensor,
        student_token_ids: torch.Tensor,
        student_dosages: torch.Tensor,
        student_ntv3_deltas: torch.Tensor,
        student_is_ntv3_only: torch.Tensor,
        student_token_mask: torch.Tensor,
        teacher_token_ids: torch.Tensor,
        teacher_dosages: torch.Tensor,
        teacher_ntv3_deltas: torch.Tensor,
        teacher_is_ntv3_only: torch.Tensor,
        teacher_token_mask: torch.Tensor,
        mask_ratio: float = 0.25,
    ) -> JEPAForwardOutput:
        """Train learned set tokens via masked locus prediction + cross-view decomposition alignment.

        The primary training objective. Loci are masked in the student view and
        predicted from context against the stop-gradient EMA teacher, while the
        decomposition term aligns the two streams. Keyword-only, because the
        student and teacher argument groups are otherwise easy to transpose --
        which trains the trunk against itself with no error raised.

        Call `step_ema` after each optimizer step.

        Args:
            window_coords: Window start coordinates `(B, W)`.
            window_valid_mask: Bool `(B, W)`, True for windows holding data.
            student_token_ids: Student grammar ids `(B, W, block_size)`.
            student_dosages: Student dosages `(B, W, block_size)`.
            student_ntv3_deltas: Student functional vectors
                `(B, W, block_size, ntv3_dim)`.
            student_is_ntv3_only: Student functional-only flags.
            student_token_mask: Student real-variant mask.
            teacher_token_ids: Teacher grammar ids, same shapes as the student.
            teacher_dosages: Teacher dosages.
            teacher_ntv3_deltas: Teacher functional vectors.
            teacher_is_ntv3_only: Teacher functional-only flags.
            teacher_token_mask: Teacher real-variant mask.
            mask_ratio: Fraction of loci masked in the student view.

        Returns:
            A `JEPAForwardOutput` whose `loss` is the masked-locus prediction
            term plus the decomposition alignment term weighted by
            `decomp_weight`, with `pooled_embedding` the student genome-level
            embedding `(B, embed_dim)`.
        """
        ctx_idx, ctx_valid, tgt_idx, tgt_valid = self._partition_valid_windows(
            window_valid_mask, mask_ratio=mask_ratio
        )

        # 1. Stop-gradient EMA teacher over intact haplotype set tokens
        with torch.no_grad():
            _, _, teacher_win_ema, _ = self.target_encoder(
                window_coords=window_coords,
                window_valid_mask=window_valid_mask,
                token_ids=teacher_token_ids,
                dosages=teacher_dosages,
                ntv3_deltas=teacher_ntv3_deltas,
                is_ntv3_only=teacher_is_ntv3_only,
                token_mask=teacher_token_mask,
            )
            gt_masked = torch.gather(
                teacher_win_ema, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            )
            gt_visible = torch.gather(
                teacher_win_ema, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            )

        # 2. Online student over BPE-split & NTv3-shattered set tokens (visible context loci only)
        student_win_raw, coord_emb = self.context_encoder.pool_windows(
            window_coords=window_coords,
            window_valid_mask=window_valid_mask,
            token_ids=student_token_ids,
            dosages=student_dosages,
            ntv3_deltas=student_ntv3_deltas,
            is_ntv3_only=student_is_ntv3_only,
            token_mask=student_token_mask,
        )
        ctx_win_in = torch.gather(
            student_win_raw, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        )
        student_pooled, student_global, student_ctx_out = (
            self.context_encoder.encode_from_window_latents(ctx_win_in, ctx_valid)
        )

        tgt_coords = torch.gather(
            coord_emb, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)
        )
        pred_masked = self.predictor(
            ctx_global_tokens=student_global,
            ctx_window_tokens=student_ctx_out,
            ctx_valid_mask=ctx_valid,
            tgt_coord_emb=tgt_coords,
        )

        tgt_mask_f = tgt_valid.float().unsqueeze(-1)
        masked_err = F.smooth_l1_loss(pred_masked, gt_masked, reduction="none").mean(
            dim=-1, keepdim=True
        )
        loss_masked = (masked_err * tgt_mask_f).sum() / tgt_mask_f.sum().clamp(min=1.0)

        # Local locus decomposition loss: shattered student set pooler matches EMA macro-haplotype teacher
        ctx_mask_f = ctx_valid.float().unsqueeze(-1)
        decomp_err = F.smooth_l1_loss(
            student_ctx_out, gt_visible, reduction="none"
        ).mean(dim=-1, keepdim=True)
        loss_decomp = (decomp_err * ctx_mask_f).sum() / ctx_mask_f.sum().clamp(min=1.0)

        # 3. Symmetric online good-view invariance + queue-whitened anti-collapse across trimmed macro view
        if self.good_view_weight > 0.0:
            teacher_win_online, _ = self.context_encoder.pool_windows(
                window_coords=window_coords,
                window_valid_mask=window_valid_mask,
                token_ids=teacher_token_ids,
                dosages=teacher_dosages,
                ntv3_deltas=teacher_ntv3_deltas,
                is_ntv3_only=teacher_is_ntv3_only,
                token_mask=teacher_token_mask,
            )
            trim_latents, trim_valid = self._trim_window_span(
                teacher_win_online, window_valid_mask
            )
            teacher_online_pooled, _, _ = (
                self.context_encoder.encode_from_window_latents(
                    trim_latents, trim_valid
                )
            )
            loss_gv, _, _ = self.good_view_head(student_pooled, teacher_online_pooled)
            pooled = 0.5 * (student_pooled + teacher_online_pooled)
            total_loss = (
                loss_masked
                + self.decomp_weight * loss_decomp
                + self.good_view_weight * loss_gv
            )
        else:
            pooled = student_pooled
            total_loss = loss_masked + self.decomp_weight * loss_decomp

        # `pooled` is this trunk's public output -- every downstream consumer reads it --
        # so it is floored on BOTH paths, as ImagingJEPA and EHRJEPA already do.
        #
        # This used to sit inside the `else` only. `good_view_weight` defaults to 0.5,
        # so the default path had no floor on `pooled` at all: GoodViewHead applies
        # VICReg to its own projection, not to the pooled embedding. The result was a
        # near-constant output. Measured on a planted polygenic factor after 300 steps:
        # per-dimension std 0.0002 unfloored against 0.1125 floored, a 560x difference,
        # for the same information content (R^2 +0.679 vs +0.602).
        #
        # Scale matters downstream because ModalityFusionBlock mixes modalities in their
        # own scale. With gen contributing 0.00% of across-subject latent variance,
        # shuffling it moved the fused latent by 0.0010 against imaging's 1.0260 -- the
        # fusion was blind to genomics while genomics was the single most informative
        # modality for the genetic factor (R^2 +0.729 against imaging's +0.194).
        total_loss = total_loss + 0.05 * vicreg_variance_floor(pooled)

        return JEPAForwardOutput(
            loss=total_loss,
            predicted_targets=pred_masked,
            ground_truth_targets=gt_masked,
            pooled_embedding=pooled,
        )

    def forward_jepa(
        self,
        positions: torch.Tensor,
        dosages: torch.Tensor,
        mask_ratio: float = 0.25,
    ) -> JEPAForwardOutput:
        """Legacy flat `(positions, dosages)` entry point routed through the set-token hierarchy.

        Warning:
            Shares the fabrication described on `encode`: ids are hashed from
            positions and functional vectors are zeroed, so training through here
            optimises a different input distribution from `forward_window_jepa`.

        Args:
            positions: Variant coordinates `(B, L)` or `(L,)`.
            dosages: Allele dosages matching `positions`.
            mask_ratio: Fraction of loci held out as prediction targets.

        Returns:
            A `JEPAForwardOutput` as described on `forward_window_jepa`.
        """
        packed = self._flat_to_window_sets(positions, dosages)
        # Synthesize a stochastic sub-sampled student view so flat smoke tests exercise dual-view paths
        if self.training:
            keep = torch.rand_like(packed["dosages"]) > 0.15
            student_mask = packed["token_mask"] & (keep | (~packed["token_mask"]))
        else:
            student_mask = packed["token_mask"]

        return self.forward_window_jepa(
            window_coords=packed["window_coords"],
            window_valid_mask=packed["window_valid_mask"],
            student_token_ids=packed["token_ids"],
            student_dosages=packed["dosages"],
            student_ntv3_deltas=packed["ntv3_deltas"],
            student_is_ntv3_only=packed["is_ntv3_only"],
            student_token_mask=student_mask,
            teacher_token_ids=packed["token_ids"],
            teacher_dosages=packed["dosages"],
            teacher_ntv3_deltas=packed["ntv3_deltas"],
            teacher_is_ntv3_only=packed["is_ntv3_only"],
            teacher_token_mask=packed["token_mask"],
            mask_ratio=mask_ratio,
        )

    def step_ema(self, momentum: float = 0.996) -> None:
        """Update the stop-gradient EMA genomic set-token target encoder.

        Call once per optimizer step, or the teacher stays at its initialization
        and the masked objective regresses onto a frozen random trunk.

        Args:
            momentum: Retention of the existing target weights per call, in
                `[0, 1)`.
        """
        update_ema_encoder(self.context_encoder, self.target_encoder, momentum=momentum)
