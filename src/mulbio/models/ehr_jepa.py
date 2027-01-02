"""Longitudinal EHR JEPA model supporting multi-view visit invariance and temporal forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.dims import DEFAULT_LATENT_DIM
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
        embed_dim: int = DEFAULT_LATENT_DIM,
        num_heads: int = 4,
        depth: int = 3,
    ) -> None:
        super().__init__()
        self.code_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # STraTS-style one-to-many continuous value FFN (Tipirneni & Reddy, 2022)
        self.value_proj = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.Tanh(),
            nn.Linear(embed_dim, embed_dim),
        )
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
    """Modality-specific JEPA for longitudinal electronic health record (EHR) trajectories.

    A patient visit is a sequence of `(code, value, timestamp)` events rather than
    a grid, so this trunk embeds each event, attends over the sequence in
    continuous time, and pools with the padding mask respected. It backs both the
    tabular (`ehr_tab`) and note (`ehr_txt`) streams; the difference is what the
    code ids mean and whether `text_embedder` is supplied.

    Unlike the imaging trunk, whose pretext task is masking in space, this one
    forecasts: `forward_jepa` splits each sequence in time and predicts the
    latents of the later events from the earlier ones.

    Token id 0 is reserved for padding throughout. When `padding_mask` is not
    given it is derived as `code_ids == 0`, so a real feature that resolved to
    id 0 would be silently dropped as padding -- the tabular vocabulary never
    emits it for that reason.

    Attributes:
        vocab_size: Size of the event-code embedding table.
        embed_dim: Width of the latent space and of the vector `encode` returns.
        text_embedder: The optional pretrained text trunk, held here rather than
            inside the encoder so the EMA clone does not duplicate it.

    Args:
        vocab_size: Number of distinct event codes. For `ehr_tab` this must be at
            least `DEFAULT_EHR_TAB_VOCAB_SIZE`, because the tensorizer resolves
            feature ids against that constant and the trainer clamps anything
            above this value onto the boundary -- quietly folding many features
            onto one embedding.
        embed_dim: Latent width, shared with the other trunks so the common
            patient latent space is defined.
        num_heads: Attention heads per layer. Must divide `embed_dim`.
        depth: Number of Transformer layers in the temporal stack.
        text_embedder: Optional pretrained trunk producing contextual embeddings
            from `code_ids` for the note stream. When None, the learned lookup
            table is used. Only the temporal stack is EMA-cloned, so passing a
            large frozen trunk here does not double its memory.
    """

    def __init__(
        self,
        vocab_size: int = 4096,
        embed_dim: int = DEFAULT_LATENT_DIM,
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
        """Encode a batch of patient EHR sequences into mask-aware pooled embeddings `z_e`.

        The inference path: no trimming, masking or dropout, so the result is
        deterministic given the input and weights. Pooling divides by the number
        of valid events, so a short sequence is not diluted by its padding.

        Args:
            code_ids: Event code ids `(B, L)`, long. Id 0 means padding.
            values: Numeric value per event `(B, L)`, float. Use 0.0 where an
                event carries no value, such as a diagnosis code.
            timestamps: Event times `(B, L)`, float, as offsets from the start of
                each sequence in days. These are attended over as continuous
                time, not as positions, so irregular spacing is represented.
            padding_mask: Optional bool `(B, L)`, True at padded positions.
                Derived from `code_ids == 0` when omitted. A row that is entirely
                padding is forced to keep one valid position, since pooling would
                otherwise divide by zero.

        Returns:
            Patient-level embeddings `(B, embed_dim)`, mean-pooled over valid
            events only.
        """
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
        """Train on two co-occurring EHR/note views with contiguous span trimming and light masking.

        The multi-view objective: two records of the same patient -- typically the
        tabular stream and the notes of one encounter -- are each trimmed to a
        contiguous time span and lightly masked, and the trunk is trained to agree
        on them.

        Trimming is contiguous in time rather than a random subset, so each view
        stays a coherent stretch of the record. Each trimmed span is re-based so
        its first event sits at t=0, which keeps the two views comparable when
        they start at different times. Outside `training` mode the sampling is
        seeded per view slot, so evaluation is reproducible.

        Args:
            code_ids_1: First view event codes `(B, L1)`, long; 0 is padding.
            values_1: First view values `(B, L1)`, float.
            timestamps_1: First view times `(B, L1)`, float days.
            code_ids_2: Second view event codes `(B, L2)`. `L2` need not equal
                `L1`, but the batch dimension must match.
            values_2: Second view values `(B, L2)`, float.
            timestamps_2: Second view times `(B, L2)`, float days.
            trim_scale: `(low, high)` bounds on the fraction of each record's
                valid events the trimmed span covers, sampled per example.
            mask_ratio: Fraction of events dropped from each span after trimming.
                At least one event always survives.

        Returns:
            A `JEPAForwardOutput` whose `loss` is the good-view agreement loss,
            `predicted_targets` and `ground_truth_targets` are the two projected
            views, and `pooled_embedding` is their mean `(B, embed_dim)`.
        """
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
        """Predict future horizon clinical latent states from non-padded earlier visit history.

        The single-record objective, and a forecasting one: each sequence is split
        in time at `split = n_valid - round(n_valid * forecast_horizon_ratio)`,
        the prefix is encoded by the trainable trunk, the whole sequence by the
        stop-gradient EMA trunk, and the predictor maps prefix latents onto the
        EMA latents of the suffix. Nothing is reconstructed in event space -- the
        target is a representation of the patient's future.

        The split is per example, computed from each row's valid-event count, so a
        short record is not forced to forecast from one event. At least one event
        stays in the context and at least one in the target.

        Call `step_ema` after each optimizer step or the target encoder never
        moves and this regresses onto a frozen random trunk.

        Args:
            code_ids: Event codes `(B, L)`, long; 0 is padding. The padding mask
                is derived from this, so the sequence must be padded on the right.
            values: Values `(B, L)`, float.
            timestamps: Times `(B, L)`, float days from the start of the record.
            forecast_horizon_ratio: Fraction of each record's valid events held
                out as the forecast target. The target length is clamped to leave
                at least one context event, so a value near 1.0 does not leave the
                context empty.

        Returns:
            A `JEPAForwardOutput` whose `loss` is a padding-weighted smooth L1
            term between predicted and EMA target latents plus a variance floor
            weighted 0.05, which is what keeps the trunk off a constant solution.
            `predicted_targets` and `ground_truth_targets` are
            `(B, max_target_len, embed_dim)`, with positions past a row's own
            target length excluded from the loss rather than merely zeroed.
            `pooled_embedding` is the context-only mean `(B, embed_dim)`.
        """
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
        """Update the stop-gradient EMA EHR target encoder.

        Call once per optimizer step. Only the temporal stack is updated; a
        `text_embedder` passed to the constructor is shared, not cloned, and is
        left alone.

        Args:
            momentum: Retention of the existing target weights per call, in
                `[0, 1)`. Higher is slower and more stable; 1.0 would freeze the
                target permanently.
        """
        update_ema_encoder(self.context_encoder, self.target_encoder, momentum=momentum)
