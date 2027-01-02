"""Medical Imaging JEPA model over 3D neuroimaging (OASIS/ABIDE/ADNI) and 2D scans."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.data.imaging import extract_3d_patches
from mulbio.dims import DEFAULT_LATENT_DIM
from mulbio.models.base import (
    JEPAForwardOutput,
    LatentPredictor,
    clone_as_ema_target,
    update_ema_encoder,
    vicreg_variance_floor,
)
from mulbio.models.good_views import GoodViewHead


class _ViTPatchEncoder(nn.Module):
    """Vision Transformer trunk encoding 3D medical volume patches (or DINO patch features)."""

    def __init__(
        self,
        patch_dim: int,
        embed_dim: int = DEFAULT_LATENT_DIM,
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
        # enable_nested_tensor=False: the nested-tensor fast path is incompatible with
        # norm_first=True, so PyTorch disables it anyway and warns. Saying so explicitly
        # keeps the behaviour identical and the output clean.
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self, patches: torch.Tensor, patch_indices: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode patch vectors `(batch, num_patches, patch_dim)` into `(batch, num_patches, embed_dim)`."""
        bsz, n, _ = patches.shape
        x = self.patch_proj(patches)
        if patch_indices is None:
            pos = self.pos_embed[:, :n, :]
        else:
            pos_bank = self.pos_embed.expand(bsz, -1, -1)
            pos = torch.gather(
                pos_bank, 1, patch_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1])
            )
        return self.norm(self.encoder(x + pos))


class ImagingJEPA(nn.Module):
    """Modality-specific JEPA for 3D structural/functional brain MRI and radiological volumes.

    Patches a volume on a regular 3D grid, encodes the patches with a ViT trunk,
    and learns by predicting the latent representation of held-out patches from
    the visible ones. Targets come from a stop-gradient EMA copy of the context
    encoder, so there is no pixel-space reconstruction and no contrastive
    negatives.

    Every entry point accepts either a raw volume or a pre-patched tensor, so a
    cohort whose patches were extracted at Tier-3 time does not pay for patching
    twice.

    Attributes:
        in_channels: Channel count the trunk was built for.
        patch_size: Cube edge length in voxels.
        patch_dim: Flattened patch length, `in_channels * patch_size ** 3`. The
            input projection is sized from this, so it fixes the volumes this
            instance accepts.
        embed_dim: Width of the latent space, and of the vector `encode` returns.

    Args:
        in_channels: Channels per voxel. 1 for a single structural contrast;
            raise it only for a genuinely multi-channel volume, since it widens
            `patch_dim` and therefore the input projection.
        patch_size: Cube edge in voxels. Patch count scales as the inverse cube,
            so halving this multiplies sequence length by eight and attention
            cost by sixty-four.
        embed_dim: Latent width shared with the other trunks. It must match
            across modalities for the shared patient latent space to be defined.
        num_heads: Attention heads per Transformer layer. Must divide
            `embed_dim`.
        depth: Number of Transformer encoder layers in the trunk.
    """

    def __init__(
        self,
        in_channels: int = 1,
        patch_size: int = 8,
        embed_dim: int = DEFAULT_LATENT_DIM,
        num_heads: int = 4,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patch_dim = in_channels * (patch_size**3)
        self.embed_dim = embed_dim

        self.context_encoder = _ViTPatchEncoder(
            patch_dim=self.patch_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
        )
        self.target_encoder = clone_as_ema_target(self.context_encoder)
        self.predictor = LatentPredictor(
            embed_dim=embed_dim, predictor_dim=embed_dim // 2
        )
        self.good_view_head = GoodViewHead(embed_dim=embed_dim)

    def _to_patches(self, volume_or_patches: torch.Tensor) -> torch.Tensor:
        if volume_or_patches.ndim == 5:
            return extract_3d_patches(volume_or_patches, patch_size=self.patch_size)
        if volume_or_patches.ndim == 3:
            return volume_or_patches
        raise ValueError(
            f"Expected 5D volume (B, C, D, H, W) or 3D patches (B, N, P), got {tuple(volume_or_patches.shape)}."
        )

    def _trim_and_mask_patches(
        self,
        patches: torch.Tensor,
        crop_scale: tuple[float, float] = (0.40, 0.90),
        mask_ratio: float = 0.15,
        view_slot: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a contiguous 3D sub-volume on the patch grid plus light patch dropout."""
        bsz, num_patches, patch_dim = patches.shape
        device = patches.device
        grid_g = round(num_patches ** (1.0 / 3.0))

        gen: torch.Generator | None = None
        if not self.training:
            gen = torch.Generator(device="cpu").manual_seed(
                1337 + view_slot * 997 + bsz
            )

        def _rand_int(high: int, shape: tuple[int, ...]) -> torch.Tensor:
            if high <= 1:
                return torch.zeros(shape, dtype=torch.long, device=device)
            if gen is not None:
                return torch.randint(
                    0, high, shape, generator=gen, dtype=torch.long
                ).to(device)
            return torch.randint(0, high, shape, dtype=torch.long, device=device)

        if grid_g >= 2 and (grid_g**3) == num_patches:
            if gen is not None:
                u = float(
                    torch.empty((), dtype=torch.float32)
                    .uniform_(crop_scale[0], crop_scale[1], generator=gen)
                    .item()
                )
            else:
                u = float(
                    torch.empty((), device=device)
                    .uniform_(crop_scale[0], crop_scale[1])
                    .item()
                )
            side = max(2, min(grid_g, int(round(grid_g * (u ** (1.0 / 3.0))))))
            cd = ch = cw = side

            d0 = _rand_int(grid_g - cd + 1, (bsz, 1, 1, 1))
            h0 = _rand_int(grid_g - ch + 1, (bsz, 1, 1, 1))
            w0 = _rand_int(grid_g - cw + 1, (bsz, 1, 1, 1))

            dd = d0 + torch.arange(cd, device=device).view(1, cd, 1, 1)
            hh = h0 + torch.arange(ch, device=device).view(1, 1, ch, 1)
            ww = w0 + torch.arange(cw, device=device).view(1, 1, 1, cw)
            box_idx = (dd * (grid_g * grid_g) + hh * grid_g + ww).reshape(
                bsz, cd * ch * cw
            )
        else:
            span_n = max(
                2, min(num_patches, int(math.ceil(num_patches * sum(crop_scale) * 0.5)))
            )
            starts = _rand_int(num_patches - span_n + 1, (bsz, 1))
            box_idx = starts + torch.arange(span_n, device=device).unsqueeze(0)

        box_n = box_idx.shape[1]
        keep_n = max(2, int(round(box_n * (1.0 - mask_ratio))))
        if keep_n < box_n:
            noise = (
                torch.rand((bsz, box_n), generator=gen, dtype=torch.float32).to(device)
                if gen is not None
                else torch.rand((bsz, box_n), device=device)
            )
            sub_pos = torch.sort(torch.argsort(noise, dim=1)[:, :keep_n], dim=1).values
            kept_idx = torch.gather(box_idx, 1, sub_pos)
        else:
            kept_idx = box_idx

        kept_patches = torch.gather(
            patches, 1, kept_idx.unsqueeze(-1).expand(-1, -1, patch_dim)
        )
        return kept_patches, kept_idx

    def encode(self, volume_or_patches: torch.Tensor) -> torch.Tensor:
        """Encode a 3D MRI volume or patch sequence into scan-level latent vector `z_i`.

        This is the inference path: the whole scan is encoded, with no cropping,
        masking or dropout, so the result is deterministic for a given input and
        a given set of weights.

        Args:
            volume_or_patches: Either a volume `(B, C, D, H, W)`, which is patched
                on a regular grid with this trunk's `patch_size`, or an already
                patched tensor `(B, N, patch_dim)`. Float.

        Returns:
            Scan-level embeddings `(B, embed_dim)`, mean-pooled over patch tokens.

        Raises:
            ValueError: If the input is neither 5D nor 3D. A 4D tensor is the
                usual mistake -- a 2D image batch `(B, C, H, W)` needs a singleton
                depth axis to be read as a volume.
        """
        patches = self._to_patches(volume_or_patches)
        tokens = self.context_encoder(patches)
        return tokens.mean(dim=1)

    def forward_views(
        self,
        view1_volume_or_patches: torch.Tensor,
        view2_volume_or_patches: torch.Tensor,
        crop_scale: tuple[float, float] = (0.40, 0.90),
        mask_ratio: float = 0.15,
    ) -> JEPAForwardOutput:
        """Train on two co-occurring visit views with 3D sub-volume trimming and light patch masking.

        The multi-view objective: two scans of the same subject are each cropped
        to a contiguous sub-volume and lightly masked, and the trunk is trained to
        agree on them. Use this when a subject has two scans that should share a
        representation; use `forward_jepa` for a single scan.

        Cropping is contiguous on the patch grid, not a random subset, so each
        view remains an anatomically coherent block rather than scattered voxels.
        Outside `training` mode the sampling is seeded per view slot, so
        evaluation is reproducible.

        Args:
            view1_volume_or_patches: First view, `(B, C, D, H, W)` or
                `(B, N, patch_dim)`.
            view2_volume_or_patches: Second view, same accepted shapes. Must share
                the batch dimension with the first.
            crop_scale: `(low, high)` bounds on the fraction of the patch grid
                each crop spans, sampled per example. Narrowing this toward 1.0
                makes the two views more similar and the task easier.
            mask_ratio: Fraction of patches dropped from each crop after cropping.
                At least two patches always survive.

        Returns:
            A `JEPAForwardOutput` whose `loss` is the good-view agreement loss,
            `predicted_targets` and `ground_truth_targets` are the two projected
            views, and `pooled_embedding` is their mean `(B, embed_dim)`.
        """
        patches1 = self._to_patches(view1_volume_or_patches)
        patches2 = self._to_patches(view2_volume_or_patches)

        p1_trim, idx1 = self._trim_and_mask_patches(
            patches1, crop_scale=crop_scale, mask_ratio=mask_ratio, view_slot=0
        )
        p2_trim, idx2 = self._trim_and_mask_patches(
            patches2, crop_scale=crop_scale, mask_ratio=mask_ratio, view_slot=1
        )

        z1 = self.context_encoder(p1_trim, patch_indices=idx1).mean(dim=1)
        z2 = self.context_encoder(p2_trim, patch_indices=idx2).mean(dim=1)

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
        volume_or_patches: torch.Tensor,
        mask_ratio: float = 0.30,
    ) -> JEPAForwardOutput:
        """Compute self-supervised spatial masked-patch JEPA loss on 3D medical scans.

        The single-scan objective. Patches are split at random into a context set
        and a target set; the context is encoded by the trainable trunk, the
        targets by the stop-gradient EMA trunk, and the predictor maps one to the
        other. Call `step_ema` after each optimizer step or the target encoder
        never moves.

        Args:
            volume_or_patches: `(B, C, D, H, W)` or `(B, N, patch_dim)`.
            mask_ratio: Fraction of patches held out as prediction targets. Note
                that the target count is `max(1, int(N * mask_ratio))`, so passing
                0.0 still masks a single patch rather than disabling masking --
                there is no "unmasked" mode here.

        Returns:
            A `JEPAForwardOutput` whose `loss` is a smooth L1 term between
            predicted and EMA target latents plus a variance floor weighted 0.05,
            which is what keeps the trunk off a constant solution.
            `predicted_targets` and `ground_truth_targets` are
            `(B, num_targets, embed_dim)`, and `pooled_embedding` is the
            context-only mean `(B, embed_dim)`.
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

        loss = F.smooth_l1_loss(
            pred_targets, gt_targets
        ) + 0.05 * vicreg_variance_floor(pooled)
        return JEPAForwardOutput(
            loss=loss,
            predicted_targets=pred_targets,
            ground_truth_targets=gt_targets,
            pooled_embedding=pooled,
        )

    def step_ema(self, momentum: float = 0.996) -> None:
        """Update the stop-gradient EMA imaging target encoder.

        Call once per optimizer step. Without it the target encoder stays at its
        initialization and `forward_jepa` regresses onto a frozen random trunk.

        Args:
            momentum: Retention of the existing target weights per call, in
                `[0, 1)`. Higher is slower and more stable; 1.0 would freeze the
                target permanently.
        """
        update_ema_encoder(self.context_encoder, self.target_encoder, momentum=momentum)
