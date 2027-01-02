"""Shared Joint-Embedding Predictive Architecture (JEPA) building blocks."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.dims import DEFAULT_LATENT_DIM


def linear_at(seq: nn.Sequential, index: int) -> nn.Linear:
    """Return the `nn.Linear` at `index` in a Sequential, typed.

    `nn.Module.__getattr__` is annotated `Tensor | Module`, so `self.net[-1].weight`
    is untypable at the call site. Narrowing once here keeps the zero-init and
    dtype-probe idioms readable and type-checked everywhere they are used.
    """
    layer = seq[index]
    if not isinstance(layer, nn.Linear):
        raise TypeError(
            f"expected nn.Linear at index {index}, got {type(layer).__name__}"
        )
    return layer


def last_linear(seq: nn.Sequential) -> nn.Linear:
    """Return the final `nn.Linear` of a Sequential, typed."""
    return linear_at(seq, -1)


@dataclass
class JEPAForwardOutput:
    """Container returned during self-supervised JEPA masked latent prediction.

    Attributes:
        loss: Combined smooth-L1 latent prediction loss and variance regularization floor.
        predicted_targets: Predictor outputs at masked target indices `(batch, num_targets, dim)`.
        ground_truth_targets: Stop-gradient EMA target embeddings `(batch, num_targets, dim)`.
        pooled_embedding: Patient-level pooled context representation `(batch, dim)`.
    """

    loss: torch.Tensor
    predicted_targets: torch.Tensor
    ground_truth_targets: torch.Tensor
    pooled_embedding: torch.Tensor


def vicreg_variance_floor(
    embeddings: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4
) -> torch.Tensor:
    """Compute VICReg-style per-dimension standard deviation hinge penalty to prevent collapse.

    Args:
        embeddings: Float tensor of shape `(batch, dim)`.
        gamma: Minimum target standard deviation per latent coordinate.
        eps: Small numerical stability constant.

    Returns:
        Scalar variance-floor penalty (`0.0` when batch size < 2).
    """
    if embeddings.shape[0] < 2:
        return embeddings.new_tensor(0.0)
    std = torch.sqrt(embeddings.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(gamma - std))


class LatentPredictor(nn.Module):
    """Narrow Transformer predictor mapping context tokens + mask tokens to target latents.

    Args:
        embed_dim: Dimension of the context/target encoder representations.
        predictor_dim: Bottleneck hidden dimension inside the predictor.
        num_heads: Number of attention heads.
        depth: Number of Transformer encoder layers.
        max_tokens: Maximum sequence length supported by learnable positional embeddings.
    """

    def __init__(
        self,
        embed_dim: int = DEFAULT_LATENT_DIM,
        predictor_dim: int = 128,
        num_heads: int = 4,
        depth: int = 2,
        max_tokens: int = 1024,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(embed_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, predictor_dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, max_tokens, predictor_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=predictor_dim,
            nhead=num_heads,
            dim_feedforward=predictor_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # enable_nested_tensor=False: the nested-tensor fast path is incompatible with
        # norm_first=True, so PyTorch disables it anyway and warns. Saying so explicitly
        # keeps the behaviour identical and the output clean.
        self.blocks = nn.TransformerEncoder(
            encoder_layer, num_layers=depth, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(predictor_dim)
        self.out_proj = nn.Linear(predictor_dim, embed_dim)

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target encoder embeddings at `target_indices` given `context_tokens`.

        Args:
            context_tokens: Context encoder outputs `(batch, num_ctx, embed_dim)`.
            context_indices: Token positions of visible context `(batch, num_ctx)`.
            target_indices: Token positions of masked targets `(batch, num_tgt)`.

        Returns:
            Predicted target latent representations `(batch, num_tgt, embed_dim)`.
        """
        bsz, _, _ = context_tokens.shape
        num_tgt = target_indices.shape[1]

        pos_bank = self.pos_embed.expand(bsz, -1, -1)
        ctx_pos = torch.gather(
            pos_bank,
            1,
            context_indices.unsqueeze(-1).expand(-1, -1, pos_bank.shape[-1]),
        )
        tgt_pos = torch.gather(
            pos_bank, 1, target_indices.unsqueeze(-1).expand(-1, -1, pos_bank.shape[-1])
        )

        ctx_h = self.in_proj(context_tokens) + ctx_pos
        tgt_h = self.mask_token.expand(bsz, num_tgt, -1) + tgt_pos

        joint = torch.cat([ctx_h, tgt_h], dim=1)
        joint = self.norm(self.blocks(joint))
        pred_tgt = joint[:, -num_tgt:, :]
        return self.out_proj(pred_tgt)


def update_ema_encoder(
    online_encoder: nn.Module, target_encoder: nn.Module, momentum: float = 0.996
) -> None:
    """Update stop-gradient `target_encoder` weights as an exponential moving average of `online_encoder`.

    Args:
        online_encoder: Trainable context encoder module.
        target_encoder: Stop-gradient EMA target encoder module.
        momentum: EMA decay rate in `[0.0, 1.0)` (typical schedule `0.996 -> 1.0`).
    """
    with torch.no_grad():
        for p_online, p_target in zip(
            online_encoder.parameters(), target_encoder.parameters(), strict=True
        ):
            p_target.data.mul_(momentum).add_(p_online.data, alpha=1.0 - momentum)


def clone_as_ema_target(encoder: nn.Module) -> nn.Module:
    """Create a deep-copied, gradient-frozen EMA target encoder from `encoder`."""
    target = copy.deepcopy(encoder)
    for param in target.parameters():
        param.requires_grad = False
    return target
