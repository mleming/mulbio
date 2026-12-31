"""Self-supervised JEPA step helpers and EMA momentum schedules."""

from __future__ import annotations

import math

import torch

from mulbio.models.genomic_jepa import GenomicJEPA


def cosine_ema_momentum(
    step: int, max_steps: int, base_momentum: float = 0.996
) -> float:
    """Anneal EMA target encoder momentum from `base_momentum` toward `1.0` on a cosine schedule.

    Args:
        step: Current optimizer step (`0 <= step <= max_steps`).
        max_steps: Total number of pretraining steps.
        base_momentum: Starting EMA decay coefficient.

    Returns:
        EMA momentum value in `[base_momentum, 1.0]`.
    """
    if max_steps <= 0:
        return 1.0
    progress = min(max(step / float(max_steps), 0.0), 1.0)
    return 1.0 - (1.0 - base_momentum) * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_genomic_jepa_step(
    model: GenomicJEPA,
    optimizer: torch.optim.Optimizer,
    positions: torch.Tensor,
    dosages: torch.Tensor,
    ema_momentum: float = 0.996,
) -> float:
    """Execute one self-supervised optimization + EMA update step on `GenomicJEPA`.

    Args:
        model: `GenomicJEPA` instance in training mode.
        optimizer: PyTorch optimizer over `model` trainable parameters.
        positions: Genomic base-pair window coordinates `(batch, seq_len)`.
        dosages: Diploid alternate allele dosages `(batch, seq_len)`.
        ema_momentum: Momentum decay factor for updating `model.target_encoder`.

    Returns:
        Scalar Python float loss value for logging.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model.forward_jepa(positions, dosages)
    out.loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    model.step_ema(momentum=ema_momentum)
    return float(out.loss.detach().cpu().item())
