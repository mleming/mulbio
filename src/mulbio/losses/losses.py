#!/usr/bin/env python3
"""
mulbio/losses/loss.py

Joint multimodal JEPA loss module:
  - Temporal rollout loss against stop-gradient EMA targets
  - Bidirectional cross-modal prediction loss
  - Symmetric InfoNCE alignment on co-occurring modalities
  - VICReg-style variance & covariance anti-collapse terms
  - Age-conditioned prior loss
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossWeights:
    temp: float = 1.0
    xmod: float = 0.5
    align: float = 0.25
    var_reg: float = 1.0
    cov_reg: float = 0.04
    prior: float = 0.25
    temperature: float = 0.07
    var_target: float = 1.0
    eps: float = 1e-4


def _masked_distance(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    mode: str = "cosine",
) -> torch.Tensor:
    target_sg = target.detach()
    m = (mask > 0).to(pred.dtype)
    denom = m.sum().clamp_min(1.0)
    if mode == "cosine":
        err = 1.0 - (F.normalize(pred, dim=-1) * F.normalize(target_sg, dim=-1)).sum(
            dim=-1
        )
    elif mode == "smooth_l1":
        err = F.smooth_l1_loss(pred, target_sg, reduction="none").mean(dim=-1)
    else:
        raise ValueError(f"Unsupported distance mode: {mode!r}")
    return (err * m).sum() / denom


def vicreg_reg(
    z: torch.Tensor,
    *,
    var_target: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    if z.shape[0] < 2:
        zero = z.new_tensor(0.0)
        return zero, zero
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(var_target - std).mean()
    cov = (zc.T @ zc) / float(max(zc.shape[0] - 1, 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(zc.shape[1])
    return var_loss, cov_loss


def symmetric_infonce(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    pair_mask: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    idx = (pair_mask > 0).nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() < 2:
        return z_a.new_tensor(0.0)
    a = F.normalize(z_a[idx], dim=-1)
    b = F.normalize(z_b[idx], dim=-1)
    logits = (a @ b.T) / temperature
    labels = torch.arange(idx.numel(), device=z_a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


class JointJEPALoss(nn.Module):
    def __init__(
        self,
        weights: LossWeights | None = None,
        *,
        distance_mode: str = "cosine",
        pair_weights: dict[tuple[str, str], float] | None = None,
    ) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.distance_mode = distance_mode
        self.pair_weights = pair_weights or {}

    def forward(
        self,
        *,
        z_pred_temp: dict[str, torch.Tensor],
        z_target_t2: dict[str, torch.Tensor],
        mask_t2: dict[str, torch.Tensor],
        z_pred_xmod: dict[tuple[str, str], torch.Tensor] | None = None,
        z_online_t1: dict[str, torch.Tensor] | None = None,
        mask_t1: dict[str, torch.Tensor] | None = None,
        z_prior_pred: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if not z_target_t2:
            # Either fail loudly with a clear message:
            raise ValueError("z_target_t2 must contain at least one modality tensor.")
        device = next(iter(z_target_t2.values())).device
        zero = torch.tensor(0.0, device=device)

        temp_terms = [
            _masked_distance(z_hat, z_target_t2[m], mask_t2[m], mode=self.distance_mode)
            for m, z_hat in z_pred_temp.items()
            if m in z_target_t2 and m in mask_t2
        ]
        loss_temp = torch.stack(temp_terms).mean() if temp_terms else zero

        xmod_terms = []
        if z_pred_xmod and mask_t1:
            for (src, dst), z_hat in z_pred_xmod.items():
                if src in mask_t1 and dst in z_target_t2 and dst in mask_t2:
                    pw = self.pair_weights.get((src, dst), 1.0)
                    d = _masked_distance(
                        z_hat,
                        z_target_t2[dst],
                        mask_t1[src] * mask_t2[dst],
                        mode=self.distance_mode,
                    )
                    xmod_terms.append(pw * d)
        loss_xmod = torch.stack(xmod_terms).mean() if xmod_terms else zero

        align_terms = []
        if z_online_t1 and mask_t1:
            mods = sorted(z_online_t1.keys())
            for i in range(len(mods)):
                for j in range(i + 1, len(mods)):
                    ma, mb = mods[i], mods[j]
                    if ma in mask_t1 and mb in mask_t1:
                        align_terms.append(
                            symmetric_infonce(
                                z_online_t1[ma],
                                z_online_t1[mb],
                                mask_t1[ma] * mask_t1[mb],
                                temperature=self.w.temperature,
                            )
                        )
        loss_align = torch.stack(align_terms).mean() if align_terms else zero

        var_terms, cov_terms = [], []
        if z_online_t1 and mask_t1:
            for m, z_m in z_online_t1.items():
                if m in mask_t1:
                    idx = (mask_t1[m] > 0).nonzero(as_tuple=False).squeeze(-1)
                    if idx.numel() >= 2:
                        vl, cl = vicreg_reg(
                            z_m[idx], var_target=self.w.var_target, eps=self.w.eps
                        )
                        var_terms.append(vl)
                        cov_terms.append(cl)
        loss_var = torch.stack(var_terms).mean() if var_terms else zero
        loss_cov = torch.stack(cov_terms).mean() if cov_terms else zero

        prior_terms = [
            _masked_distance(z_p, z_target_t2[m], mask_t2[m], mode="smooth_l1")
            for m, z_p in (z_prior_pred or {}).items()
            if m in z_target_t2 and m in mask_t2
        ]
        loss_prior = torch.stack(prior_terms).mean() if prior_terms else zero

        total = (
            self.w.temp * loss_temp
            + self.w.xmod * loss_xmod
            + self.w.align * loss_align
            + self.w.var_reg * loss_var
            + self.w.cov_reg * loss_cov
            + self.w.prior * loss_prior
        )
        return {
            "total": total,
            "temp": loss_temp.detach(),
            "xmod": loss_xmod.detach(),
            "align": loss_align.detach(),
            "var_reg": loss_var.detach(),
            "cov_reg": loss_cov.detach(),
            "prior": loss_prior.detach(),
        }
