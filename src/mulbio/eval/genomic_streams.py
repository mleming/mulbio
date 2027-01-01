"""Attribution diagnostics for `GenomicJEPA`'s three per-element input streams.

The genomic trunk feeds every set element through three channels that are summed
inside `TypedSetTokenEmbedder`:

  * discrete Set-BPE token IDs       -> `token_embed` (and the gated NTv3 hybrid)
  * continuous NTv3 functional deltas -> `ntv3_proj`
  * continuous dosage                 -> `dosage_mlp`

plus a fourth, implicit channel: *set occupancy*, meaning which slots are active
at all. Occupancy is informative on its own in real genotype data, and that is
what makes naive attribution misleading -- in a cohort where variant presence
varies between subjects, occupancy alone can carry a planted factor, and then
removing any content stream costs nothing. Every helper here therefore holds
occupancy fixed and varies exactly one stream.

Two further cautions the measurements here are built around:

  * A real NTv3 delta is a deterministic function of (ref, alt), so it encodes
    allele identity. IDs and NTv3 are therefore *mutually redundant*: dropping
    either alone can cost nothing while dropping both destroys the signal. Use
    `attribution`'s joint row, never a single-stream ablation on its own.
  * A trunk can hold a factor at full fidelity and still emit it at a scale near
    zero, which matters because `ModalityFusionBlock` mixes modalities in their
    native scale. `StreamAttribution.output_std` reports that scale alongside
    R^2 so the two failure modes are never confused.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from mulbio.models.genomic_jepa import GenomicJEPA

__all__ = [
    "ControlledCohort",
    "LossDecomposition",
    "StreamAttribution",
    "attribution",
    "build_controlled_cohort",
    "decompose_losses",
    "fit_trunk",
    "ridge_r2",
    "stochastic_views",
]

STREAMS = ("ids", "ntv3", "dosage")


@dataclass(frozen=True)
class ControlledCohort:
    """Window sets whose occupancy is identical across subjects.

    Only the stream named by `signal` varies with `factor`; every other stream is
    byte-identical between subjects, so an ablation measures that stream alone.
    """

    window_coords: torch.Tensor
    window_valid_mask: torch.Tensor
    token_ids: torch.Tensor
    dosages: torch.Tensor
    ntv3_deltas: torch.Tensor
    is_ntv3_only: torch.Tensor
    token_mask: torch.Tensor
    factor: torch.Tensor
    signal: str = "dosage"

    def payload(self, **override: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encoder kwargs, with any stream replaced by `override`."""
        fields: dict[str, torch.Tensor] = {
            "window_coords": self.window_coords,
            "window_valid_mask": self.window_valid_mask,
            "token_ids": self.token_ids,
            "dosages": self.dosages,
            "ntv3_deltas": self.ntv3_deltas,
            "is_ntv3_only": self.is_ntv3_only,
            "token_mask": self.token_mask,
        }
        fields.update(override)
        return fields

    def to(self, device: torch.device | str) -> ControlledCohort:
        """Move every stream to `device`. The probe is small, but not always CPU-sized."""
        moved = {
            name: getattr(self, name).to(device)
            for name in (
                "window_coords",
                "window_valid_mask",
                "token_ids",
                "dosages",
                "ntv3_deltas",
                "is_ntv3_only",
                "token_mask",
                "factor",
            )
        }
        return ControlledCohort(signal=self.signal, **moved)

    def take(self, index: torch.Tensor) -> ControlledCohort:
        return ControlledCohort(
            self.window_coords[index],
            self.window_valid_mask[index],
            self.token_ids[index],
            self.dosages[index],
            self.ntv3_deltas[index],
            self.is_ntv3_only[index],
            self.token_mask[index],
            self.factor[index],
            self.signal,
        )


def build_controlled_cohort(
    num_subjects: int,
    *,
    signal: str = "dosage",
    seed: int = 0,
    num_windows: int = 24,
    tokens_per_window: int = 6,
    ntv3_dim: int = 16,
    vocab_size: int = 256,
    num_causal_slots: int = 48,
    noise_scale: float = 0.5,
) -> ControlledCohort:
    """Build a cohort carrying a planted factor in exactly one input stream.

    `signal` is one of `ids`, `ntv3` or `dosage`. Occupancy is full and identical
    for every subject, so nothing but the named stream can transport the factor.
    """
    if signal not in STREAMS:
        raise ValueError(f"signal must be one of {STREAMS}, got {signal!r}")

    gen = torch.Generator().manual_seed(seed)
    n, w, m, k = num_subjects, num_windows, tokens_per_window, ntv3_dim
    factor = torch.randn(n, generator=gen)

    base_ids = torch.randint(1, max(2, vocab_size // 2), (w, m), generator=gen)
    alt_ids = base_ids + vocab_size // 2
    ntv3_table = torch.randn(vocab_size, k, generator=gen) * 0.5

    causal = torch.zeros(w * m, dtype=torch.bool)
    causal[torch.randperm(w * m, generator=gen)[:num_causal_slots]] = True
    causal = causal.view(w, m)
    effect = torch.where(
        causal, torch.rand(w, m, generator=gen) * 0.8 + 0.4, torch.zeros(w, m)
    )

    token_ids = base_ids.view(1, w, m).expand(n, -1, -1).clone()
    dosages = torch.ones(n, w, m)
    noise = torch.randn(n, w, m, generator=gen) * noise_scale
    linear = factor.view(n, 1, 1) * effect.view(1, w, m) + noise

    if signal == "dosage":
        dosages = (torch.sigmoid(linear) * 2.0).round().clamp(0.0, 2.0)
    elif signal == "ids":
        flip = (torch.sigmoid(linear) > 0.5) & causal.view(1, w, m)
        token_ids = torch.where(
            flip, alt_ids.view(1, w, m).expand(n, -1, -1), token_ids
        )

    ntv3 = ntv3_table[token_ids.reshape(-1)].view(n, w, m, k).clone()
    if signal == "ntv3":
        ntv3 = ntv3 + (linear.unsqueeze(-1)) * 0.5

    return ControlledCohort(
        window_coords=(torch.arange(w).view(1, w).expand(n, -1) * 50_000).contiguous(),
        window_valid_mask=torch.ones(n, w, dtype=torch.bool),
        token_ids=token_ids,
        dosages=dosages,
        ntv3_deltas=ntv3,
        is_ntv3_only=torch.zeros(n, w, m, dtype=torch.bool),
        token_mask=torch.ones(n, w, m, dtype=torch.bool),
        factor=factor,
        signal=signal,
    )


def ridge_r2(
    latents: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 1.0,
    split: float = 0.7,
) -> float:
    """Held-out R^2 of a ridge probe, standardized on the training half only."""
    n = latents.shape[0]
    cut = max(2, int(n * split))
    if cut >= n:
        raise ValueError("need at least one held-out row")
    z_fit, z_val = latents[:cut].double(), latents[cut:].double()
    y_fit, y_val = target[:cut].double(), target[cut:].double()

    mean = z_fit.mean(dim=0, keepdim=True)
    std = z_fit.std(dim=0, keepdim=True).clamp(min=1e-9)
    z_fit, z_val = (z_fit - mean) / std, (z_val - mean) / std
    ones_fit = torch.ones(z_fit.shape[0], 1, dtype=torch.float64)
    ones_val = torch.ones(z_val.shape[0], 1, dtype=torch.float64)
    z_fit = torch.cat([z_fit, ones_fit], dim=1)
    z_val = torch.cat([z_val, ones_val], dim=1)

    gram = z_fit.T @ z_fit + alpha * torch.eye(z_fit.shape[1], dtype=torch.float64)
    weights = torch.linalg.solve(gram, z_fit.T @ y_fit)
    resid = ((y_val - z_val @ weights) ** 2).sum()
    total = ((y_val - y_val.mean()) ** 2).sum().clamp(min=1e-12)
    return float(1.0 - resid / total)


def _encode(
    model: GenomicJEPA, cohort: ControlledCohort, **override: torch.Tensor
) -> torch.Tensor:
    """Encode on whatever device the model sits on; probes are run on GPUs too."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model.encode_windows(
                **cohort.payload(**override), return_set_tokens=False
            )
    finally:
        model.train(was_training)
    assert isinstance(out, torch.Tensor)
    return out.detach().float().cpu()


@dataclass(frozen=True)
class StreamAttribution:
    """R^2 and latent displacement with each stream, and both ID streams, removed."""

    r2_full: float
    output_std: float
    r2_without: dict[str, float] = field(default_factory=dict)
    displacement: dict[str, float] = field(default_factory=dict)
    r2_without_ids_and_ntv3: float = 0.0

    def r2_lost(self, stream: str) -> float:
        return self.r2_full - self.r2_without[stream]

    @property
    def carrier(self) -> str:
        """The single stream whose removal costs the most recoverable signal."""
        return max(STREAMS, key=self.r2_lost)


def attribution(model: GenomicJEPA, cohort: ControlledCohort) -> StreamAttribution:
    """Ablate each stream, and the two ID-bearing streams jointly.

    `ids` is removed by routing every active element down the architecture's own
    ID-free rare/shattered path (`is_ntv3_only`), which is what a variant too rare
    to earn a Set-BPE token takes in production. `dosage` is flattened to presence
    rather than zeroed, so occupancy is preserved.
    """
    latents = _encode(model, cohort)
    scale = float(latents.std(dim=0).mean())
    norm = max(scale, 1e-9)

    flat_dosage = torch.where(
        cohort.token_mask,
        torch.ones_like(cohort.dosages),
        torch.zeros_like(cohort.dosages),
    )
    id_free = cohort.token_mask.clone()
    zero_ntv3 = torch.zeros_like(cohort.ntv3_deltas)

    ablated = {
        "ids": _encode(model, cohort, is_ntv3_only=id_free),
        "ntv3": _encode(model, cohort, ntv3_deltas=zero_ntv3),
        "dosage": _encode(model, cohort, dosages=flat_dosage),
    }
    joint = _encode(model, cohort, is_ntv3_only=id_free, ntv3_deltas=zero_ntv3)

    return StreamAttribution(
        r2_full=ridge_r2(latents, cohort.factor),
        output_std=scale,
        r2_without={k: ridge_r2(v, cohort.factor) for k, v in ablated.items()},
        displacement={
            k: float((latents - v).norm(dim=-1).mean()) / norm
            for k, v in ablated.items()
        },
        r2_without_ids_and_ntv3=ridge_r2(joint, cohort.factor),
    )


@dataclass(frozen=True)
class LossDecomposition:
    """`forward_window_jepa`'s terms, separated, with baselines for the masked term.

    `masked` is only evidence of cross-locus learning if it beats
    `null_global_mean`. `null_subject_mean` peeks at the held-out targets, so it
    is an oracle: losing to it is suggestive, not conclusive.
    """

    masked: float
    decomp: float
    good_view: float
    null_global_mean: float
    null_subject_mean: float
    teacher_var_across_windows: float
    teacher_var_across_subjects: float

    @property
    def masked_gain_over_global_mean(self) -> float:
        """Fraction by which the predictor beats predicting one global mean."""
        return 1.0 - self.masked / max(self.null_global_mean, 1e-12)


def _masked_mean(
    pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor
) -> float:
    err = F.smooth_l1_loss(pred, target, reduction="none").mean(dim=-1, keepdim=True)
    return float((err * weight).sum() / weight.sum().clamp(min=1.0))


def decompose_losses(
    model: GenomicJEPA,
    cohort: ControlledCohort,
    *,
    student: dict[str, torch.Tensor] | None = None,
    teacher: dict[str, torch.Tensor] | None = None,
    mask_ratio: float = 0.25,
) -> LossDecomposition:
    """Recompute each pretraining term on its own, in eval mode.

    Eval mode matters: `_partition_valid_windows` and `_trim_window_span` draw
    from seeded generators there, so the split is reproducible between calls.
    """
    student = student or {}
    teacher = teacher or {}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            dim = model.embed_dim
            ctx_idx, ctx_valid, tgt_idx, tgt_valid = model._partition_valid_windows(
                cohort.window_valid_mask, mask_ratio=mask_ratio
            )
            expand = lambda i: i.unsqueeze(-1).expand(-1, -1, dim)  # noqa: E731

            _, _, teacher_windows, _ = model.target_encoder(**cohort.payload(**teacher))
            gt_masked = torch.gather(teacher_windows, 1, expand(tgt_idx))
            gt_visible = torch.gather(teacher_windows, 1, expand(ctx_idx))

            student_raw, coords = model.context_encoder.pool_windows(
                **cohort.payload(**student)
            )
            ctx_in = torch.gather(student_raw, 1, expand(ctx_idx))
            pooled, global_tokens, ctx_out = (
                model.context_encoder.encode_from_window_latents(ctx_in, ctx_valid)
            )
            predicted = model.predictor(
                ctx_global_tokens=global_tokens,
                ctx_window_tokens=ctx_out,
                ctx_valid_mask=ctx_valid,
                tgt_coord_emb=torch.gather(coords, 1, expand(tgt_idx)),
            )

            tgt_w = tgt_valid.float().unsqueeze(-1)
            ctx_w = ctx_valid.float().unsqueeze(-1)
            teacher_online, _ = model.context_encoder.pool_windows(
                **cohort.payload(**teacher)
            )
            trimmed, trimmed_valid = model._trim_window_span(
                teacher_online, cohort.window_valid_mask
            )
            teacher_pooled, _, _ = model.context_encoder.encode_from_window_latents(
                trimmed, trimmed_valid
            )

            return LossDecomposition(
                masked=_masked_mean(predicted, gt_masked, tgt_w),
                decomp=_masked_mean(ctx_out, gt_visible, ctx_w),
                good_view=float(model.good_view_head(pooled, teacher_pooled)[0]),
                null_global_mean=_masked_mean(
                    gt_masked.mean(dim=(0, 1), keepdim=True).expand_as(gt_masked),
                    gt_masked,
                    tgt_w,
                ),
                null_subject_mean=_masked_mean(
                    gt_masked.mean(dim=1, keepdim=True).expand_as(gt_masked),
                    gt_masked,
                    tgt_w,
                ),
                teacher_var_across_windows=float(teacher_windows.var(dim=1).mean()),
                teacher_var_across_subjects=float(teacher_windows.var(dim=0).mean()),
            )
    finally:
        model.train(was_training)


def stochastic_views(
    cohort: ControlledCohort,
    *,
    p_split: float,
    p_ntv3: float,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Approximate `StochasticGenomicViewCompiler`'s two knobs on compiled tensors.

    The real compiler works from the grammar's merge rules before tensorization;
    this stands in for it when probing a model without a Tier-2 grammar on disk.
    `p_ntv3` demotes elements onto the ID-free stream, `p_split` re-keys a macro
    token as merge dropout would.
    """
    token_ids = cohort.token_ids.clone()
    is_ntv3_only = cohort.is_ntv3_only.clone()
    vocab = int(token_ids.max().item()) + 1
    # Drawn on CPU and moved, not drawn on the device: a CPU `generator` cannot
    # seed a CUDA tensor, and keeping the draw on CPU keeps a run reproducible
    # across devices rather than only within one.
    def draw() -> torch.Tensor:
        return torch.rand(token_ids.shape, generator=generator).to(token_ids.device)

    if p_ntv3 > 0.0:
        demoted = (draw() < p_ntv3) & cohort.token_mask
        token_ids = torch.where(demoted, torch.zeros_like(token_ids), token_ids)
        is_ntv3_only = is_ntv3_only | demoted
    if p_split > 0.0:
        split = (draw() < p_split) & cohort.token_mask & (~is_ntv3_only)
        token_ids = torch.where(split, (token_ids + 1).clamp(max=vocab), token_ids)
    return {"token_ids": token_ids, "is_ntv3_only": is_ntv3_only}


def fit_trunk(
    model: GenomicJEPA,
    cohort: ControlledCohort,
    *,
    steps: int = 250,
    seed: int = 0,
    batch_size: int = 32,
    lr: float = 2e-3,
) -> None:
    """Short pretraining run through the trunk's own objective, for diagnostics.

    This is not a training entry point -- `mulbio-train` owns that. It exists so a
    probe can report attribution on a trunk that has actually converged on the
    objective rather than on a randomly initialized one.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed + 500)
    population = int(cohort.factor.shape[0])
    model.train()

    for step in range(steps):
        index = torch.randint(0, population, (batch_size,), generator=generator)
        batch = cohort.take(index.to(cohort.token_ids.device))
        student = stochastic_views(
            batch, p_split=0.25, p_ntv3=0.15, generator=generator
        )
        teacher = stochastic_views(batch, p_split=0.05, p_ntv3=0.0, generator=generator)
        output = model.forward_window_jepa(
            window_coords=batch.window_coords,
            window_valid_mask=batch.window_valid_mask,
            student_token_ids=student["token_ids"],
            student_dosages=batch.dosages,
            student_ntv3_deltas=batch.ntv3_deltas,
            student_is_ntv3_only=student["is_ntv3_only"],
            student_token_mask=batch.token_mask,
            teacher_token_ids=teacher["token_ids"],
            teacher_dosages=batch.dosages,
            teacher_ntv3_deltas=batch.ntv3_deltas,
            teacher_is_ntv3_only=teacher["is_ntv3_only"],
            teacher_token_mask=batch.token_mask,
            mask_ratio=0.25,
        )
        optimizer.zero_grad(set_to_none=True)
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.step_ema(0.996 + 0.004 * (step / max(1, steps - 1)))
        model.train()
