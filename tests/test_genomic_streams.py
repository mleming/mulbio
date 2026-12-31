"""The stream-attribution probe has to be right about a stream we planted ourselves.

`attribution` exists to answer which of the genomic trunk's input channels carries
its output, and an attribution tool that cannot recover a known ground truth is
worse than none. These tests plant a factor in one stream, fit the trunk through
its own objective, and require the probe to name that stream.

`test_ids_and_ntv3_are_redundant_so_only_the_joint_ablation_finds_them` pins the
property that makes single-stream ablation unsafe here: a real NTv3 delta is a
function of (ref, alt), so it encodes allele identity, and either channel alone
reconstructs what the other was carrying.

`test_cohort_holds_occupancy_fixed` guards the instrument itself. In a cohort
where variant presence varies between subjects, occupancy carries the factor on
its own and every content ablation reads as "costs nothing" -- which looks like a
finding and is an artifact.
"""

from __future__ import annotations

import torch

from mulbio.eval.genomic_streams import (
    STREAMS,
    ControlledCohort,
    attribution,
    build_controlled_cohort,
    decompose_losses,
    fit_trunk,
    ridge_r2,
)
from mulbio.models.genomic_jepa import GenomicJEPA

SUBJECTS, STEPS, NTV3_DIM, VOCAB = 160, 120, 8, 256


# Fitting the trunk dominates the runtime of this module, and every test wants a
# converged one; the probe helpers restore training mode, so sharing is safe.
_FITTED: dict[tuple[str, int], tuple[GenomicJEPA, ControlledCohort]] = {}


def _fitted(signal: str, seed: int = 0) -> tuple[GenomicJEPA, ControlledCohort]:
    cached = _FITTED.get((signal, seed))
    if cached is not None:
        return cached
    cohort = build_controlled_cohort(
        SUBJECTS, signal=signal, seed=seed, ntv3_dim=NTV3_DIM, vocab_size=VOCAB
    )
    torch.manual_seed(seed)
    model = GenomicJEPA(
        embed_dim=32,
        block_size=16,
        num_heads=4,
        depth=2,
        predictor_depth=1,
        vocab_size=VOCAB,
        ntv3_dim=NTV3_DIM,
        num_window_set_queries=2,
        num_global_set_tokens=2,
    )
    fit_trunk(model, cohort, steps=STEPS, seed=seed)
    _FITTED[(signal, seed)] = (model, cohort)
    return model, cohort


def test_ridge_probe_separates_signal_from_noise() -> None:
    gen = torch.Generator().manual_seed(0)
    target = torch.randn(200, generator=gen)
    informative = torch.stack([target, target * 0.5], dim=1) + 0.01 * torch.randn(
        200, 2, generator=gen
    )
    assert (
        ridge_r2(informative, target) > 0.9
    ), "probe cannot recover a near-exact linear signal"
    assert (
        ridge_r2(torch.randn(200, 8, generator=gen), target) < 0.3
    ), "probe reports structure in pure noise; the held-out split is not held out"


def test_cohort_holds_occupancy_fixed() -> None:
    """Occupancy must not vary, or it -- not the named stream -- carries the factor."""
    for signal in STREAMS:
        cohort = build_controlled_cohort(32, signal=signal, seed=0, ntv3_dim=NTV3_DIM)
        mask = cohort.token_mask
        assert bool((mask == mask[0:1]).all()), (
            f"{signal!r} cohort varies set occupancy between subjects, so an ablation of any "
            "content stream will read as costing nothing"
        )


def test_probe_names_dosage_when_dosage_carries_the_factor() -> None:
    model, cohort = _fitted("dosage")
    result = attribution(model, cohort)
    assert (
        result.r2_full > 0.5
    ), f"trunk did not learn the planted factor at all (R^2 {result.r2_full:+.3f})"
    losses = {s: round(result.r2_lost(s), 3) for s in STREAMS}
    assert (
        result.carrier == "dosage"
    ), f"factor was planted in dosage but the probe blames {result.carrier!r} (R^2 lost: {losses})"
    assert (
        result.r2_lost("dosage") > 0.5
    ), f"removing the carrying stream cost only {result.r2_lost('dosage'):+.3f} of R^2"


def test_ids_and_ntv3_are_redundant_so_only_the_joint_ablation_finds_them() -> None:
    model, cohort = _fitted("ids")
    result = attribution(model, cohort)
    assert (
        result.r2_full > 0.5
    ), f"trunk did not learn the planted factor (R^2 {result.r2_full:+.3f})"

    joint_lost = result.r2_full - result.r2_without_ids_and_ntv3
    single_lost = max(result.r2_lost("ids"), result.r2_lost("ntv3"))
    assert joint_lost > 0.5, (
        f"removing BOTH ID-bearing streams cost only {joint_lost:+.3f}; the factor is reaching "
        "the latent by some route this probe does not model"
    )
    assert joint_lost > single_lost + 0.2, (
        "dropping one ID stream cost as much as dropping both, so they are not redundant here "
        "and the joint row has stopped being the one that matters"
    )


def test_loss_decomposition_reports_the_masked_term_against_a_baseline() -> None:
    """A masked loss is only evidence of learning next to a constant predictor."""
    model, cohort = _fitted("dosage")
    terms = decompose_losses(model, cohort.take(torch.arange(64)))
    assert (
        terms.null_global_mean > 0.0
    ), "baseline is degenerate; the teacher target is constant"
    assert terms.masked > 0.0 and terms.decomp > 0.0
    assert (
        -2.0 < terms.masked_gain_over_global_mean <= 1.0
    ), f"gain over the global-mean baseline is out of range ({terms.masked_gain_over_global_mean:+.3f})"
