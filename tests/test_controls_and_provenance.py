"""The two controls that can invalidate the headline result, and baseline provenance.

Each control is checked against planted ground truth in both directions: it must fire
when the model has failed, and stay quiet when it has not. A control that cannot
detect the failure it exists for is worse than no control, because it reads as
evidence.
"""

from __future__ import annotations

import pytest
import torch

from mulbio.eval.benchmarks import (
    TIER_ANALYTIC,
    TIER_EXTERNAL,
    TIER_LABELS,
    TIER_LITERATURE,
    TIER_SAME_SPLIT,
    BenchmarkResult,
    random_encoder_control,
    sex_probe,
    unimodal_ablation,
)

N, D = 400, 32


def world(seed: int = 0) -> dict[str, torch.Tensor]:
    """A random encoder here is a random *projection of the input*, as in reality --
    it carries real signal, which is what makes it a demanding baseline."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, 64, generator=g)
    factor = x[:, 0]
    z_random = torch.tanh(x @ torch.randn(64, D, generator=g))
    return {
        "x": x,
        "factor": factor,
        "y": factor * 3.0 + 0.3 * torch.randn(N, generator=g),
        "z_random": z_random,
        "z_trained": torch.cat([factor.unsqueeze(1).repeat(1, 8), z_random[:, 8:]], 1),
        "noise": torch.randn(N, 16, generator=g),
    }


# ------------------------------------------------------------- random-encoder control


def test_quiet_when_training_genuinely_helps() -> None:
    w = world()
    r = random_encoder_control(w["z_trained"], w["z_random"], w["y"])
    assert r.value is not None and r.baseline is not None
    assert r.value > r.baseline
    assert "FAILED" not in r.interpretation
    assert r.detail["gain"] > 0.05


def test_fires_when_training_adds_nothing() -> None:
    w = world()
    r = random_encoder_control(w["z_random"].clone(), w["z_random"], w["y"])
    assert "FAILED" in r.interpretation
    assert abs(r.detail["gain"]) < 1e-6


def test_fires_when_the_untrained_encoder_wins() -> None:
    w = world()
    crippled = w["z_random"][:, :4].repeat(1, 8)
    r = random_encoder_control(crippled, w["z_random"], w["y"])
    assert "FAILED" in r.interpretation
    assert "untrained encoder scores higher" in r.interpretation


def test_the_random_baseline_is_not_trivially_weak() -> None:
    """If a random encoder scored ~0 the control would prove nothing; it does not."""
    w = world()
    r = random_encoder_control(w["z_trained"], w["z_random"], w["y"])
    assert r.baseline is not None and r.baseline > 0.1


def test_mismatched_subject_counts_are_rejected() -> None:
    w = world()
    with pytest.raises(ValueError, match="same subjects in the same order"):
        random_encoder_control(w["z_trained"], w["z_random"][:-1], w["y"])


def test_mismatched_target_count_is_rejected() -> None:
    w = world()
    with pytest.raises(ValueError, match="latent rows against"):
        random_encoder_control(w["z_trained"], w["z_random"], w["y"][:-1])


def test_binary_targets_are_scored_as_auroc() -> None:
    w = world()
    y_bin = (w["factor"] > 0).float()
    r = random_encoder_control(w["z_trained"], w["z_random"], y_bin)
    assert r.unit == "AUROC"
    assert r.detail["target"] == "binary"


def test_too_few_subjects_returns_no_verdict() -> None:
    w = world()
    r = random_encoder_control(w["z_trained"][:8], w["z_random"][:8], w["y"][:8])
    assert r.value is None and "too few subjects" in r.interpretation


# ----------------------------------------------------------------- unimodal ablation


def paired(seed: int = 1) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    f1, f2 = torch.randn(N, generator=g), torch.randn(N, generator=g)
    y = f1 + f2 + 0.2 * torch.randn(N, generator=g)  # needs BOTH
    za = torch.cat([f1.unsqueeze(1).repeat(1, 4), torch.randn(N, 12, generator=g)], 1)
    zb = torch.cat([f2.unsqueeze(1).repeat(1, 4), torch.randn(N, 12, generator=g)], 1)
    return torch.cat([za, zb], 1), {"im": za, "ehr_tab": zb}, y


def test_quiet_when_fusion_genuinely_helps() -> None:
    fused, mods, y = paired()
    r = unimodal_ablation(fused, mods, y)
    assert "FAILED" not in r.interpretation
    assert r.value is not None and r.baseline is not None and r.value > r.baseline
    assert set(r.detail["per_modality"]) == {"im", "ehr_tab"}


def test_fires_when_fusion_only_matches_its_best_modality() -> None:
    fused, mods, y = paired()
    r = unimodal_ablation(mods["ehr_tab"].clone(), mods, y)
    assert "FAILED" in r.interpretation
    assert "not carrying information beyond its best modality" in r.interpretation


def test_the_named_best_modality_is_the_highest_scoring_one() -> None:
    fused, mods, y = paired()
    r = unimodal_ablation(fused, mods, y)
    per = r.detail["per_modality"]
    assert r.detail["best_modality"] == max(per, key=lambda m: per[m])
    assert r.baseline == per[r.detail["best_modality"]]
    assert r.detail["best_modality"] in r.baseline_label


def test_ablation_rejects_a_modality_covering_other_subjects() -> None:
    fused, mods, y = paired()
    mods["im"] = mods["im"][:-1]
    with pytest.raises(ValueError, match="same subjects in order"):
        unimodal_ablation(fused, mods, y)


def test_ablation_needs_something_to_compare_against() -> None:
    fused, _, y = paired()
    with pytest.raises(ValueError, match="no unimodal latents"):
        unimodal_ablation(fused, {}, y)


# ------------------------------------------------------------- baseline provenance


def test_both_controls_declare_a_same_split_baseline() -> None:
    w = world()
    fused, mods, y = paired()
    for r in (
        random_encoder_control(w["z_trained"], w["z_random"], w["y"]),
        unimodal_ablation(fused, mods, y),
    ):
        assert r.baseline_tier == TIER_SAME_SPLIT
        assert r.baseline_source == "computed in this run"
        assert r.to_dict()["baseline_tier_label"] == "same split"


def test_existing_probes_declare_their_baseline_analytic() -> None:
    g = torch.Generator().manual_seed(3)
    sex = (torch.arange(64) % 2).float()
    z = torch.cat([sex.unsqueeze(1).repeat(1, 4), torch.randn(64, 12, generator=g)], 1)
    r = sex_probe(z, sex)
    assert r.baseline_tier == TIER_ANALYTIC
    assert r.to_dict()["baseline_tier_label"] == "analytic"


def test_a_published_baseline_must_cite_its_source() -> None:
    """An uncited literature number cannot be checked, so it cannot be constructed."""
    with pytest.raises(ValueError, match="must name its source"):
        BenchmarkResult("x", 0.8, "AUROC", baseline=0.75, baseline_tier=TIER_LITERATURE)


def test_a_cited_published_baseline_is_accepted() -> None:
    r = BenchmarkResult(
        "x",
        0.8,
        "AUROC",
        baseline=0.75,
        baseline_tier=TIER_LITERATURE,
        baseline_source="MedFuse, MLHC 2022, Table 2",
    )
    assert r.to_dict()["baseline_tier_label"] == "published"
    assert r.to_dict()["baseline_source"] == "MedFuse, MLHC 2022, Table 2"


def test_an_unknown_tier_is_rejected() -> None:
    with pytest.raises(ValueError, match="not one of"):
        BenchmarkResult("x", 0.8, "AUROC", baseline=0.5, baseline_tier=9)


def test_a_tier_without_a_baseline_is_rejected() -> None:
    with pytest.raises(ValueError, match="no baseline to qualify"):
        BenchmarkResult("x", 0.8, "AUROC", baseline_tier=TIER_EXTERNAL)


def test_tier_labels_cover_every_tier() -> None:
    assert sorted(TIER_LABELS) == [
        TIER_ANALYTIC,
        TIER_SAME_SPLIT,
        TIER_EXTERNAL,
        TIER_LITERATURE,
    ]
