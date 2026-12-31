"""
Benchmarks are only worth shipping if they move when the thing they measure moves.
Each test plants a known structure and asserts the benchmark reports it, and -
more importantly - asserts it does NOT report it when the structure is absent.
"""

from __future__ import annotations

import torch

from mulbio.eval.benchmarks import (
    brain_age_probe,
    identity_at_zero,
    leave_one_cohort_out,
    multistep_additivity,
    persistence_skill,
    sex_probe,
    site_probe,
    time_reversal_consistency,
)

N, D = 400, 32


def _latent_encoding(signal: torch.Tensor, strength: float = 3.0) -> torch.Tensor:
    torch.manual_seed(0)
    z = torch.randn(N, D)
    z[:, 0] += strength * signal
    return z


def test_sex_probe_separates_signal_from_noise() -> None:
    torch.manual_seed(0)
    sex = (torch.rand(N) > 0.5).float()
    assert sex_probe(_latent_encoding(sex), sex).value > 0.9
    assert (
        sex_probe(torch.randn(N, D), sex).value < 0.7
    ), "noise must not pass the floor"


def test_sex_probe_flags_a_failing_encoder() -> None:
    torch.manual_seed(1)
    sex = (torch.rand(N) > 0.5).float()
    assert "below the floor" in sex_probe(torch.randn(N, D), sex).interpretation


def test_site_probe_treats_high_accuracy_as_the_bad_outcome() -> None:
    torch.manual_seed(0)
    sites = [f"site{i % 4}" for i in range(N)]
    idx = torch.tensor([i % 4 for i in range(N)])
    confounded = torch.randn(N, D) * 0.3
    confounded[torch.arange(N), idx] += 5.0

    bad = site_probe(confounded, sites)
    assert bad.higher_is_better is False
    assert bad.value > 0.9
    assert "confounded" in bad.interpretation

    clean = site_probe(torch.randn(N, D), sites)
    assert "confounded" not in clean.interpretation


def test_site_probe_scores_against_majority_not_uniform_chance() -> None:
    """An imbalanced cohort must not look confounded purely from imbalance."""
    torch.manual_seed(0)
    sites = ["dominant"] * 360 + ["rare"] * 40
    res = site_probe(torch.randn(N, D), sites)
    assert res.baseline > 0.8, "baseline should track the majority class"
    assert res.detail["excess_over_majority"] < 0.25


def test_brain_age_probe_is_scored_against_predicting_the_mean() -> None:
    torch.manual_seed(0)
    age = torch.rand(N) * 60 + 20
    good = brain_age_probe(_latent_encoding(age / 10.0), age)
    assert good.value < good.baseline and "beats" in good.interpretation
    flat = brain_age_probe(torch.randn(N, D), age)
    assert flat.value >= flat.baseline * 0.8, "a flat latent cannot beat the mean"


def test_identity_at_zero_catches_zeroed_dynamics() -> None:
    """
    The failure that matters: `run_smoke_e2e` zero-inits all of `world_dynamics`,
    so dt=0 is exact while NOTHING moves at any horizon. Both arms below have a
    zero identity residual; only one is a real model.
    """
    z = torch.randn(64, D)
    working = identity_at_zero(lambda zz, dt: zz + 0.05 * dt * torch.ones_like(zz), z)
    zeroed = identity_at_zero(lambda zz, dt: zz, z)

    assert (
        working.value < 1e-6 and zeroed.value < 1e-6
    ), "both pass the naive identity check"
    assert zeroed.detail["degenerate"] is True
    assert working.detail["degenerate"] is False
    assert "DEGENERATE" in zeroed.interpretation


def test_identity_at_zero_flags_a_violated_identity() -> None:
    """
    The third case, and the one the real model hits: rollout(z, 0) does NOT return z.
    `rollout_trajectory` adds world_dynamics([z, dt]) to z and nothing forces that
    term to vanish at dt=0, so the identity holds only by luck.
    """
    z = torch.randn(64, D)
    violated = identity_at_zero(
        lambda zz, dt: torch.nn.functional.normalize(
            zz + 0.3 * torch.ones_like(zz), dim=-1
        ),
        z,
    )
    assert violated.value > 0.1
    assert violated.detail["identity_violated"] is True
    assert violated.detail["degenerate"] is False
    assert "IDENTITY VIOLATED" in violated.interpretation


def test_identity_verdicts_are_mutually_exclusive() -> None:
    z = torch.randn(64, D)
    good = identity_at_zero(lambda zz, dt: zz + 0.05 * dt * torch.ones_like(zz), z)
    assert (
        good.detail["identity_violated"] is False and good.detail["degenerate"] is False
    )


def test_additivity_separates_composable_from_non_composable_dynamics() -> None:
    z = torch.randn(64, D)
    additive = multistep_additivity(
        lambda zz, dt: zz + 0.05 * dt * torch.ones_like(zz), z
    )
    nonadd = multistep_additivity(lambda zz, dt: zz + 0.3 * dt * torch.tanh(zz * dt), z)
    assert additive.value < 1e-4
    assert nonadd.value > additive.value


def test_time_reversal_closes_for_invertible_dynamics() -> None:
    z = torch.randn(64, D)
    assert (
        time_reversal_consistency(
            lambda zz, dt: zz + 0.05 * dt * torch.ones_like(zz), z
        ).value
        < 1e-4
    )


def test_persistence_skill_is_zero_for_a_no_op_rollout() -> None:
    torch.manual_seed(0)
    ctx = torch.randn(N, D)
    true = ctx + torch.randn(N, D) * 0.5
    assert abs(persistence_skill(ctx.clone(), true, ctx).value) < 1e-6
    assert persistence_skill(ctx + (true - ctx) * 0.8, true, ctx).value > 0.5


def test_leave_one_cohort_out_holds_out_each_cohort() -> None:
    torch.manual_seed(0)
    age = torch.rand(N) * 60 + 20
    cohorts = ["adni"] * 150 + ["oasis"] * 150 + ["abide"] * 100
    results = leave_one_cohort_out(_latent_encoding(age / 10.0), age, cohorts)
    assert {r.detail["held_out"] for r in results} == {"adni", "oasis", "abide"}
    assert all(r.n > 0 and r.value is not None for r in results)


def test_benchmarks_degrade_to_none_rather_than_crashing_on_tiny_input() -> None:
    tiny = torch.randn(4, D)
    assert sex_probe(tiny, torch.tensor([0.0, 1.0, 0.0, 1.0])).value is None
    assert site_probe(tiny, ["a", "b", "a", "b"]).value is None
    assert brain_age_probe(tiny, torch.rand(4) * 50).value is None


def test_result_skill_is_signed_so_positive_is_always_better() -> None:
    torch.manual_seed(0)
    age = torch.rand(N) * 60 + 20
    mae = brain_age_probe(_latent_encoding(age / 10.0), age)
    assert (
        mae.higher_is_better is False and mae.skill > 0
    ), "lower MAE must give positive skill"
