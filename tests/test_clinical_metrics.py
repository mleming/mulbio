"""Known-answer tests for the clinical readout metrics."""

from __future__ import annotations

import math

import torch

from mulbio.eval.clinical import auroc as auroc_fn
from mulbio.eval.clinical import (
    brier_score,
    calibration_curve,
    concordance_index,
    crossmodal_probe_matrix,
    expected_calibration_error,
    linear_probe,
    psnr,
    r2_score,
    ssim,
)


def test_r2_perfect_and_mean_baseline() -> None:
    y = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert r2_score(y, y) == 1.0
    assert abs(r2_score(y, torch.full_like(y, float(y.mean())))) < 1e-12
    assert r2_score(y, torch.zeros_like(y)) < 0.0  # worse than predicting the mean


def test_auroc_separable_and_random() -> None:
    y = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert auroc_fn(y, torch.tensor([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc_fn(y, torch.tensor([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert abs(auroc_fn(y, torch.tensor([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-9
    assert (
        auroc_fn(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0])) is None
    )


def test_linear_probe_recovers_a_planted_linear_signal() -> None:
    torch.manual_seed(0)
    z = torch.randn(400, 8)
    w = torch.randn(8)
    y = z @ w
    res = linear_probe(z[:300], y[:300], z[300:], y[300:], ridge=1e-6)
    assert res.r2 > 0.99, res
    assert res.n_train == 300 and res.n_test == 100

    noise = torch.randn(400)
    res_noise = linear_probe(z[:300], noise[:300], z[300:], noise[300:], ridge=1.0)
    assert res_noise.r2 < 0.3, "a probe on unrelated noise must not score well"


def test_crossmodal_matrix_isolates_the_informative_modality() -> None:
    """Only the modality carrying a factor should score on the variable it drives."""
    torch.manual_seed(0)
    n = 400
    genetic = torch.randn(n)
    age = torch.randn(n)
    z_gen = torch.stack([genetic, torch.randn(n) * 0.1], dim=1)
    z_im = torch.stack([age, torch.randn(n) * 0.1], dim=1)
    tr, te = slice(0, 300), slice(300, n)

    m = crossmodal_probe_matrix(
        {"gen": z_gen[tr], "im": z_im[tr]},
        {"gen": z_gen[te], "im": z_im[te]},
        {"polygenic_risk": genetic[tr], "brain_age": age[tr]},
        {"polygenic_risk": genetic[te], "brain_age": age[te]},
        ridge=1e-4,
    )
    assert m["gen"]["polygenic_risk"].r2 > 0.95
    assert m["gen"]["brain_age"].r2 < 0.2
    assert m["im"]["brain_age"].r2 > 0.95
    assert m["im"]["polygenic_risk"].r2 < 0.2


def test_psnr_and_ssim_at_identity_and_under_noise() -> None:
    torch.manual_seed(0)
    vol = torch.rand(1, 1, 16, 16, 16)
    assert math.isinf(psnr(vol, vol))
    assert abs(ssim(vol, vol) - 1.0) < 1e-6

    noisy = (vol + torch.randn_like(vol) * 0.25).clamp(0, 1)
    worse = (vol + torch.randn_like(vol) * 0.75).clamp(0, 1)
    assert psnr(vol, noisy) > psnr(vol, worse)
    assert ssim(vol, noisy) > ssim(vol, worse)


def test_concordance_index_ordering() -> None:
    times = torch.tensor([1.0, 2.0, 3.0, 4.0])
    obs = torch.ones(4)
    # Risk strictly decreasing with survival time -> perfect concordance.
    assert concordance_index(torch.tensor([4.0, 3.0, 2.0, 1.0]), times, obs) == 1.0
    assert concordance_index(torch.tensor([1.0, 2.0, 3.0, 4.0]), times, obs) == 0.0
    assert abs(concordance_index(torch.ones(4), times, obs) - 0.5) < 1e-9
    # Fully censored cohort has no comparable pair.
    assert (
        concordance_index(torch.tensor([4.0, 3.0, 2.0, 1.0]), times, torch.zeros(4))
        == 0.5
    )


def test_brier_rewards_a_confident_correct_curve() -> None:
    n_bins = 6
    times = torch.tensor([2.0, 5.0, 5.0, 1.0])
    obs = torch.tensor([1.0, 0.0, 0.0, 1.0])
    good = torch.zeros(4, n_bins)
    good[0, :] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    good[3, :] = 0.0
    good[1, :] = 1.0
    good[2, :] = 1.0
    bad = 1.0 - good
    k = 2
    assert brier_score(good, times, obs, k) < brier_score(bad, times, obs, k)


def test_calibration_curve_and_ece() -> None:
    p = torch.tensor([0.05, 0.1, 0.9, 0.95])
    y = torch.tensor([0.0, 0.0, 1.0, 1.0])
    mp, obs, counts = calibration_curve(p, y, n_bins=4)
    assert sum(counts) == 4
    assert all(0.0 <= v <= 1.0 for v in mp + obs)
    assert expected_calibration_error(p, y, n_bins=4) < 0.12
    # A systematically overconfident predictor must score worse.
    assert expected_calibration_error(torch.full((4,), 0.99), y, n_bins=4) > 0.4
