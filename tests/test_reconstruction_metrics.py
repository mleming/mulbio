"""The reconstruction harness must measure held-out detail, not total error.

PSNR alone hides exactly the failure that matters here: most of a volume's energy is
low-frequency, so a blurred reconstruction scores well on PSNR while losing the fine
structure a brain-atrophy claim rests on. `detail_retention` band-passes both volumes
so the loss can be read at the feature size in question.
"""

from __future__ import annotations

import math

import torch

from mulbio.eval.reconstruction import (
    ReconstructionReport,
    detail_retention,
    evaluate_reconstruction,
    gaussian_blur,
    psnr,
)

FOV, GRID = 192.0, 32


def textured(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    lin = torch.linspace(-1, 1, GRID)
    zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")
    base = torch.sigmoid((0.8 - torch.sqrt(xx**2 + yy**2 + zz**2)) * 7.0)
    fine = torch.sin(8 * torch.pi * xx) * torch.cos(8 * torch.pi * yy)
    return (base + 0.3 * fine + 0.02 * torch.randn(GRID, GRID, GRID, generator=g)).view(
        1, 1, GRID, GRID, GRID
    )


def test_psnr_is_infinite_for_an_exact_match() -> None:
    v = textured()
    assert psnr(v, v) == float("inf")


def test_psnr_falls_as_error_grows() -> None:
    v = textured()
    near = v + 0.01 * torch.randn_like(v)
    far = v + 0.10 * torch.randn_like(v)
    assert psnr(near, v) > psnr(far, v)


def test_blur_preserves_shape_and_mass() -> None:
    v = textured()
    b = gaussian_blur(v, 1.5)
    assert b.shape == v.shape
    assert math.isclose(b.mean().item(), v.mean().item(), abs_tol=2e-2)


def test_zero_sigma_is_a_no_op() -> None:
    v = textured()
    assert torch.equal(gaussian_blur(v, 0.0), v)


def test_retention_is_one_for_an_exact_match() -> None:
    v = textured()
    assert detail_retention(v, v, 24.0, FOV, GRID) == 1.0


def test_retention_falls_for_a_blurred_reconstruction() -> None:
    """The case PSNR is bad at catching.

    Asserted at 12 mm, two voxels at this grid, because that is where a sigma-2 blur
    actually bites: at 24 mm (four voxels) the same blur removes only ~14%, which is
    the physically correct answer and would make a weak test.
    """
    v = textured()
    blurred = gaussian_blur(v, 2.0)
    assert detail_retention(blurred, v, 12.0, FOV, GRID) < 0.5


def test_retention_is_worse_at_finer_scales() -> None:
    """Blur removes small structure first; the metric must show that ordering."""
    v = textured()
    blurred = gaussian_blur(v, 2.0)
    coarse = detail_retention(blurred, v, 48.0, FOV, GRID)
    fine = detail_retention(blurred, v, 12.0, FOV, GRID)
    assert (
        coarse > fine
    ), f"coarse {coarse:.3f} should survive better than fine {fine:.3f}"


def test_the_harness_trains_and_scores_on_held_out_volumes() -> None:
    train = torch.cat([textured(s) for s in range(3)])
    test = torch.cat([textured(s) for s in range(10, 12)])

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c = torch.nn.Conv3d(1, 1, 3, padding=1)

        def forward(self, v: torch.Tensor) -> torch.Tensor:
            return self.c(v)

    report = evaluate_reconstruction(
        build=Tiny,
        step=lambda m, v: torch.nn.functional.mse_loss(m(v), v),
        reconstruct=lambda m, v: m(v),
        train_vols=train,
        test_vols=test,
        label="tiny",
        steps=5,
        feature_scales_mm=(24.0,),
        fov_mm=FOV,
    )
    assert report.n_train == 3 and report.n_test == 2
    assert math.isfinite(report.psnr_db)
    assert 24.0 in report.retention


def test_the_gate_needs_both_psnr_and_retention() -> None:
    good = ReconstructionReport("x", 10, 2, psnr_db=40.0, retention={6.0: 0.95})
    weak_psnr = ReconstructionReport("x", 10, 2, psnr_db=20.0, retention={6.0: 0.95})
    weak_detail = ReconstructionReport("x", 10, 2, psnr_db=40.0, retention={6.0: 0.40})
    assert good.meets(35.0, 0.90, 6.0)
    assert not weak_psnr.meets(35.0, 0.90, 6.0), "passed on retention alone"
    assert not weak_detail.meets(
        35.0, 0.90, 6.0
    ), "passed on PSNR alone -- the blur case"


def test_the_gate_fails_closed_without_retention_data() -> None:
    assert not ReconstructionReport("x", 1, 1, psnr_db=99.0).meets()
