"""Does a decoder keep per-subject detail at cohort scale, on subjects it never saw?

Reconstruction quality measured on training subjects says almost nothing here: fitting
a single volume reaches 37.7 dB through a 288-number bottleneck, because the decoder's
own weights memorise it. The question is whether per-subject detail survives the
bottleneck for a subject the decoder has not met, and how that degrades as the cohort
grows. Everything here therefore evaluates on a held-out split.

PSNR alone is also not enough. A blurred reconstruction scores well on PSNR while
losing exactly the fine structure a brain-atrophy claim rests on, because most of a
volume's energy is in its low frequencies. `detail_retention` band-passes both volumes
and reports what fraction of each band's amplitude survived, so the loss can be read
at the feature size that matters (cortical thickness is ~3 mm; sulcal folding ~6 mm).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

__all__ = [
    "ReconstructionReport",
    "detail_retention",
    "evaluate_reconstruction",
    "gaussian_blur",
    "psnr",
]


@dataclass
class ReconstructionReport:
    """What a decoder kept, on subjects it never trained on."""

    label: str
    n_train: int
    n_test: int
    psnr_db: float
    retention: dict[float, float] = field(default_factory=dict)
    compression: float | None = None

    def meets(
        self,
        min_psnr_db: float = 35.0,
        min_retention: float = 0.90,
        at_mm: float | None = None,
    ) -> bool:
        """The stage-A gate: enough PSNR AND enough detail at the scale that matters."""
        if self.psnr_db < min_psnr_db:
            return False
        if not self.retention:
            return False
        scale = at_mm if at_mm is not None else min(self.retention)
        return self.retention.get(scale, 0.0) >= min_retention


def psnr(recon: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(recon, target).item()
    if mse <= 0.0:
        return float("inf")
    rng = (target.max() - target.min()).item()
    if rng <= 0.0:
        return float("nan")
    return 10.0 * math.log10(rng * rng / mse)


def gaussian_blur(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur over the spatial dims of `(B, C, ...)`."""
    if sigma <= 0.0:
        return vol
    spatial = vol.dim() - 2
    radius = max(1, int(3.0 * sigma))
    x = torch.arange(-radius, radius + 1, device=vol.device, dtype=vol.dtype)
    k = torch.exp(-(x**2) / (2.0 * sigma * sigma))
    k = k / k.sum()
    conv = F.conv3d if spatial == 3 else F.conv2d
    ch = vol.shape[1]
    out = vol
    for axis in range(spatial):
        shape = [1, 1] + [1] * spatial
        shape[2 + axis] = k.numel()
        kernel = k.view(shape).expand(ch, 1, *shape[2:])
        pad = [0] * (2 * spatial)
        pad[2 * (spatial - 1 - axis)] = radius
        pad[2 * (spatial - 1 - axis) + 1] = radius
        out = conv(F.pad(out, pad, mode="replicate"), kernel, groups=ch)
    return out


def detail_retention(
    recon: torch.Tensor,
    target: torch.Tensor,
    feature_mm: float,
    fov_mm: float,
    grid: int,
) -> float:
    """Fraction of `target`'s detail amplitude at `feature_mm` that `recon` kept.

    Both volumes are band-passed with a difference of Gaussians centred on the
    requested feature size, so this is a statement about one spatial scale rather than
    about total error. 1.0 is perfect; a blurred reconstruction tends to zero as the
    feature size falls.
    """
    mm_per_voxel = fov_mm / grid
    sigma = max(0.5, feature_mm / (2.0 * mm_per_voxel))
    def band(v: torch.Tensor) -> torch.Tensor:
        return gaussian_blur(v, sigma * 0.5) - gaussian_blur(v, sigma * 2.0)
    t_band, r_band = band(target), band(recon)
    denom = t_band.std().item()
    if denom <= 1e-12:
        return float("nan")
    return r_band.std().item() / denom


def evaluate_reconstruction(
    build: Callable[[], torch.nn.Module],
    step: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor],
    reconstruct: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor],
    train_vols: torch.Tensor,
    test_vols: torch.Tensor,
    label: str,
    steps: int = 400,
    lr: float = 2e-3,
    feature_scales_mm: Sequence[float] = (24.0, 12.0, 6.0, 3.0),
    fov_mm: float = 192.0,
    seed: int = 0,
    compression: float | None = None,
) -> ReconstructionReport:
    """Train on `train_vols`, then measure on `test_vols`, which it never saw.

    `build` makes a fresh model, `step` returns the training loss for a batch, and
    `reconstruct` returns a reconstruction under `no_grad`. Passing these in keeps the
    harness architecture-agnostic, so a vector bottleneck and a spatial one are
    measured by exactly the same procedure.
    """
    torch.manual_seed(seed)
    model = build()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        step(model, train_vols).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        recon = reconstruct(model, test_vols)
    grid = int(test_vols.shape[-1])
    return ReconstructionReport(
        label=label,
        n_train=int(train_vols.shape[0]),
        n_test=int(test_vols.shape[0]),
        psnr_db=psnr(recon, test_vols),
        retention={
            mm: detail_retention(recon, test_vols, mm, fov_mm, grid)
            for mm in feature_scales_mm
        },
        compression=compression,
    )
