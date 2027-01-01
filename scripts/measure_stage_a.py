#!/usr/bin/env python3
"""Stage-A gate: is a spatial latent worth building a diffusion head on?

Scoping a latent-diffusion imaging head put the risk in one place. `ImagingLatentCVAE`
compresses a volume to a VECTOR -- 288 numbers at the defaults, 7,282:1 at 128^3 --
and that ceiling is invisible when fitting one subject, because the decoder's weights
memorise it. It appears as the cohort grows and per-subject detail has to travel
through the bottleneck.

This script measures whether replacing the vector bottleneck with a spatial one
(`ImagingSpatialAutoencoder`, 16:1) changes that, BEFORE the weeks that a diffusion
UNet, a 3D perceptual loss and two training stages would cost. Both architectures are
trained by the same procedure on the same volumes and measured on the same held-out
subjects.

The gate: >= 35 dB PSNR and >= 90% detail retention at 6 mm on held-out subjects. If a
spatial latent cannot clear that, stage B will not rescue it.

Run:
    python3 scripts/measure_stage_a.py --grid 32 --n-train 24 --n-test 8 --steps 400
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mulbio.eval.reconstruction import (  # noqa: E402
    ReconstructionReport,
    evaluate_reconstruction,
)
from mulbio.models.cvae_decoders import ImagingLatentCVAE  # noqa: E402
from mulbio.models.spatial_autoencoder import (  # noqa: E402
    ImagingSpatialAutoencoder,
    SpatialSharpnessLoss,
)

FOV_MM = 192.0
SCALES_MM = (24.0, 12.0, 6.0, 3.0)


def phantom_cohort(n: int, grid: int, seed: int = 0) -> torch.Tensor:
    """`n` distinct anatomies with structure at every scale the report measures.

    Per subject: a different ventricle size, a different cortical-ripple phase, and a
    different asymmetry. Detail is planted at each of SCALES_MM so retention can be
    read at the feature size that matters rather than inferred from PSNR.
    """
    lin = torch.linspace(-1, 1, grid)
    zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")
    vols = []
    for k in range(n):
        g = torch.Generator().manual_seed(seed * 100003 + k)
        rnd = lambda gen=g: float(torch.rand(1, generator=gen))  # noqa: E731
        squash = 1.0 + 0.25 * (rnd() - 0.5)
        r = torch.sqrt(xx**2 + (yy * squash) ** 2 + (zz * 1.15) ** 2)
        brain = torch.sigmoid((0.82 - r) * 7.0)
        ventricle = torch.sigmoid((0.18 + 0.12 * rnd() - r) * 14.0)
        vol = brain - 0.45 * ventricle
        cortex = r < 0.82
        for mm in SCALES_MM:
            cycles = FOV_MM / mm
            ph = 6.283 * rnd()
            amp = 0.10 + 0.08 * rnd()
            vol = (
                vol
                + amp
                * torch.sin(cycles * torch.pi * xx + ph)
                * torch.cos(cycles * torch.pi * yy + ph)
                * cortex
            )
        vols.append(vol)
    return torch.stack(vols).unsqueeze(1)


def jepa_stand_in(vols: torch.Tensor, dim: int, seed: int = 0) -> torch.Tensor:
    """An informative per-subject embedding, as a trained JEPA trunk would supply.

    A random vector would cripple the conditional CVAE unfairly -- in the real pipeline
    `z_jepa` describes the subject. This is a fixed random projection of a coarse view
    of each volume: deterministic, carries real per-subject information, and is built
    the same way for held-out subjects.
    """
    g = torch.Generator().manual_seed(seed)
    coarse = torch.nn.functional.adaptive_avg_pool3d(vols, 8).flatten(1)
    proj = torch.randn(coarse.shape[1], dim, generator=g) / coarse.shape[1] ** 0.5
    z = coarse @ proj
    return (z - z.mean(0)) / (z.std(0) + 1e-6)


def measurable_scales(grid: int) -> tuple[list[float], list[float]]:
    """Split SCALES_MM into what this grid can resolve and what it cannot.

    A feature below twice the voxel size is past Nyquist: the number a retention metric
    would return for it describes aliasing, not reconstruction, and reporting it would
    be the same silent-resolution-loss mistake one level up.
    """
    nyquist_mm = 2.0 * FOV_MM / grid
    return (
        [mm for mm in SCALES_MM if mm >= nyquist_mm],
        [mm for mm in SCALES_MM if mm < nyquist_mm],
    )


def _sharpness_step(sharp: SpatialSharpnessLoss):
    """Train the AE under the stage-3A composite instead of a bare pixel MSE.

    `SpatialSharpnessLoss` carries its own L1 and MSE terms, so the AE's own
    reconstruction loss is NOT added on top -- that would double-count the pixel
    term and quietly dilute the perceptual one. The KL is kept, at the model's own
    weight, because it is the only part of `forward()` the composite does not cover.
    """

    def step(model, vols):
        out = model(vols)
        return sharp(out.reconstruction, vols).loss + model.kl_weight * out.kl_loss

    return step


def run(
    grid: int,
    n_train: int,
    n_test: int,
    steps: int,
    seed: int,
    base_ch: int = 32,
    sharpness: bool = False,
) -> list[ReconstructionReport]:
    train = phantom_cohort(n_train, grid, seed=seed)
    test = phantom_cohort(n_test, grid, seed=seed + 7919)
    jepa_dim, nuisance_dim = 256, 32
    z_train = jepa_stand_in(train, jepa_dim, seed=seed)
    z_test = jepa_stand_in(test, jepa_dim, seed=seed)

    scales, _ = measurable_scales(grid)
    reports = []
    cvae_latent = jepa_dim + nuisance_dim
    reports.append(
        evaluate_reconstruction(
            build=lambda: ImagingLatentCVAE(
                spatial_dims=3,
                base_grid=grid,
                jepa_dim=jepa_dim,
                nuisance_dim=nuisance_dim,
                base_ch=base_ch,
            ),
            step=lambda m, v: cast(Any, m).forward_elbo(v, z_train).loss,
            reconstruct=lambda m, v: cast(Any, m)
            .forward_elbo(v, z_test)
            .reconstruction.view_as(v),
            train_vols=train,
            test_vols=test,
            label="vector bottleneck (ImagingLatentCVAE)",
            steps=steps,
            feature_scales_mm=scales,
            fov_mm=FOV_MM,
            seed=seed,
            compression=grid**3 / cvae_latent,
        )
    )
    ae = ImagingSpatialAutoencoder(spatial_dims=3)
    reports.append(
        evaluate_reconstruction(
            build=lambda: ImagingSpatialAutoencoder(spatial_dims=3, base_ch=base_ch),
            step=lambda m, v: m(v).loss,
            reconstruct=lambda m, v: m(v).reconstruction,
            train_vols=train,
            test_vols=test,
            label="spatial latent, pixel MSE + KL",
            steps=steps,
            feature_scales_mm=scales,
            fov_mm=FOV_MM,
            seed=seed,
            compression=ae.compression_ratio((grid,) * 3),
        )
    )
    if sharpness:
        # A pixel loss returns the conditional mean and blurs at any capacity, so the
        # capacity change alone was never expected to be sufficient. This row is the
        # one that decides whether stage B is worth building.
        sharp = SpatialSharpnessLoss()
        reports.append(
            evaluate_reconstruction(
                build=lambda: ImagingSpatialAutoencoder(
                    spatial_dims=3, base_ch=base_ch
                ),
                step=_sharpness_step(sharp),
                reconstruct=lambda m, v: m(v).reconstruction,
                train_vols=train,
                test_vols=test,
                label="spatial latent + sharpness losses",
                steps=steps,
                feature_scales_mm=scales,
                fov_mm=FOV_MM,
                seed=seed,
                compression=ae.compression_ratio((grid,) * 3),
            )
        )
    return reports


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--grid", type=int, default=32)
    p.add_argument("--n-train", type=int, default=24)
    p.add_argument("--n-test", type=int, default=8)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument(
        "--sharpness",
        action="store_true",
        help="Also train a row under SpatialSharpnessLoss (2.5D perceptual, "
        "3D edge, multi-scale band) instead of a bare pixel MSE.",
    )
    p.add_argument(
        "--base-ch",
        type=int,
        default=32,
        help="Channel width. Lower it to fit a CPU; raise it on a GPU.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-psnr", type=float, default=35.0)
    p.add_argument("--min-retention", type=float, default=0.90)
    p.add_argument("--gate-mm", type=float, default=6.0)
    args = p.parse_args()

    reports = run(
        args.grid,
        args.n_train,
        args.n_test,
        args.steps,
        args.seed,
        args.base_ch,
        sharpness=args.sharpness,
    )
    scales, unmeasurable = measurable_scales(args.grid)
    head = f"{'architecture':<44}{'compress':>10}{'PSNR':>9}" + "".join(
        f"{str(int(mm)) + 'mm':>8}" for mm in scales
    )
    print(
        f"\n  held-out reconstruction: {args.n_train} train / {args.n_test} test "
        f"subjects at {args.grid}^3, {args.steps} steps\n"
    )
    print("  " + head)
    print("  " + "-" * len(head))
    for r in reports:
        row = f"{r.label:<44}{(f'{r.compression:,.0f}:1'):>10}{r.psnr_db:>8.1f}dB"
        row += "".join(f"{r.retention[mm]:>8.2f}" for mm in scales)
        print("  " + row)
    print()
    if unmeasurable:
        print(
            f"  NOTE: at {args.grid}^3 a voxel is {FOV_MM / args.grid:.1f} mm, so "
            f"{', '.join(f'{m:.0f} mm' for m in unmeasurable)} is past Nyquist and is"
        )
        print("        not reported: a number there would describe aliasing, not")
        print(
            f"        reconstruction. Use --grid {int(2 * FOV_MM / min(SCALES_MM))} "
            "to measure every scale, which needs a GPU."
        )
        print()
    # The vector bottleneck is a FIXED number of numbers, so its compression ratio
    # falls with the grid. At a small grid it is barely a bottleneck at all and the
    # comparison does not test the premise, however clean the table looks.
    cvae_here = args.grid**3 / (256 + 32)
    cvae_native = 128**3 / (256 + 32)
    if cvae_here < 0.1 * cvae_native:
        print(
            f"  WARNING: at {args.grid}^3 the vector bottleneck compresses only "
            f"{cvae_here:,.0f}:1, against {cvae_native:,.0f}:1 at the 128^3 the ETL"
        )
        print(
            "        stores. Its 288 numbers are not under pressure at this scale, so"
        )
        print(
            "        this run does NOT decide anything: it exercises the harness. The"
        )
        print(
            "        capacity gap the spatial latent exists to close "
            f"({cvae_native / 16:,.0f}x at 128^3) is"
        )
        print(
            f"        only {cvae_here / 16:,.0f}x here. Re-run with --grid 128 on a GPU to decide."
        )
        print()
    # The sharpness terms exist to hold 3-6 mm cortical structure. If the grid cannot
    # resolve that, their row is measuring something else entirely and must not be read
    # as a verdict on them.
    if args.sharpness and min(SCALES_MM) < 2.0 * FOV_MM / args.grid:
        finest = min(scales) if scales else float("nan")
        print(
            f"  WARNING: --sharpness was requested, but at {args.grid}^3 the finest "
            f"measurable scale is {finest:.0f} mm."
        )
        print(
            "        Those terms target 3-6 mm cortical detail, which is past Nyquist"
        )
        print(
            "        here, so this run cannot evaluate what they are for. The numbers"
        )
        print("        below say nothing about whether they help.")
        print()
    gate = f">= {args.min_psnr:.0f} dB and >= {args.min_retention:.0%} at {args.gate_mm:.0f} mm"
    print(f"  gate: {gate}")
    for r in reports:
        ok = r.meets(args.min_psnr, args.min_retention, args.gate_mm)
        print(f"    {'PASS' if ok else 'FAIL'}  {r.label}")
    if args.gate_mm not in scales:
        print(
            f"    (the {args.gate_mm:.0f} mm gate is not measurable at this grid; "
            f"falling back to {max(scales):.0f} mm)"
        )
        args.gate_mm = max(scales)
    spatial = reports[-1]
    print()
    if spatial.meets(args.min_psnr, args.min_retention, args.gate_mm):
        print(
            "  -> the best spatial-latent row clears the gate; stage B is worth building."
        )
    elif args.sharpness:
        print("  -> the best spatial-latent row does NOT clear the gate, with the")
        print("     sharpness terms already applied. Either the grid is too coarse to")
        print("     measure them (see any warning above) or stage A needs more than a")
        print("     perceptual loss before stage B can help.")
    else:
        print("  -> a spatial latent does NOT clear the gate on its own. Re-run with")
        print("     --sharpness before concluding anything: a bare pixel loss returns")
        print("     the conditional mean and blurs at any capacity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
