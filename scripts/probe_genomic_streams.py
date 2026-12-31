#!/usr/bin/env python3
"""Report which of `GenomicJEPA`'s input streams transports the signal.

The genomic trunk sums three per-element channels -- Set-BPE token IDs, NTv3
functional deltas and dosage -- plus a fourth implicit one, set occupancy. This
asks which of them the pooled embedding actually depends on, by planting a factor
in one stream at a time with occupancy held fixed, then ablating each.

Two results this exists to keep visible:

  * NTv3 deltas are a deterministic function of (ref, alt), so they encode allele
    identity and are redundant with token IDs. Dropping either alone can cost
    nothing while dropping both destroys the signal -- read the joint row.
  * A trunk can carry a factor at full fidelity and emit it at a scale near zero.
    `output std` is printed beside R^2 for that reason: `ModalityFusionBlock`
    mixes modalities in their native scale, so an unscaled trunk is ignored
    downstream however informative it is.

Usage:
    python scripts/probe_genomic_streams.py
    python scripts/probe_genomic_streams.py --steps 400 --seeds 3 --losses
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(REPO_SRC) not in sys.path:  # allow running without an editable install
    sys.path.insert(0, str(REPO_SRC))

import torch  # noqa: E402

from mulbio.eval.genomic_streams import (  # noqa: E402
    STREAMS,
    build_controlled_cohort,
    attribution,
    decompose_losses,
    fit_trunk,
    stochastic_views,
)
from mulbio.device import (
    configure_backend,
    describe_device,
    resolve_device,
)  # noqa: E402
from mulbio.models.genomic_jepa import GenomicJEPA  # noqa: E402

STREAM_LABELS = {"ids": "token IDs", "ntv3": "NTv3 deltas", "dosage": "dosage"}


def _model(seed: int, ntv3_dim: int, vocab_size: int) -> GenomicJEPA:
    torch.manual_seed(seed)
    return GenomicJEPA(
        embed_dim=64,
        block_size=16,
        num_heads=4,
        depth=2,
        predictor_depth=1,
        vocab_size=vocab_size,
        ntv3_dim=ntv3_dim,
        num_window_set_queries=2,
        num_global_set_tokens=2,
    )


def run_attribution(args: argparse.Namespace) -> None:
    print("=" * 78)
    print("STREAM ATTRIBUTION  (occupancy identical across subjects)")
    print("=" * 78)
    for signal in STREAMS:
        full: list[float] = []
        std: list[float] = []
        joint: list[float] = []
        lost: dict[str, list[float]] = {s: [] for s in STREAMS}
        disp: dict[str, list[float]] = {s: [] for s in STREAMS}

        for seed in range(args.seeds):
            cohort = build_controlled_cohort(
                args.subjects, signal=signal, seed=seed, ntv3_dim=args.ntv3_dim
            ).to(args.resolved_device)
            model = _model(seed, args.ntv3_dim, args.vocab_size).to(
                args.resolved_device
            )
            fit_trunk(model, cohort, steps=args.steps, seed=seed)
            result = attribution(model, cohort)
            full.append(result.r2_full)
            std.append(result.output_std)
            joint.append(result.r2_without_ids_and_ntv3)
            for stream in STREAMS:
                lost[stream].append(result.r2_lost(stream))
                disp[stream].append(result.displacement[stream])

        mean = statistics.fmean
        # Displacement is reported in units of the latent's own spread, so it says
        # nothing once that spread has collapsed -- print it only when it means something.
        collapsed = mean(std) < 1e-6
        print(
            f"\n  factor planted in {signal.upper():<8} recovered R^2 {mean(full):+.3f}"
            f"   output std {mean(std):.5f}"
        )
        print(f"    {'stream removed':<18}{'z displacement':>16}{'R^2 lost':>11}")
        for stream in STREAMS:
            shown = "--" if collapsed else f"{mean(disp[stream]):.3f}"
            print(
                f"    {STREAM_LABELS[stream]:<18}{shown:>16}{mean(lost[stream]):>+11.3f}"
            )
        print(f"    {'IDs AND NTv3':<18}{'':>16}{mean(full) - mean(joint):>+11.3f}")
        if collapsed:
            print(
                "    NOTE: the latent has collapsed to a near-constant, so displacement is "
                "undefined and R^2 is not meaningful here."
            )
        elif mean(std) < 1e-3 and mean(full) > 0.5:
            print(
                "    NOTE: informative but near-constant -- fusion mixes in native scale "
                "and will ignore this trunk."
            )


def run_losses(args: argparse.Namespace) -> None:
    print()
    print("=" * 78)
    print("PRETRAINING LOSS TERMS")
    print("=" * 78)
    rows: dict[str, list[float]] = {}
    for seed in range(args.seeds):
        cohort = build_controlled_cohort(
            args.subjects, signal="dosage", seed=seed, ntv3_dim=args.ntv3_dim
        ).to(args.resolved_device)
        holdout = cohort.take(torch.arange(min(128, args.subjects)))
        generator = torch.Generator().manual_seed(99)
        student = stochastic_views(
            holdout, p_split=0.25, p_ntv3=0.15, generator=generator
        )
        teacher = stochastic_views(
            holdout, p_split=0.05, p_ntv3=0.0, generator=generator
        )

        model = _model(seed, args.ntv3_dim, args.vocab_size).to(args.resolved_device)
        fit_trunk(model, cohort, steps=args.steps, seed=seed)
        terms = decompose_losses(model, holdout, student=student, teacher=teacher)
        for key, value in vars(terms).items():
            rows.setdefault(key, []).append(value)

    mean = {k: statistics.fmean(v) for k, v in rows.items()}
    print(f"\n  {'masked':<22}{mean['masked']:.4f}")
    print(f"  {'decomp':<22}{mean['decomp']:.4f}")
    print(f"  {'good_view':<22}{mean['good_view']:.4f}")
    print(
        f"\n  masked-term baselines   global mean {mean['null_global_mean']:.4f}"
        f"   per-subject mean (oracle) {mean['null_subject_mean']:.4f}"
    )
    gain = 1.0 - mean["masked"] / max(mean["null_global_mean"], 1e-12)
    print(f"  cross-locus prediction beats a global mean by {100.0 * gain:+.1f}%")
    print(
        f"  teacher variance        across windows {mean['teacher_var_across_windows']:.5f}"
        f"   across subjects {mean['teacher_var_across_subjects']:.5f}"
    )
    if gain < 0.10:
        print(
            "  NOTE: the masked term is barely beating a constant. Most of its loss "
            "reduction is the teacher target shrinking, not prediction improving."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=250, help="fit steps per trunk")
    parser.add_argument("--seeds", type=int, default=2, help="independent repeats")
    parser.add_argument("--subjects", type=int, default=320)
    parser.add_argument("--ntv3-dim", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument(
        "--losses", action="store_true", help="also decompose the pretraining terms"
    )
    parser.add_argument(
        "--device", default="auto", help="auto picks CUDA, then Apple MPS, then CPU."
    )
    args = parser.parse_args()

    args.resolved_device = resolve_device(args.device)
    configure_backend(args.resolved_device)
    print(f"device={describe_device(args.resolved_device)}\n")
    run_attribution(args)
    if args.losses:
        run_losses(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
