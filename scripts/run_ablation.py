#!/usr/bin/env python3
"""Controlled ablations on a simulated cohort with known generative factors.

This is the instrument that real data cannot replace. Asking whether fusion preserves
the genomic signal needs a quantity to score the answer against, and no cohort records a
scalar called `genetic`; asking whether a control is sound needs a factor guaranteed
independent of imaging, which no real covariate can be relied upon to be.

It writes to `ablations/<name>/`, not `results/`, and every file it writes records
`source: "simulated"`. Stage 5 renders only `tier3_real`, so nothing produced here can
reach the published site -- which is the arrangement that failed before, when a
simulated cohort lived inside the page builder and its scores were published as
measurements.

Usage:
    python scripts/run_ablation.py --name fusion-keeps-genomics --n 400
    python scripts/run_ablation.py --name with-trained-trunks \\
        --head-ckpts im=checkpoints/ablation/jepa_im.pt --allow-simulated-ckpts
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: Deliberately different from `RESULTS_SCHEMA_VERSION`. Stage 5 reads that one, and a
#: schema it does not recognise is a second line of defence behind the source check.
ABLATION_SCHEMA_VERSION = "ablation-1.0"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--name",
        required=True,
        help="Folder name under --out; say what the ablation asks.",
    )
    p.add_argument("--n", type=int, default=400, help="Simulated subjects.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grid", type=int, default=32)
    p.add_argument("--n-patches", type=int, default=64)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument(
        "--head-ckpts",
        nargs="*",
        default=None,
        help="Optional <head>=<path>. Omitted, the trunks are freshly initialised.",
    )
    p.add_argument(
        "--fusion-ckpt",
        type=Path,
        default=None,
        help="Stage-2 checkpoint, to compare fused latents against per-modality ones.",
    )
    p.add_argument(
        "--allow-simulated-ckpts",
        action="store_true",
        help="Permit checkpoints stamped `simulated`; only this harness should.",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "ablations")
    return p


def main(argv: list[str] | None = None) -> int:
    import torch

    from mulbio.eval.real_data import load_trunks
    from mulbio.eval.real_stages import build_real_stage4, build_real_stage5
    from mulbio.eval.simulated_cohort import (
        build_simulated_cohort,
        encode_simulated_cohort,
    )
    from mulbio.models.ehr_jepa import EHRJEPA
    from mulbio.models.genomic_jepa import GenomicJEPA
    from mulbio.models.imaging_jepa import ImagingJEPA

    args = build_parser().parse_args(argv)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    cohort = build_simulated_cohort(
        args.n, device, seed=args.seed, grid=args.grid, n_patches=args.n_patches
    )
    patch_dim = int(cohort.im_patches.shape[-1])
    print(f"[ABLATION] Simulated {cohort.n} subjects; planted {sorted(cohort.factors)}")

    if args.head_ckpts:
        heads = {}
        for entry in args.head_ckpts:
            if "=" not in entry:
                raise SystemExit(f"--head-ckpts entry {entry!r} is not <head>=<path>.")
            head, raw = entry.split("=", 1)
            heads[head.strip()] = Path(raw.strip())
        encoders, _ = load_trunks(
            heads,
            device=device,
            fallback_dim=args.latent_dim,
            allow_simulated=args.allow_simulated_ckpts,
        )
    else:
        # Fresh trunks: an ablation that compares fused against per-modality latents is
        # asking about the fusion, and a trained trunk would confound that with how well
        # each modality happened to train.
        patch_size = round(patch_dim ** (1.0 / 3.0))
        encoders = {
            "im": ImagingJEPA(
                in_channels=1,
                patch_size=patch_size,
                embed_dim=args.latent_dim,
                num_heads=4,
                depth=2,
            ).to(device),
            "gen": GenomicJEPA(
                embed_dim=args.latent_dim,
                block_size=16,
                num_heads=4,
                depth=2,
                predictor_depth=1,
                vocab_size=512,
                ntv3_dim=16,
            ).to(device),
            "ehr_tab": EHRJEPA(
                vocab_size=512, embed_dim=args.latent_dim, num_heads=4, depth=2
            ).to(device),
        }
        print("[ABLATION] Trunks freshly initialised (no --head-ckpts given)")
    for enc in encoders.values():
        enc.eval()

    fusion = adapters = None
    if args.fusion_ckpt is not None:
        from mulbio.eval.real_data import load_stage2

        stage2 = load_stage2(
            Path(args.fusion_ckpt),
            device=device,
            allow_simulated=args.allow_simulated_ckpts,
        )
        fusion, adapters = stage2["fusion"], stage2["adapters"]
        print(f"[ABLATION] Fusion over {stage2['modalities']}")

    evaluation = encode_simulated_cohort(cohort, encoders, device=device)
    batteries = {
        "stage4_evaluation": build_real_stage4(
            evaluation, fusion, adapters, device=device
        ),
        "stage5_benchmarks": build_real_stage5(
            evaluation, fusion, adapters, device=device
        ),
    }

    out_dir = Path(args.out) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for battery_id, built in batteries.items():
        metrics = built["metrics"]
        assert (
            metrics["source"] == "simulated"
        ), "an ablation must never label itself real"
        (out_dir / f"{battery_id}.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    index: dict[str, Any] = {
        "schema_version": ABLATION_SCHEMA_VERSION,
        "source": "simulated",
        "name": args.name,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_subjects": cohort.n,
        "seed": args.seed,
        "planted_factors": sorted(cohort.factors),
        "trunks": "checkpoints" if args.head_ckpts else "freshly initialised",
        "batteries": sorted(batteries),
        "not_publishable": (
            "Generative factors are planted, so every probe has a correct answer by "
            "construction. Stage 5 renders only source=tier3_real and will refuse this "
            "folder; that refusal is the point, not an obstacle to work around."
        ),
    }
    (out_dir / "index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    probes = batteries["stage4_evaluation"]["metrics"]["probes"]
    print(f"[ABLATION] Wrote {out_dir}")
    print("[ABLATION] Factor recovery per latent space (held-out R2):")
    for space in sorted(probes):
        row = {
            k: round(v["r2"], 3)
            for k, v in sorted(probes[space].items())
            if v.get("available") and k in {"genetic", "severity", "inflammation"}
        }
        if row:
            print(f"             {space:10s} {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
