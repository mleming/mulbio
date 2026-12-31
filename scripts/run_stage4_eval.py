#!/usr/bin/env python3
"""Stage 4: run the evaluation batteries against real held-out data and write results.

This script loads the trained checkpoints and the real Tier-3 test sets, runs every
battery that the data can support, and writes one results folder. It renders nothing.
Stage 5 (`build_pages_assets.py`) reads that folder and builds the site from it, and has
no access to a model or a tensor, so a figure on the site can only ever depict a number
measured here.

The split exists because the two steps had been one, and that let the page builder
publish scores for a model it had trained in-process on a simulated population. Keeping
measurement and presentation in separate programs that communicate only through a
results folder makes that class of mistake structurally impossible rather than merely
discouraged.

Every battery either produces a number from real tensors or records why it cannot.
Nothing here falls back to simulation.

Usage:
    python scripts/run_stage4_eval.py \
        --head-ckpts im=checkpoints/stage1_im/jepa_im.safetensors \
                     ehr_tab=checkpoints/stage1_ehr/jepa_ehr_tab.safetensors \
        --fusion-ckpt checkpoints/stage2/fusion_predictor.pt \
        --decoder-ckpt checkpoints/stage3/cvae_im.pt \
        --split-file datasets/pooled_im_brain_splits_seed42.json \
        --model-id full-7cohort-d256 --out results
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mulbio.stage_config import StageConfigError, apply_stage_config  # noqa: E402
from mulbio.device import configure_backend, resolve_device  # noqa: E402

#: Bumped when the layout of a results folder changes in a way stage 5 must notice.
RESULTS_SCHEMA_VERSION = "1.0"

BATTERY_FILES: dict[str, str] = {
    "stage1_jepa": "stage1_jepa.json",
    "stage2_fusion": "stage2_fusion.json",
    "stage3_decoders": "stage3_decoders.json",
    "stage4_evaluation": "stage4_evaluation.json",
    "stage5_benchmarks": "stage5_benchmarks.json",
}


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _parse_head_ckpts(entries: list[str]) -> dict[str, Path]:
    heads: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise SystemExit(f"--head-ckpts entry {entry!r} is not <head>=<path>.")
        head, raw = entry.split("=", 1)
        heads[head.strip()] = Path(raw.strip())
    return heads


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--head-ckpts",
        nargs="+",
        required=True,
        help="Stage-1 checkpoints as <head>=<path>; at least one.",
    )
    parser.add_argument(
        "--fusion-ckpt", type=Path, default=None, help="Stage-2 fusion_predictor.pt."
    )
    parser.add_argument(
        "--decoder-ckpt", type=Path, default=None, help="Stage-3 cvae_im.pt."
    )
    parser.add_argument(
        "--tier-root",
        type=Path,
        default=None,
        help="Where datasets/<cohort>/3_tensor lives. Defaults to datasets/ in the repo.",
    )
    parser.add_argument(
        "--cohorts", nargs="*", default=None, help="Restrict to these cohorts."
    )
    parser.add_argument(
        "--max-subjects-per-cohort",
        type=int,
        default=0,
        help="0 = every subject on disk.",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Frozen stage-1 split, so evaluation holds out the subjects training did.",
    )
    parser.add_argument("--im-grid", type=int, default=64)
    parser.add_argument("--gen-seq-len", type=int, default=1024)
    parser.add_argument("--ehr-seq-len", type=int, default=64)
    parser.add_argument(
        "--base-grid", type=int, default=32, help="Grid the decoder reconstructs at."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=8,
        help="Subjects per trunk forward pass during cohort encoding.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results",
        help="Results root; this run writes <out>/<model-id>/.",
    )
    parser.add_argument(
        "--model-id",
        default="default",
        help="Folder name and the id stage 5 publishes under.",
    )
    parser.add_argument(
        "--model-label", default=None, help="Human-readable label for the site."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    import torch

    from mulbio.eval.real_cohort import load_evaluation_cohort
    from mulbio.eval.real_data import index_tier3_subjects, load_stage2, load_trunks
    from mulbio.eval.real_stages import (
        build_real_stage1,
        build_real_stage2,
        build_real_stage3,
        build_real_stage4,
        build_real_stage5,
    )

    parser = build_parser()
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON file setting any of the arguments above. Explicit flags win.",
    )
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        raw = apply_stage_config(parser, raw, stage="4")
    except StageConfigError as exc:
        raise SystemExit(str(exc)) from None
    args = parser.parse_args(raw)

    device = resolve_device(args.device)
    configure_backend(device)
    tier_root = Path(args.tier_root) if args.tier_root else (REPO_ROOT / "datasets")
    out_dir = Path(args.out) / args.model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[STAGE4] device={device} tier_root={tier_root} out={out_dir}")

    records = index_tier3_subjects(
        tier_root,
        cohorts=args.cohorts,
        max_subjects_per_cohort=int(args.max_subjects_per_cohort),
    )
    print(f"[STAGE4] Indexed {len(records)} real Tier-3 subjects")

    encoders, specs = load_trunks(_parse_head_ckpts(args.head_ckpts), device=device)
    cohort = load_evaluation_cohort(
        records,
        encoders,
        specs,
        device=device,
        im_grid=int(args.im_grid),
        gen_seq_len=int(args.gen_seq_len),
        ehr_seq_len=int(args.ehr_seq_len),
        seed=int(args.seed),
        split_file=args.split_file,
        encode_batch_size=int(args.encode_batch_size),
    )
    print(
        f"[STAGE4] Encoded {cohort.n} subjects "
        f"({int(cohort.train_idx.numel())} train / {int(cohort.test_idx.numel())} held out); "
        f"targets={sorted(cohort.targets)}"
    )

    stage2: dict[str, Any] = {}
    fusion = adapters = None
    if args.fusion_ckpt is not None:
        stage2 = load_stage2(Path(args.fusion_ckpt), device=device)
        fusion, adapters = stage2["fusion"], stage2["adapters"]
        print(
            f"[STAGE4] Fusion over {stage2['modalities']} at latent_dim={stage2['latent_dim']}"
        )

    batteries = {
        "stage1_jepa": build_real_stage1(
            records,
            encoders,
            specs,
            device=device,
            im_grid=int(args.im_grid),
            gen_seq_len=int(args.gen_seq_len),
            ehr_seq_len=int(args.ehr_seq_len),
        ),
        "stage2_fusion": build_real_stage2(cohort, stage2, device=device),
        "stage3_decoders": build_real_stage3(
            cohort,
            records,
            args.decoder_ckpt,
            device=device,
            base_grid=int(args.base_grid),
        ),
        "stage4_evaluation": build_real_stage4(cohort, fusion, adapters, device=device),
        "stage5_benchmarks": build_real_stage5(cohort, fusion, adapters, device=device),
    }

    for battery_id, built in batteries.items():
        path = out_dir / BATTERY_FILES[battery_id]
        path.write_text(
            json.dumps(built["metrics"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"[STAGE4] Wrote {path.name}")

    index = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "model_id": args.model_id,
        "model_label": args.model_label or args.model_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "tier3_real",
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "batteries": {bid: BATTERY_FILES[bid] for bid in batteries},
        "checkpoints": {
            "heads": {h: str(p) for h, p in _parse_head_ckpts(args.head_ckpts).items()},
            "fusion": str(args.fusion_ckpt) if args.fusion_ckpt else None,
            "decoder": str(args.decoder_ckpt) if args.decoder_ckpt else None,
        },
        "cohort": cohort.availability(),
        "provenance": cohort.provenance,
    }
    (out_dir / "index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    unavailable = len(cohort.unavailable)
    print(
        f"[STAGE4] OK — {len(batteries)} batteries over {cohort.n} real subjects, "
        f"{unavailable} quantity(ies) reported unavailable. Render with:\n"
        f"         python3 scripts/build_pages_assets.py --results {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
