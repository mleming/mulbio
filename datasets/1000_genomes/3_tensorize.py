#!/usr/bin/env python3
"""
datasets/1000_genomes/3_tensorize.py

Step 3 (2_preprocessed -> 3_tensor) strictly for `1000_genomes`:
Fits the chromosome-partitioned 50 kb Set-BPE haplotype grammar and writes
`datasets/1000_genomes/3_tensor/<subject_id>/gen/static_gen.pt` + `manifest.parquet`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if __package__ in (None, "") and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.genomics_utils import run_genomics_tensorize
from mulbio.data.utils import DiskSpaceError, build_tensor_manifest, get_tier_dir

DATASET_NAME = "1000_genomes"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1000 Genomes Step 3 (2_preprocessed -> 3_tensor/<sid>/gen/static_gen.pt)."
    )
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-bp", type=int, default=50_000)
    parser.add_argument("--min-common-count", type=int, default=3)
    parser.add_argument("--max-merges-per-window", type=int, default=32)
    parser.add_argument("--ntv3-dim", type=int, default=64)
    parser.add_argument("--genomic-window-size", type=int, default=1024)
    parser.add_argument("--log-every-subjects", type=int, default=100)
    parser.add_argument("--rebuild-grammar", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    if not tier2_root.is_dir():
        sys.exit(f"Error: 1000 Genomes Tier-2 directory not found: {tier2_root}")

    try:
        written = run_genomics_tensorize(
            dataset=DATASET_NAME,
            subjects=args.subjects,
            max_subjects=args.max_subjects,
            seed=args.seed,
            window_bp=args.window_bp,
            min_common_count=args.min_common_count,
            max_merges_per_window=args.max_merges_per_window,
            ntv3_dim=args.ntv3_dim,
            genomic_window_size=args.genomic_window_size,
            log_every_subjects=args.log_every_subjects,
            rebuild_grammar=args.rebuild_grammar,
            min_free_gb=args.min_free_gb,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    if not args.dry_run and not args.skip_manifest and written > 0:
        manifest_path = build_tensor_manifest(DATASET_NAME)
        print(f"[MANIFEST] Updated 1000 Genomes tensor manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())