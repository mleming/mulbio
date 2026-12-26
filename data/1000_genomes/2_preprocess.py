#!/usr/bin/env python3
"""
data/1000_genomes/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed) strictly for `1000_genomes`:
Streams `.vcf.gz` / `.vcf` panels from `data/1000_genomes/1_raw/` into Tier-2
`data/1000_genomes/2_preprocessed/<subject_id>/gen/static_variants.npz`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.genomics_utils import run_genomics_preprocess
from data.utils import DiskSpaceError, get_tier_dir

DATASET_NAME = "1000_genomes"
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1000 Genomes Step 2 (1_raw VCFs -> 2_preprocessed/<sid>/gen/static_variants.npz)."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL).")
    parser.add_argument("--num-buckets", type=int, default=128)
    parser.add_argument("--log-every-rows", type=int, default=1_000_000)
    parser.add_argument("--max-variants-per-file", type=int, default=None)
    parser.add_argument("--snps-only", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = args.source.expanduser().resolve()
    if not source.is_dir():
        sys.exit(f"Error: 1000 Genomes raw source directory not found: {source}")

    try:
        run_genomics_preprocess(
            dataset=DATASET_NAME,
            raw_source=source,
            subjects=args.subjects,
            max_subjects=args.max_subjects,
            num_buckets=args.num_buckets,
            log_every_rows=args.log_every_rows,
            max_variants_per_file=args.max_variants_per_file,
            snps_only=args.snps_only,
            include_tar=False,
            include_snp_zips=False,
            min_free_gb=args.min_free_gb,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())