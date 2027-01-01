#!/usr/bin/env python3
"""
datasets/1000_genomes/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed) strictly for `1000_genomes`:
Streams `.vcf.gz` / `.vcf` panels from `datasets/1000_genomes/1_raw/` into Tier-2
`datasets/1000_genomes/2_preprocessed/<subject_id>/gen/static_variants.npz`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if __package__ in (None, "") and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.genomics_utils import run_genomics_preprocess  # noqa: E402
from mulbio.data.utils import DiskSpaceError, get_tier_dir  # noqa: E402

DATASET_NAME = "1000_genomes"
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")
UNRELATED_PANEL_FILENAME = "integrated_call_samples_v3.20130502.ALL.panel"


def load_unrelated_panel_subjects(raw_dir: Path) -> list[str]:
    """Read the canonical 2,504 unrelated founder IDs from the Phase 3 `.panel` file in `1_raw`."""
    panel_path = raw_dir / UNRELATED_PANEL_FILENAME
    if not panel_path.is_file():
        matches = sorted(raw_dir.glob("*.panel"))
        if not matches:
            raise FileNotFoundError(
                f"--unrelated-only requested, but {UNRELATED_PANEL_FILENAME} was not found in {raw_dir}. "
                "Run `python3 datasets/1000_genomes/1_download.py` without `--no-metadata`."
            )
        panel_path = matches[0]

    unrelated: list[str] = []
    for line in panel_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        toks = line.strip().split()
        if not toks or toks[0].lower() in {"sample", "#sample", "sample_id"}:
            continue
        unrelated.append(toks[0])
    if not unrelated:
        raise ValueError(f"Parsed 0 sample IDs from {panel_path}.")
    return unrelated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1000 Genomes Step 2 (1_raw VCFs -> 2_preprocessed/<sid>/gen/static_variants.npz)."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument(
        "--unrelated-only",
        action="store_true",
        help="Restrict NYGC 3,202-sample VCFs to the 2,504 unrelated founders via the `.panel` file in 1_raw.",
    )
    parser.add_argument(
        "--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL)."
    )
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

    subjects = list(args.subjects) if args.subjects is not None else None
    if args.unrelated_only:
        panel_ids = load_unrelated_panel_subjects(source)
        if subjects is not None:
            panel_set = set(panel_ids)
            subjects = [s for s in subjects if s in panel_set]
        else:
            subjects = panel_ids
        print(
            f"[2_preprocess] --unrelated-only active: restricting to {len(subjects)} unrelated panel sample(s)."
        )

    try:
        run_genomics_preprocess(
            dataset=DATASET_NAME,
            raw_source=source,
            subjects=subjects,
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
