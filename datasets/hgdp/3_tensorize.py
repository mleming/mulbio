#!/usr/bin/env python3
"""
datasets/hgdp/3_tensorize.py

Step 3 (`2_preprocessed` -> `3_tensor`) strictly for `hgdp`:
  - Fits the chromosome-partitioned 50 kb Set-BPE haplotype grammar (or reuses an
    existing reference grammar via `--grammar-from 1000_genomes` so token IDs align
    across pooled multi-cohort `GenomicJEPA` training and zero-shot ancestry transfer).
  - Compiles `datasets/hgdp/3_tensor/<subject_id>/gen/static_gen.pt`, propagates
    Tier-2 population/region/sex `static_covariates` into `subject_timeline.json`,
    and builds `datasets/hgdp/3_tensor/manifest.parquet`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for _p in (SRC_DIR, REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mulbio.data.genomics_utils import run_genomics_tensorize  # noqa: E402
from mulbio.data.utils import (  # noqa: E402
    DiskSpaceError,
    build_tensor_manifest,
    get_tier_dir,
    sync_tier3_timeline,
)

DATASET_NAME = "hgdp"


def _resolve_reference_grammar(spec: str) -> Path:
    cand = Path(spec).expanduser()
    if cand.is_file():
        return cand.resolve()
    if cand.is_dir() and (cand / "gen_haplotype_grammar.json").is_file():
        return (cand / "gen_haplotype_grammar.json").resolve()
    cohort_grammar = get_tier_dir(spec.strip(), "2_preprocessed") / "gen_haplotype_grammar.json"
    if cohort_grammar.is_file():
        return cohort_grammar.resolve()
    raise FileNotFoundError(
        f"Could not locate `gen_haplotype_grammar.json` from --grammar-from={spec!r} "
        f"(checked path and datasets/{spec}/2_preprocessed/gen_haplotype_grammar.json)."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="HGDP Step 3 (2_preprocessed -> 3_tensor/<sid>/gen/static_gen.pt + manifest)."
    )
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window-bp", type=int, default=50_000)
    p.add_argument("--min-common-count", type=int, default=3)
    p.add_argument("--max-merges-per-window", type=int, default=32)
    p.add_argument("--ntv3-dim", type=int, default=64)
    p.add_argument("--genomic-window-size", type=int, default=1024)
    p.add_argument("--log-every-subjects", type=int, default=100)
    p.add_argument(
        "--grammar-from",
        type=str,
        default=None,
        help="Optional cohort name (e.g. `1000_genomes`) or path to `gen_haplotype_grammar.json` for shared token IDs.",
    )
    p.add_argument("--rebuild-grammar", action="store_true")
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--skip-manifest", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    if not tier2_root.is_dir():
        sys.exit(f"Error: HGDP Tier-2 directory not found: {tier2_root}")

    rebuild_grammar = bool(args.rebuild_grammar)
    if args.grammar_from:
        ref_grammar = _resolve_reference_grammar(args.grammar_from)
        dst_grammar = tier2_root / "gen_haplotype_grammar.json"
        if not args.dry_run and ref_grammar != dst_grammar.resolve():
            shutil.copy2(ref_grammar, dst_grammar)
            print(f"[GRAMMAR] Copied shared haplotype grammar: {ref_grammar} -> {dst_grammar}")
        rebuild_grammar = False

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
            rebuild_grammar=rebuild_grammar,
            min_free_gb=args.min_free_gb,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    if not args.dry_run:
        tier3_root = get_tier_dir(DATASET_NAME, "3_tensor")
        if tier3_root.is_dir():
            for subj_dir in sorted(tier3_root.iterdir()):
                if subj_dir.is_dir() and not subj_dir.name.startswith(".") and (subj_dir / "gen").is_dir():
                    sync_tier3_timeline(DATASET_NAME, subj_dir.name, "gen")
        if not args.skip_manifest and written > 0:
            manifest_path = build_tensor_manifest(DATASET_NAME)
            print(f"[MANIFEST] Updated HGDP tensor manifest: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())