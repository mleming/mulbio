#!/usr/bin/env python3
"""
data/1000_genomes/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed):
Ingests 1000 Genomes `.vcf.gz` / `.vcf` files from `data/1000_genomes/1_raw/`.
Auto-detects both:
  - Per-subject VCFs (1 sample column per file, e.g. `HG00096.vcf.gz`)
  - Multi-sample chromosome/panel VCFs (e.g. `ALL.chr22.*.vcf.gz`), extracting
    up to `--max-subjects` subjects in a single streaming pass without splitting
    raw archives in `1_raw/`.

Outputs per subject:
  - `data/1000_genomes/2_preprocessed/<sid>/gen/static_variants.npz`
  - `data/1000_genomes/2_preprocessed/<sid>/subject_timeline.json`

Outputs cohort-level variant catalog (for set-compression & optional NTv3 scoring):
  - `data/1000_genomes/2_preprocessed/unique_variants.tsv.gz`

Run from repo root:
    python3 data/1000_genomes/2_preprocess.py --max-subjects 50 --dry-run
    python3 data/1000_genomes/2_preprocess.py --max-subjects 200 --max-variants-per-file 250000
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
from pathlib import Path
import struct
import sys
from typing import Iterator

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.utils import (
    DiskSpaceError,
    atomic_subject_dir,
    ensure_free_space,
    get_subject_dir,
    get_tier_dir,
    read_subject_timeline,
    write_subject_timeline,
)

DATASET_NAME = "1000_genomes"
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")
SYNTHETIC_STATIC_T0 = "2000-01-01"

CHROM_TO_ID: dict[str, int] = {
    **{str(i): i for i in range(1, 23)},
    **{f"chr{i}": i for i in range(1, 23)},
    "X": 23,
    "chrX": 23,
    "Y": 24,
    "chrY": 24,
    "MT": 25,
    "M": 25,
    "chrM": 25,
    "chrMT": 25,
}
ID_TO_CHROM: dict[int, str] = {
    **{i: f"chr{i}" for i in range(1, 23)},
    23: "chrX",
    24: "chrY",
    25: "chrM",
}


def hash_variant_id(chrom_id: int, pos: int, ref: str, alt: str) -> int:
    """Deterministic unsigned 64-bit integer hash for `(chrom_id, pos, ref, alt)`."""
    payload = f"{chrom_id}:{pos}:{ref}:{alt}".encode("ascii", errors="ignore")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return struct.unpack("<Q", digest)[0]


def discover_vcf_files(raw_root: Path) -> list[Path]:
    """Find all `.vcf.gz` and `.vcf` files under `1_raw/` (ignoring `.tbi`/`.csi` indexes)."""
    vcfs: list[Path] = []
    for p in sorted(raw_root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        lower = p.name.lower()
        if lower.endswith(".vcf.gz") or lower.endswith(".vcf"):
            vcfs.append(p)
    return vcfs


def peek_vcf_samples(vcf_path: Path) -> list[str]:
    """Read `#CHROM` header line from `.vcf` or `.vcf.gz` to inspect sample IDs."""
    opener = gzip.open if vcf_path.name.lower().endswith(".gz") else open
    with opener(vcf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#CHROM"):
                cols = line.rstrip("\r\n").split("\t")
                return cols[9:] if len(cols) > 9 else []
            if not line.startswith("#"):
                break
    return []


def _parse_gt_alt_dosages(gt_str: str, n_alts: int) -> list[tuple[int, int]]:
    """
    Parse a VCF GT field (e.g. `0|1`, `1/1`, `1|2`, `./.`) into a list of
    `(alt_1based_idx, dosage)` pairs for non-reference alleles.
    """
    gt_core = gt_str.split(":", 1)[0]
    if not gt_core or "." in gt_core:
        return []
    sep = "|" if "|" in gt_core else ("/" if "/" in gt_core else None)
    alleles = gt_core.split(sep) if sep else [gt_core]

    counts: dict[int, int] = {}
    for a in alleles:
        if not a.isdigit():
            continue
        idx = int(a)
        if 1 <= idx <= n_alts:
            counts[idx] = counts.get(idx, 0) + 1
    return list(counts.items())


def stream_vcf_nonref_calls(
    vcf_path: Path,
    target_subjects: set[str],
    snps_only: bool = False,
    max_variants: int | None = None,
) -> Iterator[tuple[int, int, str, str, list[tuple[str, int]]]]:
    """
    Yield `(chrom_id, pos, ref, alt, [(subject_id, dosage), ...])` for PASS variants
    carried (`dosage >= 1`) by at least one subject in `target_subjects`.
    Uses `cyvcf2` C parser when installed, otherwise falls back to stdlib `gzip`.
    """
    # Fast path: cyvcf2 (htslib C wrapper) if available
    try:
        from cyvcf2 import VCF  # type: ignore[import-not-found]

        vcf = VCF(str(vcf_path), samples=sorted(target_subjects))
        active_samples = list(vcf.samples)
        if not active_samples:
            return

        seen_rows = 0
        for var in vcf:
            if var.FILTER is not None and var.FILTER not in ("PASS", "."):
                continue
            chrom_id = CHROM_TO_ID.get(str(var.CHROM))
            if chrom_id is None:
                continue
            ref = str(var.REF).upper()
            alts = [str(a).upper() for a in var.ALT if a and not str(a).startswith("<")]
            if not alts:
                continue

            seen_rows += 1
            if len(alts) == 1:
                alt = alts[0]
                if snps_only and (len(ref) != 1 or len(alt) != 1):
                    if max_variants and seen_rows >= max_variants:
                        break
                    continue
                # gt_types in cyvcf2: 0=HOM_REF, 1=HET, 2=UNKNOWN, 3=HOM_ALT ( verify on older cyvcf2 )
                carriers: list[tuple[str, int]] = []
                for sid, gt in zip(active_samples, var.genotypes):
                    a1, a2 = gt[0], gt[1]
                    dos = (1 if a1 == 1 else 0) + (1 if a2 == 1 else 0)
                    if dos > 0:
                        carriers.append((sid, dos))
                if carriers:
                    yield chrom_id, int(var.POS), ref, alt, carriers
            else:
                # Multiallelic split
                per_alt: dict[int, list[tuple[str, int]]] = defaultdict(list)
                for sid, gt in zip(active_samples, var.genotypes):
                    for allele_idx in (gt[0], gt[1]):
                        if 1 <= allele_idx <= len(alts):
                            per_alt[allele_idx].append((sid, 1))
                for alt_idx, raw_pairs in per_alt.items():
                    alt = alts[alt_idx - 1]
                    if snps_only and (len(ref) != 1 or len(alt) != 1):
                        continue
                    merged_counts: dict[str, int] = {}
                    for sid, c in raw_pairs:
                        merged_counts[sid] = merged_counts.get(sid, 0) + c
                    yield chrom_id, int(var.POS), ref, alt, list(merged_counts.items())

            if max_variants is not None and seen_rows >= max_variants:
                break
        return
    except ImportError:
        pass

    # Pure-Python fallback (zero C dependencies)
    opener = gzip.open if vcf_path.name.lower().endswith(".gz") else open
    with opener(vcf_path, "rt", encoding="utf-8", errors="replace") as fh:
        col_indices: list[tuple[int, str]] = []
        seen_rows = 0

        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                header = line.rstrip("\r\n").split("\t")
                col_indices = [
                    (idx, sid)
                    for idx, sid in enumerate(header[9:], start=9)
                    if sid in target_subjects
                ]
                if not col_indices:
                    return
                continue

            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 10:
                continue
            flt = parts[6]
            if flt not in ("PASS", "."):
                continue
            chrom_id = CHROM_TO_ID.get(parts[0])
            if chrom_id is None:
                continue

            pos = int(parts[1])
            ref = parts[3].upper()
            raw_alts = [a.upper() for a in parts[4].split(",") if a and not a.startswith("<")]
            if not raw_alts:
                continue

            seen_rows += 1
            n_alts = len(raw_alts)
            if n_alts == 1:
                alt = raw_alts[0]
                if not (snps_only and (len(ref) != 1 or len(alt) != 1)):
                    carriers = []
                    for col_i, sid in col_indices:
                        gt_field = parts[col_i]
                        if gt_field.startswith(("0|0", "0/0", "./.", ".|.")):
                            continue
                        for _, dos in _parse_gt_alt_dosages(gt_field, 1):
                            carriers.append((sid, dos))
                    if carriers:
                        yield chrom_id, pos, ref, alt, carriers
            else:
                per_alt_carriers: dict[int, list[tuple[str, int]]] = defaultdict(list)
                for col_i, sid in col_indices:
                    gt_field = parts[col_i]
                    if gt_field.startswith(("0|0", "0/0", "./.", ".|.")):
                        continue
                    for alt_idx, dos in _parse_gt_alt_dosages(gt_field, n_alts):
                        per_alt_carriers[alt_idx].append((sid, dos))
                for alt_idx, carrier_list in per_alt_carriers.items():
                    alt = raw_alts[alt_idx - 1]
                    if snps_only and (len(ref) != 1 or len(alt) != 1):
                        continue
                    yield chrom_id, pos, ref, alt, carrier_list

            if max_variants is not None and seen_rows >= max_variants:
                break


def is_gen_subject_complete(dataset: str, sid: str) -> bool:
    gen_dir = get_subject_dir(dataset, "2_preprocessed", sid, "gen")
    return (gen_dir / "static_variants.npz").is_file()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1000 Genomes Step 2 (1_raw VCFs -> 2_preprocessed/<sid>/gen/static_variants.npz)."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=200)
    parser.add_argument(
        "--max-variants-per-file",
        type=int,
        default=None,
        help="Optional cap on VCF rows per file for rapid smoke-testing.",
    )
    parser.add_argument("--snps-only", action="store_true", help="Restrict to biallelic/split SNVs (len(ref)==len(alt)==1).")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = args.source.resolve()
    if not source.is_dir():
        sys.exit(f"Error: 1000 Genomes raw source directory not found: {source}")

    vcfs = discover_vcf_files(source)
    if not vcfs:
        sys.exit(f"Error: No .vcf or .vcf.gz files found under {source}.")

    print(f"[DISCOVER] Found {len(vcfs)} VCF file(s) under {source}.")
    allowed = {str(s) for s in args.subjects} if args.subjects else None

    # Map which samples live in which VCF files (handles both per-subject and multi-sample VCFs)
    discovered_subjects: list[str] = []
    seen_set: set[str] = set()
    vcf_sample_map: dict[Path, list[str]] = {}

    for vcf_path in vcfs:
        samples = peek_vcf_samples(vcf_path)
        if not samples:
            # Fallback if sample header lacks ID: derive from filename stem
            stem = vcf_path.name[:-7] if vcf_path.name.lower().endswith(".vcf.gz") else vcf_path.stem
            samples = [stem]
        vcf_sample_map[vcf_path] = samples
        for sid in samples:
            if allowed is not None and sid not in allowed:
                continue
            if not args.overwrite and is_gen_subject_complete(args.dataset, sid):
                continue
            if sid not in seen_set:
                seen_set.add(sid)
                discovered_subjects.append(sid)
                if len(discovered_subjects) >= args.max_subjects:
                    break
        if len(discovered_subjects) >= args.max_subjects:
            break

    target_set = set(discovered_subjects)
    if not target_set:
        print("[SUMMARY] 0 new 1000 Genomes subjects to preprocess (use --overwrite to rebuild).")
        return 0

    if args.dry_run:
        out_root = get_tier_dir(args.dataset, "2_preprocessed")
        print(
            f"[DRY-RUN] Selected {len(target_set)} subject(s) (e.g. {discovered_subjects[:5]}) "
            f"across {len(vcfs)} VCF(s) -> {out_root}/<subject_id>/gen/static_variants.npz"
        )
        return 0

    # Accumulate per-subject sparse buffers: sid -> list of (chrom_id, pos, allele_hash, dosage)
    per_subj_calls: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    # Union catalog: allele_hash -> [chrom_id, pos, ref, alt, carrier_count]
    unique_catalog: dict[int, list[object]] = {}

    try:
        for vcf_path in vcfs:
            file_samples = set(vcf_sample_map.get(vcf_path, []))
            overlap = target_set & file_samples
            if not overlap:
                continue
            print(f"[VCF] Streaming {vcf_path.name} for {len(overlap)} target subject(s)...")
            for chrom_id, pos, ref, alt, carriers in stream_vcf_nonref_calls(
                vcf_path=vcf_path,
                target_subjects=overlap,
                snps_only=args.snps_only,
                max_variants=args.max_variants_per_file,
            ):
                v_hash = hash_variant_id(chrom_id, pos, ref, alt)
                entry = unique_catalog.get(v_hash)
                if entry is None:
                    unique_catalog[v_hash] = [chrom_id, pos, ref, alt, len(carriers)]
                else:
                    entry[4] = int(entry[4]) + len(carriers)  # type: ignore[arg-type]

                for sid, dosage in carriers:
                    per_subj_calls[sid].append((chrom_id, pos, v_hash, min(2, dosage)))

        tier2_root = get_tier_dir(args.dataset, "2_preprocessed")
        tier2_root.mkdir(parents=True, exist_ok=True)

        written_subjects = 0
        for sid in sorted(target_set):
            calls = per_subj_calls.get(sid, [])
            if not calls:
                continue
            calls.sort(key=lambda t: (t[0], t[1], t[2]))

            chrom_arr = np.array([c[0] for c in calls], dtype=np.uint8)
            pos_arr = np.array([c[1] for c in calls], dtype=np.int32)
            hash_arr = np.array([c[2] for c in calls], dtype=np.uint64)
            dos_arr = np.array([c[3] for c in calls], dtype=np.uint8)

            gen_dir = get_subject_dir(args.dataset, "2_preprocessed", sid, "gen")
            ensure_free_space(gen_dir.parent, extra_bytes=32 * (1024**2), min_free_gb=args.min_free_gb)
            with atomic_subject_dir(gen_dir) as staging_gen:
                np.savez_compressed(
                    staging_gen / "static_variants.npz",
                    chrom_id=chrom_arr,
                    pos=pos_arr,
                    allele_hash=hash_arr,
                    dosage=dos_arr,
                )

            existing_tl = read_subject_timeline(args.dataset, "2_preprocessed", sid) or {}
            t0_iso = str(existing_tl.get("t0_iso") or SYNTHETIC_STATIC_T0)
            mods = sorted(set(existing_tl.get("modalities_present", [])) | {"gen"})
            write_subject_timeline(
                dataset=args.dataset,
                tier="2_preprocessed",
                subject_id=sid,
                t0_iso=t0_iso,
                t0_source=str(existing_tl.get("t0_source") or "static_germline_cohort"),
                static_covariates={
                    **existing_tl.get("static_covariates", {}),
                    "num_nonref_variants": int(len(calls)),
                },
                censoring=existing_tl.get("censoring", {}),
                modalities_present=mods,
            )
            written_subjects += 1

        # Write deduplicated union variant catalog for set-compression & optional offline NTv3 scoring
        if unique_catalog:
            cat_path = tier2_root / "unique_variants.tsv.gz"
            tmp_cat = tier2_root / ".tmp_unique_variants.tsv.gz"
            ordered_cat = sorted(unique_catalog.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))  # type: ignore[index]
            with gzip.open(tmp_cat, "wt", encoding="utf-8") as gz_out:
                gz_out.write("allele_hash\tchrom\tpos\tref\talt\tcarrier_count\n")
                for v_hash, meta in ordered_cat:
                    chrom_str = ID_TO_CHROM.get(int(meta[0]), f"chr{meta[0]}")  # type: ignore[arg-type]
                    gz_out.write(f"{v_hash}\t{chrom_str}\t{meta[1]}\t{meta[2]}\t{meta[3]}\t{meta[4]}\n")
            tmp_cat.replace(cat_path)
            print(f"[CATALOG] Wrote {len(unique_catalog):,} unique variants to {cat_path}")

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    print(f"\n[SUMMARY] Preprocessed {written_subjects} 1000 Genomes subject(s) into Tier-2 `gen/`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())