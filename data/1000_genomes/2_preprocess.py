#!/usr/bin/env python3
"""
data/1000_genomes/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed):
Memory-bounded, external binary-spill preprocessor for 1000 Genomes (and ADNI WGS)
`.vcf.gz` / `.vcf` files (supporting both multi-sample chromosome panels and
per-subject VCFs).

Architecture:
  - Pass 1: Streams VCFs via `cyvcf2` or `open_text_stream` (`pigz -dc` / `gzip -dc`),
    logs heartbeat + RSS telemetry every `--log-every-rows` (default 1M), streams
    unique site metadata to compressed shard files, and spills fixed 18-byte
    binary call records (`<IBiQB`, uint32 subject index) across `--num-buckets`
    (128) disk partitions.
  - Pass 2: Loads one binary bucket at a time via `np.fromfile`, sorts coordinates
    per subject, atomically writes `2_preprocessed/<sid>/gen/static_variants.npz`,
    upserts `subject_timeline.json`, and unlinks processed spill files.

Run from repo root:
    python3 data/1000_genomes/2_preprocess.py --dry-run
    python3 data/1000_genomes/2_preprocess.py --max-subjects 0
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
from io import BufferedWriter
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Iterator

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.utils import (
    DiskSpaceError,
    atomic_subject_dir,
    current_rss_mb,
    decompressor_name,
    ensure_free_space,
    get_subject_dir,
    get_tier_dir,
    is_modality_complete,
    normalize_subject_id,
    open_text_stream,
    resolve_subject_limit,
    upsert_subject_timeline,
)

DATASET_NAME = "1000_genomes"
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")

# Packed 18-byte binary spill record:
#   sid_idx (uint32: 4B) + chrom_id (uint8: 1B) + pos (int32: 4B) + allele_hash (uint64: 8B) + dosage (uint8: 1B) = 18B
CALL_STRUCT = struct.Struct("<IBiQB")
CALL_DTYPE = np.dtype(
    [
        ("sid_idx", "<u4"),
        ("chrom_id", "u1"),
        ("pos", "<i4"),
        ("allele_hash", "<u8"),
        ("dosage", "u1"),
    ]
)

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


class HashBinaryCallSpiller:
    """
    Spills `(sid_idx, chrom_id, pos, allele_hash, dosage)` records into `num_buckets`
    18-byte packed binary files so multi-billion genotype calls use flat RAM.
    """

    def __init__(self, spill_dir: Path, num_buckets: int = 128) -> None:
        self.spill_dir = spill_dir
        self.num_buckets = num_buckets
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir)
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        self._handles: dict[int, BufferedWriter] = {}

    def bucket_path(self, b_idx: int) -> Path:
        return self.spill_dir / f"calls_{b_idx:03d}.bin"

    def write_call(self, sid_idx: int, chrom_id: int, pos: int, v_hash: int, dosage: int) -> None:
        b = sid_idx % self.num_buckets
        fh = self._handles.get(b)
        if fh is None:
            fh = open(self.bucket_path(b), "ab", buffering=512 * 1024)
            self._handles[b] = fh
        fh.write(CALL_STRUCT.pack(sid_idx, chrom_id, pos, v_hash, dosage))

    def close_all(self) -> None:
        for fh in self._handles.values():
            try:
                fh.flush()
                fh.close()
            except OSError:
                pass
        self._handles.clear()

    def cleanup_dir(self) -> None:
        self.close_all()
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)


def discover_vcf_files(raw_root: Path) -> list[Path]:
    vcfs: list[Path] = []
    for p in sorted(raw_root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        lower = p.name.lower()
        if lower.endswith(".vcf.gz") or lower.endswith(".vcf"):
            vcfs.append(p)
    return vcfs


def peek_vcf_samples(vcf_path: Path) -> list[str]:
    """Read raw sample column names from the `#CHROM` header line of a VCF."""
    with open_text_stream(vcf_path) as lines:
        for line in lines:
            if line.startswith("#CHROM"):
                cols = line.rstrip("\r\n").split("\t")
                return cols[9:] if len(cols) > 9 else []
            if not line.startswith("#"):
                break
    return []


def _parse_gt_alt_dosages(gt_str: str, n_alts: int) -> list[tuple[int, int]]:
    gt_core = gt_str.split(":", 1)[0]
    if not gt_core or "." in gt_core:
        return []
    if n_alts == 1:
        if gt_core in ("0|1", "1|0", "0/1", "1/0", "1"):
            return [(1, 1)]
        if gt_core in ("1|1", "1/1"):
            return [(1, 2)]

    sep = "|" if "|" in gt_core else ("/" if "/" in gt_core else None)
    alleles = gt_core.split(sep) if sep else [gt_core]
    counts: dict[int, int] = {}
    for a in alleles:
        if a.isdigit():
            idx = int(a)
            if 1 <= idx <= n_alts:
                counts[idx] = counts.get(idx, 0) + 1
    return list(counts.items())


def stream_vcf_nonref_calls(
    vcf_path: Path,
    raw_sample_to_sid_idx: dict[str, int],
    snps_only: bool,
    log_every_rows: int,
    max_variants: int | None = None,
) -> Iterator[tuple[int, int, str, str, list[tuple[int, int]]]]:
    """
    Yield `(chrom_id, pos, ref, alt, [(sid_idx, dosage), ...])` for PASS variants
    carried by target subjects, mapping raw VCF sample headers directly to `sid_idx`.
    """
    if not raw_sample_to_sid_idx:
        return

    t_start = time.monotonic()
    scanned = 0
    emitted_sites = 0

    try:
        from cyvcf2 import VCF  # type: ignore[import-not-found]

        vcf = VCF(str(vcf_path), samples=sorted(raw_sample_to_sid_idx.keys()))
        if vcf.samples:
            sample_idx_list = [raw_sample_to_sid_idx[raw_s] for raw_s in vcf.samples if raw_s in raw_sample_to_sid_idx]
        elif len(raw_sample_to_sid_idx) == 1:
            sample_idx_list = [next(iter(raw_sample_to_sid_idx.values()))]
        else:
            sample_idx_list = []

        if not sample_idx_list:
            return

        for var in vcf:
            scanned += 1
            if log_every_rows > 0 and scanned % log_every_rows == 0:
                dt_s = max(1e-3, time.monotonic() - t_start)
                print(
                    f"  [PROGRESS:{vcf_path.name}] scanned={scanned:,} sites | active={emitted_sites:,} | "
                    f"rate={scanned / dt_s:,.0f} sites/s | RSS={current_rss_mb():.0f} MB"
                )

            if var.FILTER is not None and var.FILTER not in ("PASS", "."):
                if max_variants is not None and scanned >= max_variants:
                    break
                continue
            chrom_id = CHROM_TO_ID.get(str(var.CHROM))
            if chrom_id is None:
                continue
            ref = str(var.REF).upper()
            alts = [str(a).upper() for a in var.ALT if a and not str(a).startswith("<")]
            if not alts:
                continue

            if len(alts) == 1:
                alt = alts[0]
                if not (snps_only and (len(ref) != 1 or len(alt) != 1)):
                    carriers: list[tuple[int, int]] = []
                    for s_idx, gt in zip(sample_idx_list, var.genotypes):
                        dos = (1 if gt[0] == 1 else 0) + (1 if gt[1] == 1 else 0)
                        if dos > 0:
                            carriers.append((s_idx, min(2, dos)))
                    if carriers:
                        emitted_sites += 1
                        yield chrom_id, int(var.POS), ref, alt, carriers
            else:
                per_alt: dict[int, dict[int, int]] = defaultdict(dict)
                for s_idx, gt in zip(sample_idx_list, var.genotypes):
                    for allele_idx in (gt[0], gt[1]):
                        if 1 <= allele_idx <= len(alts):
                            d_map = per_alt[allele_idx]
                            d_map[s_idx] = min(2, d_map.get(s_idx, 0) + 1)
                for alt_idx, d_map in per_alt.items():
                    alt = alts[alt_idx - 1]
                    if snps_only and (len(ref) != 1 or len(alt) != 1):
                        continue
                    emitted_sites += 1
                    yield chrom_id, int(var.POS), ref, alt, list(d_map.items())

            if max_variants is not None and scanned >= max_variants:
                break
        return
    except ImportError:
        pass

    # Pure-Python + open_text_stream (`pigz -dc` / `gzip -dc`) fallback
    with open_text_stream(vcf_path) as lines:
        col_indices: list[tuple[int, int]] = []
        for line in lines:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                header = line.rstrip("\r\n").split("\t")
                if len(header) > 9:
                    col_indices = [
                        (col_i, raw_sample_to_sid_idx[raw_s])
                        for col_i, raw_s in enumerate(header[9:], start=9)
                        if raw_s in raw_sample_to_sid_idx
                    ]
                elif len(header) == 9 and len(raw_sample_to_sid_idx) == 1:
                    col_indices = [(9, next(iter(raw_sample_to_sid_idx.values())))]
                if not col_indices:
                    return
                continue

            scanned += 1
            if log_every_rows > 0 and scanned % log_every_rows == 0:
                dt_s = max(1e-3, time.monotonic() - t_start)
                print(
                    f"  [PROGRESS:{vcf_path.name}] scanned={scanned:,} sites | active={emitted_sites:,} | "
                    f"rate={scanned / dt_s:,.0f} sites/s | RSS={current_rss_mb():.0f} MB"
                )

            pos_cursor = 0
            fixed_ok = True
            for _ in range(9):
                nxt = line.find("\t", pos_cursor)
                if nxt < 0:
                    fixed_ok = False
                    break
                pos_cursor = nxt + 1
            if not fixed_ok:
                continue

            fixed_cols = line[: pos_cursor - 1].split("\t")
            if fixed_cols[6] not in ("PASS", "."):
                if max_variants is not None and scanned >= max_variants:
                    break
                continue
            chrom_id = CHROM_TO_ID.get(fixed_cols[0])
            if chrom_id is None:
                continue

            pos = int(fixed_cols[1])
            ref = fixed_cols[3].upper()
            raw_alts = [a.upper() for a in fixed_cols[4].split(",") if a and not a.startswith("<")]
            if not raw_alts:
                continue

            n_alts = len(raw_alts)
            if n_alts == 1 and snps_only and (len(ref) != 1 or len(raw_alts[0]) != 1):
                if max_variants is not None and scanned >= max_variants:
                    break
                continue

            parts = line.rstrip("\r\n").split("\t")
            if n_alts == 1:
                alt = raw_alts[0]
                carriers = []
                for col_i, s_idx in col_indices:
                    if col_i >= len(parts):
                        continue
                    gt_f = parts[col_i]
                    if gt_f.startswith(("0|0", "0/0", "./.", ".|.", "0")):
                        continue
                    for _, dos in _parse_gt_alt_dosages(gt_f, 1):
                        carriers.append((s_idx, min(2, dos)))
                if carriers:
                    emitted_sites += 1
                    yield chrom_id, pos, ref, alt, carriers
            else:
                per_alt_carriers: dict[int, list[tuple[int, int]]] = defaultdict(list)
                for col_i, s_idx in col_indices:
                    if col_i >= len(parts):
                        continue
                    gt_f = parts[col_i]
                    if gt_f.startswith(("0|0", "0/0", "./.", ".|.", "0")):
                        continue
                    for alt_idx, dos in _parse_gt_alt_dosages(gt_f, n_alts):
                        per_alt_carriers[alt_idx].append((s_idx, min(2, dos)))
                for alt_idx, carrier_list in per_alt_carriers.items():
                    alt = raw_alts[alt_idx - 1]
                    if snps_only and (len(ref) != 1 or len(alt) != 1):
                        continue
                    emitted_sites += 1
                    yield chrom_id, pos, ref, alt, carrier_list

            if max_variants is not None and scanned >= max_variants:
                break


def merge_catalog_shards(shard_paths: list[Path], final_cat_path: Path, is_single_pass_disjoint: bool) -> int:
    """Merge per-VCF streaming catalog shards into `unique_variants.tsv.gz` in bounded RAM."""
    if not shard_paths:
        return 0

    tmp_final = final_cat_path.parent / ".tmp_unique_variants.tsv.gz"
    total_unique = 0

    if is_single_pass_disjoint or len(shard_paths) == 1:
        with gzip.open(tmp_final, "wt", encoding="utf-8") as gz_out:
            gz_out.write("allele_hash\tchrom\tpos\tref\talt\tcarrier_count\n")
            for sp in shard_paths:
                with gzip.open(sp, "rt", encoding="utf-8") as gz_in:
                    for line in gz_in:
                        gz_out.write(line)
                        total_unique += 1
                sp.unlink(missing_ok=True)
        tmp_final.replace(final_cat_path)
        return total_unique

    part_dir = final_cat_path.parent / ".tmp_cat_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    n_parts = 32
    part_handles = [open(part_dir / f"p_{i:02d}.tsv", "w", encoding="utf-8") for i in range(n_parts)]
    try:
        for sp in shard_paths:
            with gzip.open(sp, "rt", encoding="utf-8") as gz_in:
                for line in gz_in:
                    vh_str = line.split("\t", 1)[0]
                    part_handles[int(vh_str) % n_parts].write(line)
            sp.unlink(missing_ok=True)
    finally:
        for fh in part_handles:
            fh.close()

    with gzip.open(tmp_final, "wt", encoding="utf-8") as gz_out:
        gz_out.write("allele_hash\tchrom\tpos\tref\talt\tcarrier_count\n")
        for i in range(n_parts):
            p_file = part_dir / f"p_{i:02d}.tsv"
            if not p_file.is_file():
                continue
            agg: dict[int, list[object]] = {}
            with open(p_file, "r", encoding="utf-8") as fh:
                for line in fh:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) < 6:
                        continue
                    vh = int(cols[0])
                    cnt = int(cols[5])
                    if vh not in agg:
                        agg[vh] = [cols[1], int(cols[2]), cols[3], cols[4], cnt]
                    else:
                        agg[vh][4] = int(agg[vh][4]) + cnt  # type: ignore[arg-type]
            for vh, meta in sorted(agg.items(), key=lambda kv: (str(kv[1][0]), int(kv[1][1]), kv[0])):  # type: ignore[arg-type]
                gz_out.write(f"{vh}\t{meta[0]}\t{meta[1]}\t{meta[2]}\t{meta[3]}\t{meta[4]}\n")
                total_unique += 1
            p_file.unlink(missing_ok=True)

    shutil.rmtree(part_dir, ignore_errors=True)
    tmp_final.replace(final_cat_path)
    return total_unique


def commit_binary_buckets_to_tier2(
    dataset: str,
    idx_to_sid: list[str],
    spiller: HashBinaryCallSpiller,
    tier2_root: Path,
    min_free_gb: float,
) -> tuple[int, int]:
    """
    Pass 2: Load one 18-byte binary spill partition at a time via `np.fromfile`,
    sort coordinates per subject, write `static_variants.npz`, upsert
    `subject_timeline.json`, and delete the processed `.bin` partition.
    """
    spiller.close_all()
    written_subjects = 0
    total_calls = 0
    t_start = time.monotonic()

    print(
        f"[COMMIT] Assembling per-subject `static_variants.npz` across {spiller.num_buckets} "
        f"binary buckets (RSS={current_rss_mb():.0f} MB)..."
    )

    for b_idx in range(spiller.num_buckets):
        bin_path = spiller.bucket_path(b_idx)
        if not bin_path.is_file() or bin_path.stat().st_size == 0:
            bin_path.unlink(missing_ok=True)
            continue

        ensure_free_space(tier2_root, extra_bytes=128 * (1024**2), min_free_gb=min_free_gb)
        records = np.fromfile(bin_path, dtype=CALL_DTYPE)
        if records.size == 0:
            bin_path.unlink(missing_ok=True)
            continue

        order = np.lexsort((records["allele_hash"], records["pos"], records["chrom_id"], records["sid_idx"]))
        records = records[order]
        del order

        unique_sids, start_indices, counts = np.unique(
            records["sid_idx"], return_index=True, return_counts=True
        )

        for s_idx_val, start_i, cnt_i in zip(unique_sids.tolist(), start_indices.tolist(), counts.tolist()):
            sid = idx_to_sid[int(s_idx_val)]
            sub = records[start_i : start_i + cnt_i]

            if sub.size > 1:
                dup_mask = np.ones(sub.size, dtype=bool)
                same_chrom = sub["chrom_id"][1:] == sub["chrom_id"][:-1]
                same_pos = sub["pos"][1:] == sub["pos"][:-1]
                same_hash = sub["allele_hash"][1:] == sub["allele_hash"][:-1]
                dup_mask[1:] = ~(same_chrom & same_pos & same_hash)
                if not bool(dup_mask.all()):
                    sub = sub[dup_mask]

            gen_dir = get_subject_dir(dataset, "2_preprocessed", sid, "gen")
            with atomic_subject_dir(gen_dir) as staging_gen:
                np.savez_compressed(
                    staging_gen / "static_variants.npz",
                    chrom_id=sub["chrom_id"],
                    pos=sub["pos"],
                    allele_hash=sub["allele_hash"],
                    dosage=sub["dosage"],
                )

            upsert_subject_timeline(
                dataset=dataset,
                tier="2_preprocessed",
                subject_id=sid,
                modality="gen",
                static_covariates={"num_nonref_variants": int(sub.size)},
                is_static_placeholder=True,
            )
            written_subjects += 1
            total_calls += int(sub.size)

        del records
        bin_path.unlink(missing_ok=True)

        if (b_idx + 1) % 16 == 0 or (b_idx + 1) == spiller.num_buckets:
            dt_s = max(1e-3, time.monotonic() - t_start)
            print(
                f"  [COMMIT-PROGRESS] bucket={b_idx + 1}/{spiller.num_buckets} | "
                f"subjects_written={written_subjects:,} | calls={total_calls:,} | "
                f"elapsed={dt_s / 60.0:.1f}m | RSS={current_rss_mb():.0f} MB"
            )

    return written_subjects, total_calls


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1000 Genomes / WGS Step 2 (Memory-bounded 1_raw VCFs -> 2_preprocessed/<sid>/gen/static_variants.npz)."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=0,
        help="Max subjects to preprocess (default: 0 = ALL subjects).",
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
    source = args.source.resolve()
    if not source.is_dir():
        sys.exit(f"Error: Raw VCF source directory not found: {source}")

    vcfs = discover_vcf_files(source)
    if not vcfs:
        sys.exit(f"Error: No .vcf or .vcf.gz files found under {source}.")

    print(f"[DISCOVER] Found {len(vcfs)} VCF file(s) under {source} | decompressor={decompressor_name()}")

    allowed = {normalize_subject_id(str(s), args.dataset) for s in args.subjects} if args.subjects else None
    max_subj = resolve_subject_limit(args.max_subjects)

    discovered_subjects: list[str] = []
    seen_set: set[str] = set()
    # Map vcf_path -> {raw_vcf_sample_name: normalized_subject_id}
    vcf_raw_to_norm: dict[Path, dict[str, str]] = {}
    multi_sample_vcfs = 0

    for vcf_path in vcfs:
        raw_samples = peek_vcf_samples(vcf_path)
        if not raw_samples:
            stem = vcf_path.name[:-7] if vcf_path.name.lower().endswith(".vcf.gz") else vcf_path.stem
            raw_samples = [stem]
        if len(raw_samples) > 1:
            multi_sample_vcfs += 1

        mapping: dict[str, str] = {}
        for raw_s in raw_samples:
            norm_sid = normalize_subject_id(raw_s, args.dataset)
            mapping[raw_s] = norm_sid
            if allowed is not None and norm_sid not in allowed:
                continue
            gen_dir = get_subject_dir(args.dataset, "2_preprocessed", norm_sid, "gen")
            if not args.overwrite and is_modality_complete(gen_dir, ".npz", allow_static=True):
                continue
            if norm_sid not in seen_set:
                if max_subj is None or len(discovered_subjects) < max_subj:
                    seen_set.add(norm_sid)
                    discovered_subjects.append(norm_sid)

        vcf_raw_to_norm[vcf_path] = mapping

    if not discovered_subjects:
        print(f"[SUMMARY] 0 new {args.dataset} genomic subjects to preprocess (use --overwrite to rebuild).")
        return 0

    idx_to_sid = sorted(discovered_subjects)
    sid_to_idx = {sid: idx for idx, sid in enumerate(idx_to_sid)}

    tier2_root = get_tier_dir(args.dataset, "2_preprocessed")
    if args.dry_run:
        print(
            f"[DRY-RUN] Selected {len(idx_to_sid):,} subject(s) (e.g. {idx_to_sid[:5]}) across "
            f"{len(vcfs)} VCF(s) -> {tier2_root}/<subject_id>/gen/static_variants.npz "
            f"using {args.num_buckets} binary spill buckets."
        )
        return 0

    tier2_root.mkdir(parents=True, exist_ok=True)
    ensure_free_space(tier2_root, extra_bytes=512 * (1024**2), min_free_gb=args.min_free_gb)
    spiller = HashBinaryCallSpiller(tier2_root / ".tmp_gen_spill", num_buckets=args.num_buckets)
    shard_dir = tier2_root / ".tmp_cat_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    catalog_shards: list[Path] = []

    try:
        for vcf_i, vcf_path in enumerate(vcfs):
            file_map = vcf_raw_to_norm.get(vcf_path, {})
            raw_to_idx = {
                raw_s: sid_to_idx[norm_sid]
                for raw_s, norm_sid in file_map.items()
                if norm_sid in sid_to_idx
            }
            if not raw_to_idx:
                continue

            ensure_free_space(tier2_root, extra_bytes=256 * (1024**2), min_free_gb=args.min_free_gb)
            print(
                f"[VCF {vcf_i + 1}/{len(vcfs)}] Streaming {vcf_path.name} for {len(raw_to_idx):,} "
                f"target subject(s) (RSS={current_rss_mb():.0f} MB)..."
            )
            shard_path = shard_dir / f"cat_{vcf_i:04d}.tsv.gz"
            wrote_shard_rows = 0

            with gzip.open(shard_path, "wt", encoding="utf-8") as shard_gz:
                for chrom_id, pos, ref, alt, carriers in stream_vcf_nonref_calls(
                    vcf_path=vcf_path,
                    raw_sample_to_sid_idx=raw_to_idx,
                    snps_only=args.snps_only,
                    log_every_rows=args.log_every_rows,
                    max_variants=args.max_variants_per_file,
                ):
                    v_hash = hash_variant_id(chrom_id, pos, ref, alt)
                    chrom_str = ID_TO_CHROM.get(chrom_id, f"chr{chrom_id}")
                    shard_gz.write(f"{v_hash}\t{chrom_str}\t{pos}\t{ref}\t{alt}\t{len(carriers)}\n")
                    wrote_shard_rows += 1

                    for s_idx, dosage in carriers:
                        spiller.write_call(s_idx, chrom_id, pos, v_hash, dosage)

            if wrote_shard_rows > 0:
                catalog_shards.append(shard_path)
            else:
                shard_path.unlink(missing_ok=True)

        written_subjects, total_calls = commit_binary_buckets_to_tier2(
            dataset=args.dataset,
            idx_to_sid=idx_to_sid,
            spiller=spiller,
            tier2_root=tier2_root,
            min_free_gb=args.min_free_gb,
        )

        if catalog_shards:
            cat_path = tier2_root / "unique_variants.tsv.gz"
            is_disjoint_panels = multi_sample_vcfs == len(vcfs)
            n_unique = merge_catalog_shards(catalog_shards, cat_path, is_single_pass_disjoint=is_disjoint_panels)
            print(f"[CATALOG] Wrote {n_unique:,} unique variants to {cat_path} (RSS={current_rss_mb():.0f} MB)")

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2
    finally:
        spiller.cleanup_dir()
        shutil.rmtree(shard_dir, ignore_errors=True)

    print(
        f"\n[SUMMARY] Preprocessed {written_subjects:,} {args.dataset} subject(s) "
        f"({total_calls:,} non-reference calls) into Tier-2 `gen/` (final RSS={current_rss_mb():.0f} MB)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())