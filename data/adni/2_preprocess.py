#!/usr/bin/env python3
"""
data/1000_genomes/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed):
Memory-bounded, zero-scratch external binary-spill preprocessor for:
  - 1000 Genomes multi-sample `.vcf.gz` / `.vcf` panels
  - ADNI joint-called WGS `.vcf.tar` archives (`ADNI.808_indiv.*.chr1..23.vcf.tar`)
    + mitochondrial `.vcf.gz` (`adni_mito_genomes_*.vcf.gz`)
  - ADNI per-subject `*_snps.zip` archives (`002_S_0413_SNPs.vcf`), automatically
    resolving the true `<ddd_S_dddd>` ID from the filename rather than internal
    Illumina `*_MAXGT` / `*_POLY` vendor headers, and using `*_snps.zip` strictly
    as a fallback for subjects not already present in joint-called WGS panels.

Run from repo root:
    # 1000 Genomes:
    python3 data/1000_genomes/2_preprocess.py --dry-run

    # ADNI Genetics (directly from mounted drive or data/adni/1_raw/gen):
    python3 data/1000_genomes/2_preprocess.py \
      --dataset adni \
      --source ~/drive/colab_files/science_datasets/genetic_data/ADNI \
      --dry-run
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import hashlib
from io import BufferedWriter
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from typing import Iterator, TextIO
import zipfile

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
ADNI_FILENAME_SID_RE = re.compile(r"(\d{3}_S_\d{4})")
_DECOMPRESS_BIN: str | None = shutil.which("pigz") or shutil.which("gzip")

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
    "23": 23,
    "chr23": 23,
    "X": 23,
    "chrX": 23,
    "24": 24,
    "chr24": 24,
    "Y": 24,
    "chrY": 24,
    "25": 25,
    "chr25": 25,
    "26": 25,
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


@dataclass(frozen=True)
class VcfStreamSource:
    """Descriptor for a standalone `.vcf(.gz)` or an inner VCF member inside `.tar` / `.zip`."""

    outer_path: Path
    member_name: str | None = None
    container_kind: str = "file"           # "file", "tar", or "zip"
    forced_subject_id: str | None = None   # Set when filename encodes `<ddd_S_dddd>_SNPs.vcf`
    is_fallback_single_subj: bool = False  # True for `*_snps.zip` single-subject CASAVA VCFs

    @property
    def display_name(self) -> str:
        if self.member_name:
            return f"{self.outer_path.name}:{Path(self.member_name).name}"
        return self.outer_path.name

    @property
    def inner_is_gz(self) -> bool:
        target = (self.member_name or self.outer_path.name).lower()
        return target.endswith((".vcf.gz", ".vcf.bgz"))


def hash_variant_id(chrom_id: int, pos: int, ref: str, alt: str) -> int:
    """Deterministic unsigned 64-bit integer hash for `(chrom_id, pos, ref, alt)`."""
    payload = f"{chrom_id}:{pos}:{ref}:{alt}".encode("ascii", errors="ignore")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return struct.unpack("<Q", digest)[0]


class HashBinaryCallSpiller:
    """Spills 18-byte `(sid_idx, chrom_id, pos, allele_hash, dosage)` records into disk buckets."""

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


def discover_vcf_sources(
    raw_root: Path, include_snp_zips: bool = True
) -> tuple[list[VcfStreamSource], list[VcfStreamSource]]:
    """
    Discover primary VCF sources (`.vcf`, `.vcf.gz`, `.vcf.tar`) and secondary
    fallback per-subject SNP zip sources (`*_snps.zip`) without unpacking archives.
    Returns `(primary_sources, fallback_zip_sources)`.
    """
    primary: list[VcfStreamSource] = []
    fallback_zips: list[VcfStreamSource] = []

    for p in sorted(raw_root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        lower = p.name.lower()
        if "deletions" in lower:
            continue

        if lower.endswith((".vcf.gz", ".vcf.bgz", ".vcf")):
            m_sid = ADNI_FILENAME_SID_RE.search(p.name)
            primary.append(
                VcfStreamSource(
                    outer_path=p,
                    container_kind="file",
                    forced_subject_id=m_sid.group(1) if (m_sid and "_snps" in lower) else None,
                )
            )
        elif lower.endswith((".vcf.tar", ".tar", ".tar.gz", ".tgz")):
            try:
                with tarfile.open(p, "r:*") as tf:
                    for m in tf.getmembers():
                        if m.isfile() and m.name.lower().endswith((".vcf", ".vcf.gz", ".vcf.bgz")):
                            primary.append(
                                VcfStreamSource(outer_path=p, member_name=m.name, container_kind="tar")
                            )
            except tarfile.TarError as err:
                print(f"  [WARN] Could not index tar archive {p.name}: {err}", file=sys.stderr)
        elif include_snp_zips and lower.endswith(".zip"):
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        fname = Path(info.filename).name
                        if not fname.lower().endswith((".vcf", ".vcf.gz", ".vcf.bgz")):
                            continue
                        m_sid = ADNI_FILENAME_SID_RE.search(fname)
                        if m_sid:
                            fallback_zips.append(
                                VcfStreamSource(
                                    outer_path=p,
                                    member_name=info.filename,
                                    container_kind="zip",
                                    forced_subject_id=m_sid.group(1),
                                    is_fallback_single_subj=True,
                                )
                            )
                        else:
                            primary.append(
                                VcfStreamSource(outer_path=p, member_name=info.filename, container_kind="zip")
                            )
            except zipfile.BadZipFile as err:
                print(f"  [WARN] Could not index zip archive {p.name}: {err}", file=sys.stderr)

    return primary, fallback_zips


@contextmanager
def open_vcf_source_stream(src: VcfStreamSource) -> Iterator[TextIO]:
    """
    Zero-scratch streaming line reader for standalone `.vcf(.gz)`, `.tar`-wrapped
    `.vcf(.gz)`, and `.zip`-wrapped `.vcf(.gz)` files.
    """
    if src.container_kind == "file":
        with open_text_stream(src.outer_path) as lines:
            yield lines
        return

    p_extract: subprocess.Popen[bytes] | None = None
    p_decomp: subprocess.Popen[str] | None = None
    gz_wrapper: TextIO | None = None

    try:
        if src.container_kind == "tar":
            extract_cmd = ["tar", "-xOf", str(src.outer_path), str(src.member_name)]
        else:
            extract_cmd = ["unzip", "-p", str(src.outer_path), str(src.member_name)]

        if src.inner_is_gz:
            p_extract = subprocess.Popen(extract_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            assert p_extract.stdout is not None
            if _DECOMPRESS_BIN is not None:
                p_decomp = subprocess.Popen(
                    [_DECOMPRESS_BIN, "-dc"],
                    stdin=p_extract.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1024 * 1024,
                )
                p_extract.stdout.close()
                assert p_decomp.stdout is not None
                yield p_decomp.stdout
            else:
                gz_wrapper = gzip.open(p_extract.stdout, mode="rt", encoding="utf-8", errors="replace")
                yield gz_wrapper
        else:
            p_decomp = subprocess.Popen(
                extract_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1024 * 1024,
            )
            assert p_decomp.stdout is not None
            yield p_decomp.stdout
    finally:
        if gz_wrapper is not None:
            try:
                gz_wrapper.close()
            except OSError:
                pass
        for proc in (p_decomp, p_extract):
            if proc is not None:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()


def peek_source_samples(src: VcfStreamSource) -> list[str]:
    """
    Return sample identifiers for `src`. If `src.forced_subject_id` is set
    (e.g. `002_S_0413_SNPs.vcf` whose internal header has vendor lab IDs
    `11AD40929_MAXGT` / `11AD40929_POLY`), returns `[forced_subject_id]` in O(1)
    without opening the archive stream!
    """
    if src.forced_subject_id:
        return [src.forced_subject_id]

    with open_vcf_source_stream(src) as lines:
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
    src: VcfStreamSource,
    raw_sample_to_sid_idx: dict[str, int],
    snps_only: bool,
    log_every_rows: int,
    max_variants: int | None = None,
) -> Iterator[tuple[int, int, str, str, list[tuple[int, int]]]]:
    """
    Yield `(chrom_id, pos, ref, alt, [(sid_idx, dosage), ...])` for PASS variants.
    Uses `cyvcf2` when `src` is a plain file on disk without a forced filename ID,
    and uses zero-scratch streaming pipes (`tar -xOf` / `unzip -p` / `pigz -dc`)
    for `.tar` and `.zip` archive members.
    """
    if not raw_sample_to_sid_idx:
        return

    t_start = time.monotonic()
    scanned = 0
    emitted_sites = 0

    if src.container_kind == "file" and src.forced_subject_id is None:
        try:
            from cyvcf2 import VCF  # type: ignore[import-not-found]

            vcf = VCF(str(src.outer_path), samples=sorted(raw_sample_to_sid_idx.keys()))
            if vcf.samples:
                sample_idx_list = [
                    raw_sample_to_sid_idx[raw_s] for raw_s in vcf.samples if raw_s in raw_sample_to_sid_idx
                ]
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
                        f"  [PROGRESS:{src.display_name}] scanned={scanned:,} sites | active={emitted_sites:,} | "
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

    # Streaming pipe parser (handles `.vcf.tar`, `*_snps.zip`, and plain `.vcf.gz` fallback)
    with open_vcf_source_stream(src) as lines:
        col_indices: list[tuple[int, int]] = []
        for line in lines:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                header = line.rstrip("\r\n").split("\t")
                if src.forced_subject_id is not None and src.forced_subject_id in raw_sample_to_sid_idx:
                    # Single-subject Illumina CASAVA VCF (`11AD40929_MAXGT`, `11AD40929_POLY`):
                    # Prefer `_MAXGT` (col 9) rather than double-counting both columns!
                    forced_idx = raw_sample_to_sid_idx[src.forced_subject_id]
                    chosen_col = 9
                    for c_i, col_name in enumerate(header[9:], start=9):
                        if col_name.upper().endswith("_MAXGT"):
                            chosen_col = c_i
                            break
                    col_indices = [(chosen_col, forced_idx)]
                elif len(header) > 9:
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
                    f"  [PROGRESS:{src.display_name}] scanned={scanned:,} sites | active={emitted_sites:,} | "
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
            # Automatically drops `q20` low-quality rows in `*_SNPs.vcf` while keeping `PASS` and `.`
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
    """Pass 2: Load one 18-byte binary spill partition at a time and write `static_variants.npz`."""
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
        description="1000 Genomes & ADNI WGS Step 2 (Zero-scratch `.vcf.gz` / `.vcf.tar` / `*_snps.zip` -> Tier-2)."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL).")
    parser.add_argument("--num-buckets", type=int, default=128)
    parser.add_argument("--log-every-rows", type=int, default=1_000_000)
    parser.add_argument("--max-variants-per-file", type=int, default=None)
    parser.add_argument("--snps-only", action="store_true")
    parser.add_argument(
        "--skip-snp-zips",
        action="store_true",
        help="Ignore per-subject `*_snps.zip` archives completely (use only joint-called `.vcf.tar` / `.vcf.gz`).",
    )
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = args.source.expanduser().resolve()
    if not source.is_dir():
        sys.exit(f"Error: Raw VCF source directory not found: {source}")

    primary_sources, fallback_zip_sources = discover_vcf_sources(
        source, include_snp_zips=not args.skip_snp_zips
    )
    if not primary_sources and not fallback_zip_sources:
        sys.exit(f"Error: No .vcf, .vcf.gz, .vcf.tar, or *_snps.zip files found under {source}.")

    print(
        f"[DISCOVER] Found {len(primary_sources)} primary VCF stream(s) and "
        f"{len(fallback_zip_sources)} fallback `*_snps.zip` member(s) under {source} | "
        f"decompressor={decompressor_name()}"
    )

    allowed = {normalize_subject_id(str(s), args.dataset) for s in args.subjects} if args.subjects else None
    max_subj = resolve_subject_limit(args.max_subjects)

    discovered_subjects: list[str] = []
    seen_target_set: set[str] = set()
    covered_by_primary_wgs: set[str] = set()
    source_raw_to_norm: dict[VcfStreamSource, dict[str, str]] = {}
    active_sources: list[VcfStreamSource] = []
    multi_sample_count = 0

    # 1. Index primary joint-called panels FIRST (`.vcf.tar`, `.vcf.gz`)
    #    Reuse sample headers across sibling `.vcf.tar` files from the same panel prefix to avoid 23 tar peeks!
    cached_panel_samples: dict[str, list[str]] = {}
    for src in primary_sources:
        panel_prefix = re.sub(r"\.chr[0-9XYM]+\.vcf.*$", "", src.outer_path.name)
        if panel_prefix != src.outer_path.name and panel_prefix in cached_panel_samples:
            raw_samples = cached_panel_samples[panel_prefix]
        else:
            raw_samples = peek_source_samples(src)
            if panel_prefix != src.outer_path.name and raw_samples:
                cached_panel_samples[panel_prefix] = raw_samples

        if not raw_samples:
            stem = Path(src.member_name or src.outer_path.name).name.split(".vcf")[0]
            raw_samples = [stem]
        if len(raw_samples) > 1:
            multi_sample_count += 1

        mapping: dict[str, str] = {}
        for raw_s in raw_samples:
            norm_sid = normalize_subject_id(raw_s, args.dataset)
            covered_by_primary_wgs.add(norm_sid)
            mapping[raw_s] = norm_sid
            if allowed is not None and norm_sid not in allowed:
                continue
            gen_dir = get_subject_dir(args.dataset, "2_preprocessed", norm_sid, "gen")
            if not args.overwrite and is_modality_complete(gen_dir, ".npz", allow_static=True):
                continue
            if norm_sid not in seen_target_set:
                if max_subj is None or len(discovered_subjects) < max_subj:
                    seen_target_set.add(norm_sid)
                    discovered_subjects.append(norm_sid)

        source_raw_to_norm[src] = mapping
        active_sources.append(src)

    # 2. Index `*_snps.zip` members ONLY for subjects NOT already in `covered_by_primary_wgs`
    fallback_added_subjects = 0
    for z_src in fallback_zip_sources:
        raw_samples = peek_source_samples(z_src)
        if not raw_samples:
            continue
        raw_s = raw_samples[0]
        norm_sid = normalize_subject_id(raw_s, args.dataset)
        if norm_sid in covered_by_primary_wgs:
            continue
        if allowed is not None and norm_sid not in allowed:
            continue
        gen_dir = get_subject_dir(args.dataset, "2_preprocessed", norm_sid, "gen")
        if not args.overwrite and is_modality_complete(gen_dir, ".npz", allow_static=True):
            continue
        if norm_sid not in seen_target_set:
            if max_subj is not None and len(discovered_subjects) >= max_subj:
                continue
            seen_target_set.add(norm_sid)
            discovered_subjects.append(norm_sid)
            fallback_added_subjects += 1
        source_raw_to_norm[z_src] = {raw_s: norm_sid}
        active_sources.append(z_src)

    if fallback_zip_sources:
        print(
            f"[PRIORITY] Joint-called WGS panels cover {len(covered_by_primary_wgs):,} subject(s); "
            f"`*_snps.zip` fallback queued {fallback_added_subjects:,} additional subject(s)."
        )

    if not discovered_subjects:
        print(f"[SUMMARY] 0 new {args.dataset} genomic subjects to preprocess (use --overwrite to rebuild).")
        return 0

    idx_to_sid = sorted(discovered_subjects)
    sid_to_idx = {sid: idx for idx, sid in enumerate(idx_to_sid)}

    tier2_root = get_tier_dir(args.dataset, "2_preprocessed")
    if args.dry_run:
        active_with_targets = [
            s for s in active_sources
            if any(ns in sid_to_idx for ns in source_raw_to_norm.get(s, {}).values())
        ]
        print(
            f"[DRY-RUN] Selected {len(idx_to_sid):,} subject(s) (e.g. {idx_to_sid[:5]}) across "
            f"{len(active_with_targets)} active VCF stream(s) -> {tier2_root}/<subject_id>/gen/static_variants.npz "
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

    runnable_sources = [
        s for s in active_sources
        if any(ns in sid_to_idx for ns in source_raw_to_norm.get(s, {}).values())
    ]

    try:
        for src_i, src in enumerate(runnable_sources):
            file_map = source_raw_to_norm.get(src, {})
            raw_to_idx = {
                raw_s: sid_to_idx[norm_sid]
                for raw_s, norm_sid in file_map.items()
                if norm_sid in sid_to_idx
            }
            if not raw_to_idx:
                continue

            ensure_free_space(tier2_root, extra_bytes=256 * (1024**2), min_free_gb=args.min_free_gb)
            print(
                f"[VCF {src_i + 1}/{len(runnable_sources)}] Streaming {src.display_name} "
                f"for {len(raw_to_idx):,} target subject(s) (RSS={current_rss_mb():.0f} MB)..."
            )
            shard_path = shard_dir / f"cat_{src_i:04d}.tsv.gz"
            wrote_shard_rows = 0

            with gzip.open(shard_path, "wt", encoding="utf-8") as shard_gz:
                for chrom_id, pos, ref, alt, carriers in stream_vcf_nonref_calls(
                    src=src,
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
            is_disjoint_panels = (multi_sample_count == len(runnable_sources)) and (fallback_added_subjects == 0)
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