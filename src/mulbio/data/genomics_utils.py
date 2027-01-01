"""
data/genomics_utils.py

Shared memory-bounded genomic preprocessing (zero-scratch `.vcf` / `.vcf.gz` /
`.vcf.tar` / `*_snps.zip` -> 18-byte binary spill buckets -> `static_variants.npz`)
and chromosome-partitioned 50 kb Set-BPE haplotype tensorization (`static_gen.pt`).

Dataset scripts (`data/1000_genomes/*` and `data/adni/*`) call into these library
functions with their fixed dataset constants rather than cross-executing scripts.
"""

from __future__ import annotations

import gc
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, cast

import numpy as np
import torch

from mulbio.data.utils import (
    atomic_subject_dir,
    current_rss_mb,
    decompressor_name,
    deterministic_train_subset,
    ensure_free_space,
    get_subject_dir,
    get_tier_dir,
    is_modality_complete,
    normalize_subject_id,
    open_text_stream,
    resolve_subject_limit,
    save_tensor_atomic,
    sync_tier3_timeline,
    upsert_subject_timeline,
)

CHROM_LINEAR_STRIDE = 250_000_000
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
    "NC_012920.1": 25,
    "rCRS": 25,
}
ID_TO_CHROM: dict[int, str] = {
    **{i: f"chr{i}" for i in range(1, 23)},
    23: "chrX",
    24: "chrY",
    25: "chrM",
}


# ---------------------------------------------------------------------------
# Step 2 Shared Engine: Zero-Scratch VCF/Tar/Zip Streaming -> `static_variants.npz`
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VcfStreamSource:
    outer_path: Path
    member_name: str | None = None
    container_kind: str = "file"  # "file", "tar", or "zip"
    forced_subject_id: str | None = None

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
    payload = f"{chrom_id}:{pos}:{ref}:{alt}".encode("ascii", errors="ignore")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return struct.unpack("<Q", digest)[0]


class HashBinaryCallSpiller:
    def __init__(
        self, spill_dir: Path, num_buckets: int = 128, *, resume: bool = False
    ) -> None:
        """Open the spill buckets.

        Args:
            spill_dir: Directory holding one append-only `.bin` per bucket.
            num_buckets: Bucket count. A resumed run must use the same value, or
                `sid_idx % num_buckets` sends a subject's calls to a different
                file than the one already holding them.
            resume: Keep whatever is already in `spill_dir` instead of wiping it.
                Only meaningful alongside a checkpoint recording each bucket's
                length, since a run that died mid-source left a partial tail that
                `truncate_to` has to remove first.
        """
        self.spill_dir = spill_dir
        self.num_buckets = num_buckets
        if self.spill_dir.exists() and not resume:
            shutil.rmtree(self.spill_dir)
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        self._handles: dict[int, IO[bytes]] = {}

    def bucket_path(self, b_idx: int) -> Path:
        return self.spill_dir / f"calls_{b_idx:03d}.bin"

    def write_call(
        self, sid_idx: int, chrom_id: int, pos: int, v_hash: int, dosage: int
    ) -> None:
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

    def bucket_sizes(self) -> dict[int, int]:
        """Byte length of every bucket, after flushing.

        Taken as a checkpoint once a source VCF has been fully consumed: the
        records are fixed width and appended in order, so these lengths are
        exactly the point to roll back to if the next source dies part-way.
        """
        self.close_all()
        sizes: dict[int, int] = {}
        for b_idx in range(self.num_buckets):
            path = self.bucket_path(b_idx)
            sizes[b_idx] = path.stat().st_size if path.is_file() else 0
        return sizes

    def truncate_to(self, sizes: Mapping[int, int]) -> int:
        """Roll every bucket back to a recorded length, discarding partial writes.

        A run interrupted part-way through a VCF leaves that VCF's calls spread
        across the buckets. Replaying the VCF would duplicate them, so the tail
        written since the last checkpoint is dropped first.

        Args:
            sizes: Bucket index to byte length, as returned by `bucket_sizes`.

        Returns:
            Bytes discarded.
        """
        self.close_all()
        dropped = 0
        for b_idx in range(self.num_buckets):
            path = self.bucket_path(b_idx)
            want = int(sizes.get(b_idx, 0))
            if not path.is_file():
                continue
            have = path.stat().st_size
            if have > want:
                with open(path, "r+b") as fh:
                    fh.truncate(want)
                dropped += have - want
        return dropped

    def cleanup_dir(self) -> None:
        self.close_all()
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)


def _fast_first_vcf_in_tar(tar_path: Path) -> list[str]:
    if tar_path.name.lower().endswith(".vcf.tar"):
        with tarfile.open(tar_path, "r") as tf:
            first = tf.next()
            if (
                first is not None
                and first.isfile()
                and first.name.lower().endswith((".vcf", ".vcf.gz", ".vcf.bgz"))
            ):
                return [first.name]
    out: list[str] = []
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf:
            if m.isfile() and m.name.lower().endswith((".vcf", ".vcf.gz", ".vcf.bgz")):
                out.append(m.name)
    return out


def discover_vcf_sources(
    raw_root: Path,
    include_tar: bool = True,
    include_snp_zips: bool = True,
) -> tuple[list[VcfStreamSource], list[VcfStreamSource]]:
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
                    forced_subject_id=(
                        m_sid.group(1) if (m_sid and "_snps" in lower) else None
                    ),
                )
            )
        elif include_tar and lower.endswith((".vcf.tar", ".tar", ".tar.gz", ".tgz")):
            try:
                for member_name in _fast_first_vcf_in_tar(p):
                    primary.append(
                        VcfStreamSource(
                            outer_path=p, member_name=member_name, container_kind="tar"
                        )
                    )
            except (tarfile.TarError, OSError) as err:
                print(
                    f"  [WARN] Could not index tar archive {p.name}: {err}",
                    file=sys.stderr,
                )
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
                                )
                            )
                        else:
                            primary.append(
                                VcfStreamSource(
                                    outer_path=p,
                                    member_name=info.filename,
                                    container_kind="zip",
                                )
                            )
            except (zipfile.BadZipFile, OSError) as err:
                print(
                    f"  [WARN] Could not index zip archive {p.name}: {err}",
                    file=sys.stderr,
                )

    return primary, fallback_zips


@contextmanager
def open_vcf_source_stream(src: VcfStreamSource) -> Iterator[IO[str]]:
    if src.container_kind == "file":
        with open_text_stream(src.outer_path) as lines:
            yield lines
        return

    p_extract: subprocess.Popen[bytes] | None = None
    p_decomp: subprocess.Popen[str] | None = None
    gz_wrapper: IO[str] | None = None

    try:
        extract_cmd = (
            ["tar", "-xOf", str(src.outer_path), str(src.member_name)]
            if src.container_kind == "tar"
            else ["unzip", "-p", str(src.outer_path), str(src.member_name)]
        )
        if src.inner_is_gz:
            p_extract = subprocess.Popen(
                extract_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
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
                gz_wrapper = gzip.open(
                    p_extract.stdout, mode="rt", encoding="utf-8", errors="replace"
                )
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


_SEQUENCE_ALLELE_RE = re.compile(r"^[ACGTN]+$")


def _is_valid_alt_allele(ref: str, alt: str, snps_only: bool) -> bool:
    if not alt or _SEQUENCE_ALLELE_RE.match(alt) is None:
        return False
    if snps_only and (len(ref) != 1 or len(alt) != 1):
        return False
    return True


def _parse_gt_alt_dosages(gt_str: str, n_alts: int) -> list[tuple[int, int]]:
    gt_core = gt_str.split(":", 1)[0]
    if not gt_core or "." in gt_core:
        return []
    if n_alts == 1:
        if gt_core in ("0|1", "1|0", "0/1", "1/0"):
            return [(1, 1)]
        if gt_core in ("1|1", "1/1", "1"):
            return [(1, 1 if gt_core == "1" else 2)]

    sep = "|" if "|" in gt_core else ("/" if "/" in gt_core else None)
    alleles = gt_core.split(sep) if sep else [gt_core]
    counts: dict[int, int] = {}
    for a in alleles:
        if a.isdigit():
            idx = int(a)
            if 1 <= idx <= n_alts:
                counts[idx] = counts.get(idx, 0) + 1
    return list(counts.items())


_BGZF_MAGIC = b"\x1f\x8b\x08\x04"


def _first_corrupt_gzip_offset(path: Path) -> int | None:
    """Whole-stream check for a plain (non-BGZF) gzip file.

    Returns 0 on failure rather than a true offset: a single deflate stream has
    no block boundaries to report, and the remedy -- re-download -- is the same.
    """
    import gzip

    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(8 * 1024 * 1024):
                pass
    except (OSError, EOFError):
        return 0
    return None


def first_corrupt_bgzf_offset(path: Path) -> int | None:
    """Byte offset of the first BGZF block that will not inflate, or None if clean.

    The download checks size and the trailing EOF marker. Neither sees an
    interior block going bad, so a file can verify on arrival and then fail
    hours into a streaming pass -- which is what a 24-chromosome 1000 Genomes
    run did at chr13, five hours in.

    Walks the block chain and inflates each payload, which is the only way to
    catch a damaged deflate stream. Runs at roughly disk speed.

    Args:
        path: The `.vcf.gz` (or any BGZF file) to check.

    Returns:
        The offset of the first bad block, or None when every block inflates.
    """
    import zlib

    offset = 0
    with path.open("rb") as fh:
        while True:
            header = fh.read(18)
            if not header:
                return None  # clean EOF
            if len(header) < 18 or not header.startswith(_BGZF_MAGIC):
                if offset == 0:
                    # Not BGZF at all -- a plain gzip VCF, which is legitimate.
                    # Fall back to a whole-stream decompress rather than calling
                    # a perfectly good file corrupt.
                    return _first_corrupt_gzip_offset(path)
                return offset
            # BSIZE lives in the BC extra subfield: total block length - 1.
            bsize = int.from_bytes(header[16:18], "little") + 1
            if bsize <= 18:
                return offset
            body = fh.read(bsize - 18)
            if len(body) != bsize - 18:
                return offset  # truncated mid-block
            try:
                zlib.decompress(body[:-8], -zlib.MAX_WBITS)
            except zlib.error:
                return offset
            offset += bsize


def verify_bgzf_sources(
    paths: Sequence[Path], *, use_cache: bool = True
) -> list[tuple[Path, int]]:
    """Check every file, returning `(path, bad_offset)` for each corrupt one.

    Results are cached in a sibling `.bgzf_ok` marker keyed on size and mtime, so
    a re-run after re-downloading one chromosome re-checks only that file.

    Args:
        paths: Files to verify.
        use_cache: Honour and write the `.bgzf_ok` markers. Pass False to force
            a full re-check.

    Returns:
        One entry per corrupt file; empty when all are readable.
    """
    bad: list[tuple[Path, int]] = []
    for path in paths:
        if not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        stamp = f"{stat.st_size}:{int(stat.st_mtime)}"
        marker = path.with_suffix(path.suffix + ".bgzf_ok")
        if use_cache and marker.is_file():
            try:
                if marker.read_text(encoding="utf-8").strip() == stamp:
                    continue
            except OSError:
                pass
        offset = first_corrupt_bgzf_offset(path)
        if offset is None:
            if use_cache:
                try:
                    marker.write_text(stamp, encoding="utf-8")
                except OSError:
                    pass
        else:
            bad.append((path, offset))
    return bad


def _iter_vcf_records(vcf: Any, src: Any) -> Iterator[Any]:
    """Yield VCF records, turning an htslib decode failure into a usable error.

    cyvcf2 surfaces a corrupt BGZF block as `error parsing variant with
    bcf_read error-code: 0 and ret: -2`, which names neither the file nor the
    remedy. Such a file passes download verification: its byte count is right
    and its trailing BGZF EOF marker is intact, because only an interior block
    is damaged.
    """
    iterator = iter(vcf)
    n_read = 0
    while True:
        try:
            record = next(iterator)
        except StopIteration:
            return
        except Exception as exc:  # noqa: BLE001 -- htslib raises bare Exception
            try:
                size = src.outer_path.stat().st_size
            except OSError:
                size = -1
            raise RuntimeError(
                f"{src.display_name}: htslib failed to decode a record after "
                f"{n_read:,} sites ({size:,} bytes on disk). Underlying error: "
                f"{exc}. This is a corrupt BGZF block, not a malformed VCF -- the "
                "file's size and its trailing EOF marker are both intact, which "
                "is why it passed download verification. Delete "
                f"{src.outer_path} and re-download that chromosome, then re-run; "
                "chromosomes already completed are kept and will be skipped."
            ) from exc
        n_read += 1
        yield record


def stream_vcf_nonref_calls(
    src: VcfStreamSource,
    raw_sample_to_sid_idx: dict[str, int],
    snps_only: bool,
    log_every_rows: int,
    max_variants: int | None = None,
) -> Iterator[tuple[int, int, str, str, list[tuple[int, int]]]]:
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
                    raw_sample_to_sid_idx[raw_s]
                    for raw_s in vcf.samples
                    if raw_s in raw_sample_to_sid_idx
                ]
            elif len(raw_sample_to_sid_idx) == 1:
                sample_idx_list = [next(iter(raw_sample_to_sid_idx.values()))]
            else:
                sample_idx_list = []

            if not sample_idx_list:
                return

            for var in _iter_vcf_records(vcf, src):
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
                raw_var_alts = [str(a).upper() if a else "" for a in (var.ALT or ())]
                valid_alt_indices = [
                    idx
                    for idx, a in enumerate(raw_var_alts, start=1)
                    if _is_valid_alt_allele(ref, a, snps_only)
                ]
                if not valid_alt_indices:
                    if max_variants is not None and scanned >= max_variants:
                        break
                    continue
                if var.num_het == 0 and var.num_hom_alt == 0:
                    if max_variants is not None and scanned >= max_variants:
                        break
                    continue

                if len(raw_var_alts) == 1:
                    alt = raw_var_alts[0]
                    carriers: list[tuple[int, int]] = []
                    for s_idx, gt in zip(sample_idx_list, var.genotypes, strict=False):
                        dos = (1 if gt[0] == 1 else 0) + (
                            1 if (len(gt) > 1 and gt[1] == 1) else 0
                        )
                        if dos > 0:
                            carriers.append((s_idx, min(2, dos)))
                    if carriers:
                        emitted_sites += 1
                        yield chrom_id, int(var.POS), ref, alt, carriers
                else:
                    valid_set = set(valid_alt_indices)
                    per_alt: dict[int, dict[int, int]] = defaultdict(dict)
                    for s_idx, gt in zip(sample_idx_list, var.genotypes, strict=False):
                        alleles_to_check = (gt[0], gt[1]) if len(gt) > 1 else (gt[0],)
                        for allele_idx in alleles_to_check:
                            if allele_idx in valid_set:
                                d_map = per_alt[allele_idx]
                                d_map[s_idx] = min(2, d_map.get(s_idx, 0) + 1)
                    for alt_idx in sorted(per_alt):
                        emitted_sites += 1
                        yield chrom_id, int(var.POS), ref, raw_var_alts[
                            alt_idx - 1
                        ], list(per_alt[alt_idx].items())

                if max_variants is not None and scanned >= max_variants:
                    break
            return
        except ImportError:
            pass

    with open_vcf_source_stream(src) as lines:
        col_indices: list[tuple[int, int]] = []
        for line in lines:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                header = line.rstrip("\r\n").split("\t")
                if (
                    src.forced_subject_id is not None
                    and src.forced_subject_id in raw_sample_to_sid_idx
                ):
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
            if fixed_cols[6] not in ("PASS", "."):
                if max_variants is not None and scanned >= max_variants:
                    break
                continue
            chrom_id = CHROM_TO_ID.get(fixed_cols[0])
            if chrom_id is None:
                continue

            pos = int(fixed_cols[1])
            ref = fixed_cols[3].upper()
            raw_alts = [a.upper() for a in fixed_cols[4].split(",")]
            n_alts = len(raw_alts)
            valid_alt_indices = [
                idx
                for idx, a in enumerate(raw_alts, start=1)
                if _is_valid_alt_allele(ref, a, snps_only)
            ]
            if not valid_alt_indices:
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
                    if (
                        gt_f.startswith(("0|0", "0/0", "./.", ".|.", "0:"))
                        or gt_f == "0"
                    ):
                        continue
                    for _, dos in _parse_gt_alt_dosages(gt_f, 1):
                        carriers.append((s_idx, min(2, dos)))
                if carriers:
                    emitted_sites += 1
                    yield chrom_id, pos, ref, alt, carriers
            else:
                valid_set = set(valid_alt_indices)
                per_alt_carriers: dict[int, list[tuple[int, int]]] = defaultdict(list)
                for col_i, s_idx in col_indices:
                    if col_i >= len(parts):
                        continue
                    gt_f = parts[col_i]
                    if (
                        gt_f.startswith(("0|0", "0/0", "./.", ".|.", "0:"))
                        or gt_f == "0"
                    ):
                        continue
                    for alt_idx, dos in _parse_gt_alt_dosages(gt_f, n_alts):
                        if alt_idx in valid_set:
                            per_alt_carriers[alt_idx].append((s_idx, min(2, dos)))
                for alt_idx in sorted(per_alt_carriers):
                    emitted_sites += 1
                    yield chrom_id, pos, ref, raw_alts[alt_idx - 1], per_alt_carriers[
                        alt_idx
                    ]

            if max_variants is not None and scanned >= max_variants:
                break


def _merge_catalog_shards(
    shard_paths: list[Path], final_cat_path: Path, is_single_pass_disjoint: bool
) -> int:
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
    part_handles = [
        open(part_dir / f"p_{i:02d}.tsv", "w", encoding="utf-8") for i in range(n_parts)
    ]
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
            with open(p_file, encoding="utf-8") as fh:
                for line in fh:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) < 6:
                        continue
                    vh = int(cols[0])
                    cnt = int(cols[5])
                    if vh not in agg:
                        agg[vh] = [cols[1], int(cols[2]), cols[3], cols[4], cnt]
                    else:
                        agg[vh][4] = int(cast(int, agg[vh][4])) + cnt
            for vh, meta in sorted(
                agg.items(),
                key=lambda kv: (str(kv[1][0]), int(cast(int, kv[1][1])), kv[0]),
            ):
                gz_out.write(
                    f"{vh}\t{meta[0]}\t{meta[1]}\t{meta[2]}\t{meta[3]}\t{meta[4]}\n"
                )
                total_unique += 1
            p_file.unlink(missing_ok=True)

    shutil.rmtree(part_dir, ignore_errors=True)
    tmp_final.replace(final_cat_path)
    return total_unique


def _commit_binary_buckets_to_tier2(
    dataset: str,
    idx_to_sid: list[str],
    spiller: HashBinaryCallSpiller,
    tier2_root: Path,
    min_free_gb: float,
) -> tuple[int, int]:
    spiller.close_all()
    written_subjects = 0
    total_calls = 0
    t_start = time.monotonic()

    print(
        f"[GEN-COMMIT] Assembling per-subject `static_variants.npz` across {spiller.num_buckets} "
        f"binary buckets (RSS={current_rss_mb():.0f} MB)..."
    )

    for b_idx in range(spiller.num_buckets):
        bin_path = spiller.bucket_path(b_idx)
        if not bin_path.is_file() or bin_path.stat().st_size == 0:
            bin_path.unlink(missing_ok=True)
            continue

        ensure_free_space(
            tier2_root, extra_bytes=128 * (1024**2), min_free_gb=min_free_gb
        )
        records = np.fromfile(bin_path, dtype=CALL_DTYPE)
        if records.size == 0:
            bin_path.unlink(missing_ok=True)
            continue

        order = np.lexsort(
            (
                records["allele_hash"],
                records["pos"],
                records["chrom_id"],
                records["sid_idx"],
            )
        )
        records = records[order]
        del order

        unique_sids, start_indices, counts = np.unique(
            records["sid_idx"], return_index=True, return_counts=True
        )

        for s_idx_val, start_i, cnt_i in zip(
            unique_sids.tolist(), start_indices.tolist(), counts.tolist(), strict=True
        ):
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
                f"  [GEN-COMMIT-PROGRESS] bucket={b_idx + 1}/{spiller.num_buckets} | "
                f"subjects_written={written_subjects:,} | calls={total_calls:,} | "
                f"elapsed={dt_s / 60.0:.1f}m | RSS={current_rss_mb():.0f} MB"
            )

    return written_subjects, total_calls


_CHECKPOINT_NAME = ".gen_resume.json"
_CHECKPOINT_VERSION = 1


def _resume_fingerprint(
    sources: Sequence[Any], idx_to_sid: Sequence[str], num_buckets: int
) -> str:
    """Identify the run a checkpoint belongs to.

    A bucket holds calls keyed by `sid_idx % num_buckets`, and `sid_idx` comes
    from position in the subject list. Resuming against a different subject set,
    a different bucket count or a different source list would append new calls
    under indices that mean something else, silently mixing two runs. Any change
    to those three invalidates the checkpoint.
    """
    payload = json.dumps(
        {
            "v": _CHECKPOINT_VERSION,
            "buckets": int(num_buckets),
            "sources": [str(getattr(src, "display_name", src)) for src in sources],
            "subjects": list(idx_to_sid),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_resume_state(
    tier2_root: Path, fingerprint: str
) -> tuple[int, dict[int, int]] | None:
    """The `(next source index, bucket sizes)` to resume from, or None.

    Returns None whenever the checkpoint is absent, unreadable, from another
    version, or written for a different run -- in every case the safe answer is
    to start over rather than append to state that means something else.
    """
    path = tier2_root / _CHECKPOINT_NAME
    if not path.is_file():
        return None
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(blob, dict):
        return None
    if blob.get("version") != _CHECKPOINT_VERSION:
        return None
    if blob.get("fingerprint") != fingerprint:
        return None
    raw_sizes = blob.get("bucket_sizes")
    if not isinstance(raw_sizes, dict):
        return None
    try:
        sizes = {int(k): int(v) for k, v in raw_sizes.items()}
        next_index = int(blob["next_source_index"])
    except (KeyError, TypeError, ValueError):
        return None
    return next_index, sizes


def _write_resume_state(
    tier2_root: Path,
    fingerprint: str,
    next_index: int,
    sizes: Mapping[int, int],
    shards: Sequence[Path],
) -> None:
    """Record progress after a source VCF has been fully consumed.

    Written via a temporary file and replaced, so a crash during the write
    leaves the previous checkpoint intact rather than a truncated one.
    """
    path = tier2_root / _CHECKPOINT_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {
                "version": _CHECKPOINT_VERSION,
                "fingerprint": fingerprint,
                "next_source_index": int(next_index),
                "bucket_sizes": {str(k): int(v) for k, v in sizes.items()},
                "catalog_shards": [p.name for p in shards],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def run_genomics_preprocess(
    *,
    dataset: str,
    raw_source: Path,
    subjects: list[str] | None = None,
    max_subjects: int = 0,
    num_buckets: int = 128,
    log_every_rows: int = 1_000_000,
    max_variants_per_file: int | None = None,
    snps_only: bool = False,
    include_tar: bool = True,
    include_snp_zips: bool = True,
    valid_subject_id_fn: Callable[[str], bool] | None = None,
    min_free_gb: float = 20.0,
    overwrite: bool = False,
    dry_run: bool = False,
) -> int:
    """Dataset-scoped VCF/tar/zip binary-spill preprocessor writing Tier-2 `gen/static_variants.npz`."""
    primary_sources, fallback_zip_sources = discover_vcf_sources(
        raw_source, include_tar=include_tar, include_snp_zips=include_snp_zips
    )
    if not primary_sources and not fallback_zip_sources:
        print(
            f"[GEN-DISCOVER] No VCF archives found under {raw_source}; skipping `gen`."
        )
        return 0

    print(
        f"[GEN-DISCOVER:{dataset}] Found {len(primary_sources)} primary VCF stream(s) and "
        f"{len(fallback_zip_sources)} fallback `*_snps.zip` member(s) under {raw_source} | "
        f"decompressor={decompressor_name()}"
    )

    allowed = (
        {normalize_subject_id(str(s), dataset) for s in subjects} if subjects else None
    )
    max_subj = resolve_subject_limit(max_subjects)

    discovered_subjects: list[str] = []
    seen_target_set: set[str] = set()
    covered_by_primary_wgs: set[str] = set()
    source_raw_to_norm: dict[VcfStreamSource, dict[str, str]] = {}
    active_sources: list[VcfStreamSource] = []
    multi_sample_count = 0
    skipped_unmapped_files: list[str] = []

    cached_panel_samples: dict[str, list[str]] = {}
    for src in primary_sources:
        panel_prefix = re.sub(
            r"\.chr(?:[0-9]{1,2}|X|Y|MT|M)\b.*\.vcf(?:\.gz|\.bgz)?$",
            "",
            src.outer_path.name,
            flags=re.IGNORECASE,
        )
        if panel_prefix != src.outer_path.name and panel_prefix in cached_panel_samples:
            raw_samples = cached_panel_samples[panel_prefix]
        else:
            raw_samples = peek_source_samples(src)
            if panel_prefix != src.outer_path.name and raw_samples:
                cached_panel_samples[panel_prefix] = raw_samples

        if not raw_samples:
            stem = Path(src.member_name or src.outer_path.name).name.split(".vcf")[0]
            raw_samples = [stem]

        mapping: dict[str, str] = {}
        for raw_s in raw_samples:
            norm_sid = normalize_subject_id(raw_s, dataset)
            if valid_subject_id_fn is not None and not valid_subject_id_fn(norm_sid):
                continue
            covered_by_primary_wgs.add(norm_sid)
            mapping[raw_s] = norm_sid
            if allowed is not None and norm_sid not in allowed:
                continue
            gen_dir = get_subject_dir(dataset, "2_preprocessed", norm_sid, "gen")
            if not overwrite and is_modality_complete(
                gen_dir, ".npz", allow_static=True
            ):
                continue
            if norm_sid not in seen_target_set:
                if max_subj is None or len(discovered_subjects) < max_subj:
                    seen_target_set.add(norm_sid)
                    discovered_subjects.append(norm_sid)

        if not mapping:
            skipped_unmapped_files.append(f"{src.display_name} (e.g. {raw_samples[0]})")
            continue

        if len(raw_samples) > 1:
            multi_sample_count += 1
        source_raw_to_norm[src] = mapping
        active_sources.append(src)

    if skipped_unmapped_files:
        print(
            f"[GEN-SKIP-UNMAPPED] Ignored {len(skipped_unmapped_files)} VCF(s) without valid `{dataset}` "
            f"subject IDs: {', '.join(skipped_unmapped_files)}"
        )

    fallback_added_subjects = 0
    for z_src in fallback_zip_sources:
        raw_samples = peek_source_samples(z_src)
        if not raw_samples:
            continue
        raw_s = raw_samples[0]
        norm_sid = normalize_subject_id(raw_s, dataset)
        if valid_subject_id_fn is not None and not valid_subject_id_fn(norm_sid):
            continue
        if norm_sid in covered_by_primary_wgs:
            continue
        if allowed is not None and norm_sid not in allowed:
            continue
        gen_dir = get_subject_dir(dataset, "2_preprocessed", norm_sid, "gen")
        if not overwrite and is_modality_complete(gen_dir, ".npz", allow_static=True):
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
            f"[GEN-PRIORITY] Joint-called WGS panels cover {len(covered_by_primary_wgs):,} subject(s); "
            f"`*_snps.zip` fallback queued {fallback_added_subjects:,} additional subject(s)."
        )

    if not discovered_subjects:
        print(
            f"[GEN-SUMMARY] 0 new {dataset} genomic subjects to preprocess (use --overwrite to rebuild)."
        )
        return 0

    idx_to_sid = sorted(discovered_subjects)
    sid_to_idx = {sid: idx for idx, sid in enumerate(idx_to_sid)}
    tier2_root = get_tier_dir(dataset, "2_preprocessed")

    runnable_sources = [
        s
        for s in active_sources
        if any(ns in sid_to_idx for ns in source_raw_to_norm.get(s, {}).values())
    ]

    if dry_run:
        print(
            f"[DRY-RUN:GEN] Selected {len(idx_to_sid):,} {dataset} subject(s) (e.g. {idx_to_sid[:5]}) across "
            f"{len(runnable_sources)} active VCF stream(s) -> {tier2_root}/<subject_id>/gen/static_variants.npz"
        )
        return len(idx_to_sid)

    tier2_root.mkdir(parents=True, exist_ok=True)
    ensure_free_space(tier2_root, extra_bytes=512 * (1024**2), min_free_gb=min_free_gb)
    # A full pass over 1000 Genomes is days of streaming, so an interruption --
    # a corrupt archive, an OOM, a reboot -- must not cost all of it. The spill
    # buckets are append-only and already durable on disk; what was missing was a
    # record of where each one stood when the last VCF finished.
    resume_fp = _resume_fingerprint(runnable_sources, idx_to_sid, num_buckets)
    resume_state = None if overwrite else _load_resume_state(tier2_root, resume_fp)
    first_source_index = 0
    spiller = HashBinaryCallSpiller(
        tier2_root / ".tmp_gen_spill",
        num_buckets=num_buckets,
        resume=resume_state is not None,
    )
    if resume_state is not None:
        first_source_index, recorded_sizes = resume_state
        dropped = spiller.truncate_to(recorded_sizes)
        print(
            f"[GEN-RESUME] Continuing from VCF {first_source_index + 1}/"
            f"{len(runnable_sources)}; discarded {dropped:,} byte(s) of calls from "
            "the VCF that was interrupted."
        )
    # Check every archive before the streaming pass rather than discovering a bad
    # block part-way through it. A 1000 Genomes run reached chr13 after five
    # hours and died there; this reports the same fault in minutes, and names
    # every bad file at once so one re-download round fixes all of them.
    if os.environ.get("MULBIO_SKIP_BGZF_VERIFY", "").strip().lower() not in (
        "1",
        "true",
        "yes",
    ):
        to_check = [
            src.outer_path
            for src in runnable_sources
            if src.container_kind == "file" and src.outer_path.suffix == ".gz"
        ]
        if to_check:
            print(
                f"[GEN-VERIFY] Checking {len(to_check)} archive(s) for corrupt BGZF "
                "blocks before streaming..."
            )
            corrupt = verify_bgzf_sources(to_check)
            if corrupt:
                listing = "\n".join(
                    f"    {p}  (first bad block at byte {off:,})" for p, off in corrupt
                )
                raise RuntimeError(
                    f"{len(corrupt)} of {len(to_check)} archive(s) hold a corrupt "
                    f"BGZF block and cannot be streamed:\n{listing}\n"
                    "Each downloaded with the right byte count and an intact "
                    "trailing EOF marker, so this was invisible to download "
                    "verification. Delete the files listed above and re-download "
                    "them, then re-run. Set MULBIO_SKIP_BGZF_VERIFY=1 to skip this "
                    "check."
                )
            print(f"[GEN-VERIFY] All {len(to_check)} archive(s) readable.")

    shard_dir = tier2_root / ".tmp_cat_shards"
    if shard_dir.exists() and resume_state is None:
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Shards from completed VCFs are reused; they are named by source index and
    # only written once their VCF finished.
    catalog_shards: list[Path] = (
        sorted(shard_dir.glob("cat_*.tsv.gz")) if resume_state is not None else []
    )

    try:
        for src_i, src in enumerate(runnable_sources):
            if src_i < first_source_index:
                continue
            file_map = source_raw_to_norm.get(src, {})
            raw_to_idx = {
                raw_s: sid_to_idx[norm_sid]
                for raw_s, norm_sid in file_map.items()
                if norm_sid in sid_to_idx
            }
            if not raw_to_idx:
                continue

            ensure_free_space(
                tier2_root, extra_bytes=256 * (1024**2), min_free_gb=min_free_gb
            )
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
                    snps_only=snps_only,
                    log_every_rows=log_every_rows,
                    max_variants=max_variants_per_file,
                ):
                    v_hash = hash_variant_id(chrom_id, pos, ref, alt)
                    chrom_str = ID_TO_CHROM.get(chrom_id, f"chr{chrom_id}")
                    shard_gz.write(
                        f"{v_hash}\t{chrom_str}\t{pos}\t{ref}\t{alt}\t{len(carriers)}\n"
                    )
                    wrote_shard_rows += 1

                    for s_idx, dosage in carriers:
                        spiller.write_call(s_idx, chrom_id, pos, v_hash, dosage)

            if wrote_shard_rows > 0:
                catalog_shards.append(shard_path)
            else:
                shard_path.unlink(missing_ok=True)

            # This VCF is done: record where every bucket now stands, so an
            # interruption during the next one rolls back to exactly here.
            _write_resume_state(
                tier2_root, resume_fp, src_i + 1, spiller.bucket_sizes(), catalog_shards
            )

        written_subjects, total_calls = _commit_binary_buckets_to_tier2(
            dataset=dataset,
            idx_to_sid=idx_to_sid,
            spiller=spiller,
            tier2_root=tier2_root,
            min_free_gb=min_free_gb,
        )

        if catalog_shards:
            cat_path = tier2_root / "unique_variants.tsv.gz"
            is_disjoint_panels = (multi_sample_count == len(runnable_sources)) and (
                fallback_added_subjects == 0
            )
            n_unique = _merge_catalog_shards(
                catalog_shards, cat_path, is_single_pass_disjoint=is_disjoint_panels
            )
            print(
                f"[GEN-CATALOG] Wrote {n_unique:,} unique variants to {cat_path} (RSS={current_rss_mb():.0f} MB)"
            )

    finally:
        spiller.cleanup_dir()
        shutil.rmtree(shard_dir, ignore_errors=True)
        (tier2_root / _CHECKPOINT_NAME).unlink(missing_ok=True)

    print(
        f"[GEN-SUMMARY] Preprocessed {written_subjects:,} {dataset} subject(s) "
        f"({total_calls:,} non-reference calls) into Tier-2 `gen/` (RSS={current_rss_mb():.0f} MB)."
    )
    return written_subjects


# ---------------------------------------------------------------------------
# Step 3 Shared Engine: Chromosome-Partitioned Set-BPE Grammar -> `static_gen.pt`
# ---------------------------------------------------------------------------
def linear_window_id(chrom_id: int, pos: int, window_bp: int) -> int:
    windows_per_chrom = CHROM_LINEAR_STRIDE // window_bp
    return int(chrom_id) * windows_per_chrom + (int(pos) // window_bp)


def _load_chrom_slice(
    npz_path: Path, target_chrom: int
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path) as data:
        chroms = data["chrom_id"]
        if chroms.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint64)
        lo = int(np.searchsorted(chroms, target_chrom, side="left"))
        hi = int(np.searchsorted(chroms, target_chrom, side="right"))
        if lo >= hi:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint64)
        return data["pos"][lo:hi].copy(), data["allele_hash"][lo:hi].copy()


def _discover_present_chroms(npz_paths: list[Path]) -> list[int]:
    present: set[int] = set()
    for p in npz_paths:
        with np.load(p) as data:
            chroms = data["chrom_id"]
            if chroms.size > 0:
                present.update(int(c) for c in np.unique(chroms).tolist())
        if len(present) >= 25:
            break
    return sorted(present)


def fit_window_set_grammar(
    dataset: str,
    tier2_root: Path,
    train_sids: set[str],
    window_bp: int,
    min_common_count: int,
    max_merges_per_window: int,
) -> dict[str, Any]:
    train_npz_paths = [
        tier2_root / sid / "gen" / "static_variants.npz"
        for sid in sorted(train_sids)
        if (tier2_root / sid / "gen" / "static_variants.npz").is_file()
    ]
    if not train_npz_paths:
        raise FileNotFoundError(
            f"No training `static_variants.npz` files found in {tier2_root}"
        )

    present_chroms = _discover_present_chroms(train_npz_paths)
    chrom_labels = ", ".join(ID_TO_CHROM.get(c, f"chr{c}") for c in present_chroms)
    print(
        f"[GRAMMAR:{dataset}] Discovered {len(present_chroms)} active chromosome(s) ({chrom_labels}) "
        f"across {len(train_npz_paths):,} training subject(s) (RSS={current_rss_mb():.0f} MB)."
    )

    next_token_id = 1
    base_tokens: dict[str, dict[str, int]] = {}
    chrom_hash_to_tok: dict[int, dict[int, tuple[int, int]]] = {}
    observed_windows_set: set[int] = set()

    for c_id in present_chroms:
        c_name = ID_TO_CHROM.get(c_id, f"chr{c_id}")
        t0 = time.monotonic()
        var_counts: Counter[int] = Counter()
        var_pos: dict[int, int] = {}

        for npz_p in train_npz_paths:
            pos_arr, hash_arr = _load_chrom_slice(npz_p, c_id)
            if hash_arr.size == 0:
                continue
            for pos_v, vh in zip(pos_arr.tolist(), hash_arr.tolist(), strict=True):
                vh_i = int(vh)
                var_counts[vh_i] += 1
                if vh_i not in var_pos:
                    var_pos[vh_i] = int(pos_v)

        common_vh = [vh for vh, cnt in var_counts.items() if cnt >= min_common_count]
        # `var_pos` is bound above; the `del` at the end of this loop body makes the
        # checker treat the closure capture as unbound.
        common_vh.sort(key=lambda vh: (var_pos[vh], vh))  # noqa: F821

        local_map: dict[int, tuple[int, int]] = {}
        for vh in common_vh:
            pos_v = var_pos[vh]
            lin_pos = c_id * CHROM_LINEAR_STRIDE + pos_v
            w_id = linear_window_id(c_id, pos_v, window_bp)
            observed_windows_set.add(w_id)

            tok_id = next_token_id
            next_token_id += 1
            local_map[vh] = (tok_id, lin_pos)
            base_tokens[str(vh)] = {
                "token_id": tok_id,
                "chrom_id": c_id,
                "pos": pos_v,
                "linear_pos": lin_pos,
                "window_id": w_id,
                "train_count": int(var_counts[vh]),
            }

        chrom_hash_to_tok[c_id] = local_map
        dt_s = max(1e-3, time.monotonic() - t0)
        print(
            f"  [GRAMMAR-COUNT:{c_name}] unique_sites={len(var_counts):,} | "
            f"common_base_tokens={len(common_vh):,} | {dt_s:.1f}s | RSS={current_rss_mb():.0f} MB"
        )
        del var_counts, var_pos, common_vh
        gc.collect()

    num_base_tokens = next_token_id
    merge_rules_flat: list[list[int]] = []
    raw_occ = 0
    comp_occ = 0

    for c_id in present_chroms:
        local_map = chrom_hash_to_tok.pop(c_id, {})
        if not local_map:
            continue
        c_name = ID_TO_CHROM.get(c_id, f"chr{c_id}")
        t0 = time.monotonic()

        subj_window_sets: dict[int, list[set[int]]] = defaultdict(list)
        tok_to_pos: dict[int, int] = {
            tok_id: lin_pos for tok_id, lin_pos in local_map.values()
        }

        for npz_p in train_npz_paths:
            pos_arr, hash_arr = _load_chrom_slice(npz_p, c_id)
            if hash_arr.size == 0:
                continue
            per_win: dict[int, set[int]] = defaultdict(set)
            for pos_v, vh in zip(pos_arr.tolist(), hash_arr.tolist(), strict=True):
                hit = local_map.get(int(vh))
                if hit is not None:
                    w_id = linear_window_id(c_id, int(pos_v), window_bp)
                    per_win[w_id].add(hit[0])
            for w_id, t_set in per_win.items():
                if len(t_set) >= 2:
                    subj_window_sets[w_id].append(t_set)

        chrom_merges = 0
        chrom_raw = 0
        chrom_comp = 0

        for w_id in sorted(subj_window_sets.keys()):
            sets_list = subj_window_sets[w_id]
            chrom_raw += sum(len(s) for s in sets_list)

            for _ in range(max_merges_per_window):
                pair_counts: Counter[tuple[int, int]] = Counter()
                for s in sets_list:
                    if len(s) < 2:
                        continue
                    ordered = sorted(s)
                    limit = min(len(ordered), 24)
                    for i in range(limit):
                        ti = ordered[i]
                        for j in range(i + 1, limit):
                            pair_counts[(ti, ordered[j])] += 1

                if not pair_counts:
                    break
                (best_a, best_b), best_cnt = pair_counts.most_common(1)[0]
                if best_cnt < min_common_count:
                    break

                new_tok = next_token_id
                next_token_id += 1
                mid_pos = (tok_to_pos[best_a] + tok_to_pos[best_b]) // 2
                tok_to_pos[new_tok] = mid_pos
                merge_rules_flat.append([w_id, best_a, best_b, new_tok, mid_pos])
                chrom_merges += 1

                for s in sets_list:
                    if best_a in s and best_b in s:
                        s.remove(best_a)
                        s.remove(best_b)
                        s.add(new_tok)

            chrom_comp += sum(len(s) for s in sets_list)

        raw_occ += chrom_raw
        comp_occ += chrom_comp
        c_ratio = (chrom_raw / max(1, chrom_comp)) if chrom_raw > 0 else 1.0
        dt_s = max(1e-3, time.monotonic() - t0)
        print(
            f"  [GRAMMAR-MERGE:{c_name}] windows={len(subj_window_sets):,} | "
            f"merges={chrom_merges:,} | compression={c_ratio:.2f}x | "
            f"{dt_s:.1f}s | RSS={current_rss_mb():.0f} MB"
        )
        del subj_window_sets, tok_to_pos, local_map
        gc.collect()

    observed_windows = sorted(observed_windows_set)
    ratio = (raw_occ / max(1, comp_occ)) if raw_occ > 0 else 1.0
    print(
        f"[GRAMMAR:{dataset}] Complete: base_common_tokens={num_base_tokens - 1:,} | "
        f"merge_rules={len(merge_rules_flat):,} | total_vocab={next_token_id:,} | "
        f"overall_window_compression={ratio:.2f}x (RSS={current_rss_mb():.0f} MB)."
    )

    return {
        "dataset": dataset,
        "window_bp": window_bp,
        "min_common_count": min_common_count,
        "max_merges_per_window": max_merges_per_window,
        "num_base_tokens": num_base_tokens,
        "vocab_size": next_token_id,
        "observed_windows": observed_windows,
        "base_tokens": base_tokens,
        "merge_rules": merge_rules_flat,
    }


def _pack_base_token_hashes(base_tokens: Mapping[str, Any] | None) -> torch.Tensor:
    """Pack `{allele_hash: token_id}` into an `[N, 2]` int64 tensor.

    `hash_variant_id` returns a full unsigned 64-bit blake2b digest, so about half
    of all allele hashes exceed `int64` max and `torch.tensor(..., dtype=long)`
    raises `ValueError: Overflow when unpacking long long` on them. With one
    common variant enough to trigger it, that is every real cohort.

    The bit pattern is reinterpreted rather than converted: `view` keeps all 64
    bits and simply reads them as signed, so the hash survives exactly.
    `_unpack_base_token_hash` is the inverse and must be used on the way out.
    """
    if not base_tokens:
        return torch.zeros((0, 2), dtype=torch.long)
    hashes = np.asarray([int(vh) for vh in base_tokens], dtype=np.uint64)
    tokens = np.asarray(
        [int(info["token_id"]) for info in base_tokens.values()], dtype=np.int64
    )
    return torch.from_numpy(
        np.stack([hashes.view(np.int64), tokens], axis=1).copy()
    )


def unpack_base_token_hash(signed: int) -> int:
    """Recover the unsigned allele hash from its signed int64 bit pattern."""
    return int(signed) & 0xFFFF_FFFF_FFFF_FFFF


# Mirrors `variant_annotation.DEFAULT_MIN_HIT_RATE`: below this share of base
# tokens carrying a functional vector, the ID-free stream is mostly empty.
_MIN_NTV3_JOIN_RATE = 0.05


def _save_compiled_grammar_pt(
    grammar: dict[str, Any],
    out_pt_path: Path,
    ntv3_lookup: dict[int, torch.Tensor] | None,
    ntv3_dim: int,
    min_free_gb: float,
) -> None:
    rules = grammar.get("merge_rules", [])
    rules_t = (
        torch.tensor(rules, dtype=torch.long)
        if rules
        else torch.zeros((0, 5), dtype=torch.long)
    )
    obs_win_t = torch.tensor(grammar.get("observed_windows", []), dtype=torch.long)

    num_base = int(grammar["num_base_tokens"])
    k_dim = (
        int(next(iter(ntv3_lookup.values())).shape[-1])
        if (ntv3_lookup and len(ntv3_lookup) > 0)
        else ntv3_dim
    )
    base_ntv3 = torch.zeros((num_base, k_dim), dtype=torch.float16)
    has_ntv3 = False
    matched = 0
    if ntv3_lookup:
        for vh_str, info in grammar["base_tokens"].items():
            vh_int = int(vh_str)
            tok_id = int(info["token_id"])
            if vh_int in ntv3_lookup and tok_id < num_base:
                base_ntv3[tok_id] = ntv3_lookup[vh_int].to(torch.float16)
                has_ntv3 = True
                matched += 1

        # `check_hit_rates` guards the annotation step -- whether the source
        # table matched the variant catalog. Nothing guarded this join, which is
        # a separate way to end up with no functional vectors: a
        # `ntv3_deltas.pt` built from another cohort's catalog has perfectly
        # good contents and simply shares no allele hashes with this grammar.
        # The result is `has_ntv3=False` and an all-zero table, which collapses
        # every ID-free variant onto one embedding and raises nothing.
        n_tokens = len(grammar["base_tokens"])
        rate = matched / max(1, n_tokens)
        if matched == 0:
            raise ValueError(
                f"The functional-vector lookup holds {len(ntv3_lookup):,} variants "
                f"but matched none of this grammar's {n_tokens:,} base tokens. The "
                "allele hashes share no overlap, so the file was almost certainly "
                "built from another cohort's `unique_variants.tsv.gz`, or against "
                "a different genome build. Re-run `annotate_variants.py` for this "
                "cohort."
            )
        if rate < _MIN_NTV3_JOIN_RATE:
            print(
                f"  [WARN:grammar] Functional vectors matched only {matched:,} of "
                f"{n_tokens:,} base tokens ({rate:.2%}). Variants without a vector "
                "fall back to a shared rare token and are not distinguishable "
                "from one another.",
                file=sys.stderr,
            )

    compiled = {
        "window_bp": int(grammar["window_bp"]),
        "vocab_size": int(grammar["vocab_size"]),
        "num_base_tokens": num_base,
        "ntv3_dim": k_dim,
        "has_ntv3": has_ntv3,
        "observed_windows": obs_win_t,
        "merge_rules": rules_t,
        "base_ntv3_deltas": base_ntv3,
        "base_token_hashes": _pack_base_token_hashes(grammar.get("base_tokens")),
    }
    save_tensor_atomic(compiled, out_pt_path, min_free_gb=min_free_gb)


def _build_subject_base_tensor(
    npz_path: Path,
    hash_to_base_tok: dict[int, int],
    window_bp: int,
    fallback_seq_len: int,
    ntv3_lookup: dict[int, torch.Tensor] | None,
) -> dict[str, Any]:
    with np.load(npz_path) as data:
        chroms = data["chrom_id"].tolist()
        positions = data["pos"].tolist()
        hashes = data["allele_hash"].tolist()
        dosages = data["dosage"].tolist()

    common_rows: list[tuple[int, int, int, float]] = []
    rare_rows: list[tuple[int, int, float, int]] = []
    windows_per_chrom = CHROM_LINEAR_STRIDE // window_bp

    for c_id, pos, v_hash, dos in zip(chroms, positions, hashes, dosages, strict=True):
        vh = int(v_hash)
        c_int = int(c_id)
        p_int = int(pos)
        lin_pos = c_int * CHROM_LINEAR_STRIDE + p_int
        w_id = c_int * windows_per_chrom + (p_int // window_bp)
        tok_id = hash_to_base_tok.get(vh)
        if tok_id is not None:
            common_rows.append((w_id, lin_pos, tok_id, float(dos)))
        else:
            rare_rows.append((w_id, lin_pos, float(dos), vh))

    common_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    rare_rows.sort(key=lambda r: (r[0], r[1]))

    c_win_t = torch.tensor([r[0] for r in common_rows], dtype=torch.long)
    c_pos_t = torch.tensor([r[1] for r in common_rows], dtype=torch.long)
    c_tok_t = torch.tensor([r[2] for r in common_rows], dtype=torch.long)
    c_dos_t = torch.tensor([r[3] for r in common_rows], dtype=torch.float16)

    r_win_t = torch.tensor([r[0] for r in rare_rows], dtype=torch.long)
    r_pos_t = torch.tensor([r[1] for r in rare_rows], dtype=torch.long)
    r_dos_t = torch.tensor([r[2] for r in rare_rows], dtype=torch.float16)

    all_pos = torch.cat([c_pos_t, r_pos_t], dim=0)
    all_dos = torch.cat([c_dos_t.float(), r_dos_t.float()], dim=0)
    if all_pos.numel() > 0:
        ord_idx = torch.argsort(all_pos)
        all_pos, all_dos = all_pos[ord_idx], all_dos[ord_idx]

    if all_pos.numel() >= fallback_seq_len:
        sel = torch.linspace(0, all_pos.numel() - 1, steps=fallback_seq_len).long()
        fb_pos, fb_dos = all_pos[sel], all_dos[sel]
    else:
        pad_n = fallback_seq_len - all_pos.numel()
        last_p = int(all_pos[-1].item()) if all_pos.numel() > 0 else 0
        fb_pos = torch.cat(
            [all_pos, torch.arange(1, pad_n + 1, dtype=torch.long) + last_p], dim=0
        )
        fb_dos = torch.cat([all_dos, torch.zeros(pad_n, dtype=torch.float32)], dim=0)

    payload: dict[str, Any] = {
        "is_static": True,
        "window_bp": window_bp,
        "common_window_ids": c_win_t,
        "common_positions": c_pos_t,
        "common_base_token_ids": c_tok_t,
        "common_dosages": c_dos_t,
        "rare_window_ids": r_win_t,
        "rare_positions": r_pos_t,
        "rare_dosages": r_dos_t,
        "positions": fb_pos,
        "dosages": fb_dos,
    }

    if ntv3_lookup and rare_rows:
        k_dim = int(next(iter(ntv3_lookup.values())).shape[-1])
        r_deltas = torch.zeros((len(rare_rows), k_dim), dtype=torch.float16)
        for i, (_, _, _, vh) in enumerate(rare_rows):
            if vh in ntv3_lookup:
                r_deltas[i] = ntv3_lookup[vh].to(torch.float16)
        payload["rare_ntv3_delta"] = r_deltas

    return payload


def run_genomics_tensorize(
    *,
    dataset: str,
    subjects: list[str] | None = None,
    max_subjects: int = 0,
    seed: int = 42,
    window_bp: int = 50_000,
    min_common_count: int = 3,
    max_merges_per_window: int = 32,
    ntv3_dim: int = 64,
    genomic_window_size: int = 1024,
    log_every_subjects: int = 100,
    rebuild_grammar: bool = False,
    min_free_gb: float = 20.0,
    overwrite: bool = False,
    dry_run: bool = False,
) -> int:
    """Dataset-scoped Set-BPE grammar fitter & `static_gen.pt` writer (returns number of tensors written)."""
    tier2_root = get_tier_dir(dataset, "2_preprocessed")
    tier3_root = get_tier_dir(dataset, "3_tensor")
    if not tier2_root.is_dir():
        return 0

    all_sids = sorted(
        d.name
        for d in tier2_root.iterdir()
        if d.is_dir()
        and not d.name.startswith(".")
        and (d / "gen" / "static_variants.npz").is_file()
    )
    if not all_sids:
        return 0

    allowed = (
        {normalize_subject_id(str(s), dataset) for s in subjects} if subjects else None
    )
    filtered_sids = [s for s in all_sids if (allowed is None or s in allowed)]
    limit = resolve_subject_limit(max_subjects)
    target_sids = filtered_sids[:limit] if limit is not None else filtered_sids

    if dry_run:
        print(
            f"[DRY-RUN:GEN] Would fit 50 kb window grammar and write {len(target_sids):,} "
            f"`static_gen.pt` tensor(s) under {tier3_root}/<subject_id>/gen/"
        )
        return len(target_sids)

    grammar_json_path = tier2_root / "gen_haplotype_grammar.json"
    if grammar_json_path.is_file() and not rebuild_grammar:
        grammar = json.loads(grammar_json_path.read_text(encoding="utf-8"))
        print(
            f"[GRAMMAR:{dataset}] Loaded existing grammar (vocab={grammar['vocab_size']:,}) "
            f"from {grammar_json_path} (RSS={current_rss_mb():.0f} MB)"
        )
    else:
        train_sids = deterministic_train_subset(
            all_sids, dataset, seed=seed, train_ratio=0.8, tier_root=tier3_root
        )
        eff_min = min(min_common_count, max(1, len(train_sids) // 2))
        grammar = fit_window_set_grammar(
            dataset=dataset,
            tier2_root=tier2_root,
            train_sids=train_sids,
            window_bp=window_bp,
            min_common_count=eff_min,
            max_merges_per_window=max_merges_per_window,
        )
        tmp_g = tier2_root / ".tmp_gen_haplotype_grammar.json"
        tmp_g.write_text(json.dumps(grammar, indent=2) + "\n", encoding="utf-8")
        tmp_g.replace(grammar_json_path)

    ntv3_path = tier2_root / "ntv3_deltas.pt"
    ntv3_lookup: dict[int, torch.Tensor] | None = (
        torch.load(ntv3_path, map_location="cpu", weights_only=True)
        if ntv3_path.is_file()
        else None
    )

    tier3_root.mkdir(parents=True, exist_ok=True)
    compiled_pt_path = tier3_root / "gen_grammar_compiled.pt"
    _save_compiled_grammar_pt(
        grammar=grammar,
        out_pt_path=compiled_pt_path,
        ntv3_lookup=ntv3_lookup,
        ntv3_dim=ntv3_dim,
        min_free_gb=min_free_gb,
    )
    print(
        f"[GRAMMAR:{dataset}] Wrote compiled runtime merge table -> {compiled_pt_path} (RSS={current_rss_mb():.0f} MB)"
    )

    eff_win_bp = int(grammar["window_bp"])
    vocab_size = int(grammar["vocab_size"])
    hash_to_base_tok: dict[int, int] = {
        int(vh_str): int(info["token_id"])
        for vh_str, info in grammar["base_tokens"].items()
    }
    del grammar
    gc.collect()

    written = 0
    t_enc_start = time.monotonic()
    for idx, sid in enumerate(target_sids, start=1):
        npz_path = tier2_root / sid / "gen" / "static_variants.npz"
        out_gen_dir = get_subject_dir(dataset, "3_tensor", sid, "gen")
        pt_path = out_gen_dir / "static_gen.pt"
        if not overwrite and is_modality_complete(
            out_gen_dir, ".pt", allow_static=True
        ):
            continue

        payload = _build_subject_base_tensor(
            npz_path=npz_path,
            hash_to_base_tok=hash_to_base_tok,
            window_bp=eff_win_bp,
            fallback_seq_len=genomic_window_size,
            ntv3_lookup=ntv3_lookup,
        )
        save_tensor_atomic(payload, pt_path, min_free_gb=min_free_gb)

        sync_tier3_timeline(
            dataset=dataset,
            subject_id=sid,
            modality="gen",
            extra_covariates={
                "num_common_base_variants": int(
                    payload["common_base_token_ids"].numel()
                ),
                "num_rare_variants": int(payload["rare_positions"].numel()),
            },
        )
        written += 1

        if log_every_subjects > 0 and idx % log_every_subjects == 0:
            dt_s = max(1e-3, time.monotonic() - t_enc_start)
            print(
                f"  [GEN-TENSORIZE-PROGRESS] {idx:,}/{len(target_sids):,} subjects | "
                f"written={written:,} | elapsed={dt_s:.1f}s | RSS={current_rss_mb():.0f} MB"
            )

    print(
        f"[GEN-SUMMARY] Wrote {written:,} `static_gen.pt` tensor(s) for {dataset} "
        f"(vocab_size={vocab_size:,}, RSS={current_rss_mb():.0f} MB)."
    )
    return written
