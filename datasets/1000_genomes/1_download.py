#!/usr/bin/env python3
"""
datasets/1000_genomes/1_download.py

Downloads phased whole-genome VCFs (.vcf.gz + .tbi) and sample population panels
from the open-access AWS 1000 Genomes S3 bucket (`s3://1000genomes`, region `us-east-1`)
directly into `datasets/1000_genomes/1_raw/` with no AWS account or credentials.

Intentionally imports nothing from `src/mulbio` so raw acquisition can run
standalone on any VM or transfer node.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from mulbio.data.genomics_utils import verify_bgzf_sources

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

try:
    from _download_utils import cohort_raw_dir
except ImportError:

    def cohort_raw_dir(script_file: str | Path, override: Path | None = None) -> Path:
        return (
            override.resolve()
            if override is not None
            else Path(script_file).resolve().parent / "1_raw"
        )


S3_BUCKET = "1000genomes"
S3_REGION = "us-east-1"
S3_HTTPS_BASE = f"https://{S3_BUCKET}.s3.{S3_REGION}.amazonaws.com"
EBI_HTTPS_BASE = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp"

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

# BGZF files (used by tabix-indexed .vcf.gz and .tbi) end with a standard 28-byte empty EOF block
BGZF_EOF_BLOCK = (
    b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00\x42\x43"
    b"\x02\x00\x1b\x00\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00"
)

AUTOSOMES: tuple[str, ...] = tuple(str(i) for i in range(1, 23))
ALL_CHROMS: tuple[str, ...] = (*AUTOSOMES, "X", "Y")


@dataclass(frozen=True)
class ReleaseSpec:
    name: str
    genome_build: str
    description: str
    candidate_prefixes: tuple[str, ...]
    metadata_keys: tuple[tuple[str, ...], ...]
    # Where to search when every candidate prefix has gone stale. 1000 Genomes
    # reorganises its working directories, so a hardcoded release path is a
    # time bomb: `20220422_3202_phased_SNV_INDEL_SV/` was listed here for months
    # after it stopped existing, and the run died with nothing to act on.
    discovery_root: str = "1000G_2504_high_coverage/working/"
    ebi_mirror_prefix: str = ""


RELEASES: dict[str, ReleaseSpec] = {
    "nygc_30x_grch38": ReleaseSpec(
        name="nygc_30x_grch38",
        genome_build="GRCh38",
        description="NYGC 30x High-Coverage GRCh38 Phased SNV+INDEL+SV (3,202 samples)",
        candidate_prefixes=(
            # Neither S3 prefix below exists (probed 2027-01-01); this panel lives on
            # the EBI mirror, which `ebi_mirror_prefix` names. The 20201028 callset IS
            # in S3 but is shapeit2-duohmm phased SNV+INDEL with no structural
            # variants -- a different dataset, so it belongs to `nygc_30x_snv_indel`
            # and is deliberately not listed here.
            "1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/",
            "data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/",
        ),
        metadata_keys=(
            (
                "1000G_2504_high_coverage/20130606_g1k_3202_samples_ped_population.txt",
                "data_collections/1000G_2504_high_coverage/20130606_g1k_3202_samples_ped_population.txt",
            ),
            (
                "1000G_2504_high_coverage/1000G_2504_high_coverage.sequence.index",
                "release/20130502/integrated_call_samples_v3.20130502.ALL.panel",
            ),
            ("release/20130502/integrated_call_samples_v3.20130502.ALL.panel",),
        ),
        ebi_mirror_prefix="data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/",
    ),
    "nygc_30x_snv_indel": ReleaseSpec(
        name="nygc_30x_snv_indel",
        genome_build="GRCh38",
        description="NYGC 30x High-Coverage GRCh38 Phased SNV+INDEL only (3,202 samples, 20201028)",
        candidate_prefixes=(
            "1000G_2504_high_coverage/working/20201028_3202_phased/",
            "data_collections/1000G_2504_high_coverage/working/20201028_3202_phased/",
        ),
        metadata_keys=(
            (
                "1000G_2504_high_coverage/20130606_g1k_3202_samples_ped_population.txt",
                "data_collections/1000G_2504_high_coverage/20130606_g1k_3202_samples_ped_population.txt",
            ),
            ("release/20130502/integrated_call_samples_v3.20130502.ALL.panel",),
        ),
        ebi_mirror_prefix="data_collections/1000G_2504_high_coverage/working/20201028_3202_phased/",
    ),
    "phase3_grch37": ReleaseSpec(
        name="phase3_grch37",
        genome_build="GRCh37",
        description="1000 Genomes Phase 3 Integrated Phased Callset (2,504 unrelated samples, GRCh37)",
        candidate_prefixes=("release/20130502/",),
        metadata_keys=(
            ("release/20130502/integrated_call_samples_v3.20130502.ALL.panel",),
            ("release/20130502/integrated_call_samples.20130502.ALL.ped",),
        ),
    ),
}


@dataclass(frozen=True)
class S3ObjectInfo:
    key: str
    size: int
    etag: str = ""
    url: str = ""

    @property
    def filename(self) -> str:
        return self.key.rsplit("/", 1)[-1]


def ensure_local_space(
    target_dir: Path, required_bytes: int, min_free_gb: float
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(target_dir).free
    floor_bytes = int(min_free_gb * (1024**3))
    if free_bytes - required_bytes < floor_bytes:
        free_gb = free_bytes / (1024**3)
        need_gb = required_bytes / (1024**3)
        raise SystemExit(
            f"[DISK GUARDRAIL] Downloading {need_gb:.2f} GB into {target_dir} ({free_gb:.2f} GB free) "
            f"would drop below the {min_free_gb:.1f} GB reserve floor. Pass --min-free-gb to adjust."
        )


def parse_requested_chroms(raw_tokens: list[str]) -> list[str]:
    """Normalize CLI `--chroms` tokens (`22`, `chr22`, `1-5`, `autosomes`, `all`) into ordered chrom IDs."""
    expanded: list[str] = []
    for tok in raw_tokens:
        for sub in tok.split(","):
            item = sub.strip()
            if not item:
                continue
            low = item.lower()
            if low == "autosomes":
                expanded.extend(AUTOSOMES)
                continue
            if low == "all":
                expanded.extend(ALL_CHROMS)
                continue
            cleaned = re.sub(r"^chr", "", item, flags=re.IGNORECASE).upper()
            if "-" in cleaned:
                lo_s, hi_s = cleaned.split("-", 1)
                if lo_s.isdigit() and hi_s.isdigit():
                    lo, hi = int(lo_s), int(hi_s)
                    if 1 <= lo <= hi <= 22:
                        expanded.extend(str(c) for c in range(lo, hi + 1))
                        continue
            if cleaned in {"MT", "M"}:
                cleaned = "MT"
            if cleaned not in (*ALL_CHROMS, "MT"):
                raise SystemExit(
                    f"Unsupported chromosome token {item!r}. Expected 1..22, X, Y, range 1-5, 'autosomes', or 'all'."
                )
            expanded.append(cleaned)

    deduped = list(dict.fromkeys(expanded))
    if not deduped:
        raise SystemExit("No chromosomes specified.")
    return deduped


def list_s3_prefix_https(prefix: str, timeout_sec: float = 30.0) -> list[S3ObjectInfo]:
    """List objects in `s3://1000genomes/<prefix>` via unauthenticated S3 ListObjectsV2 HTTPS XML."""
    objects: list[S3ObjectInfo] = []
    continuation_token: str | None = None

    while True:
        params: dict[str, str] = {
            "list-type": "2",
            "prefix": prefix,
            "delimiter": "/",
            "max-keys": "1000",
        }
        if continuation_token:
            params["continuation-token"] = continuation_token
        url = f"{S3_HTTPS_BASE}/?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url, headers={"User-Agent": "mulbio-1000g-downloader/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            xml_bytes = resp.read()

        root = ET.fromstring(xml_bytes)
        ns_match = re.match(r"^\{([^}]+)\}", root.tag)
        ns = f"{{{ns_match.group(1)}}}" if ns_match else ""

        for contents in root.findall(f"{ns}Contents"):
            key_el = contents.find(f"{ns}Key")
            size_el = contents.find(f"{ns}Size")
            etag_el = contents.find(f"{ns}ETag")
            if key_el is None or not key_el.text or size_el is None or not size_el.text:
                continue
            key_txt = key_el.text.strip()
            if key_txt.endswith("/"):
                continue
            etag_txt = (
                (etag_el.text or "").strip().strip('"') if etag_el is not None else ""
            )
            objects.append(
                S3ObjectInfo(key=key_txt, size=int(size_el.text.strip()), etag=etag_txt)
            )

        is_trunc = root.find(f"{ns}IsTruncated")
        if is_trunc is not None and (is_trunc.text or "").strip().lower() == "true":
            nxt = root.find(f"{ns}NextContinuationToken")
            if nxt is not None and nxt.text:
                continuation_token = nxt.text.strip()
                continue
        break

    return objects


def head_s3_key_https(key: str, timeout_sec: float = 20.0) -> S3ObjectInfo | None:
    """Check whether a single S3 object key exists via HTTPS HEAD."""
    quoted = urllib.parse.quote(key, safe="/")
    req = urllib.request.Request(
        f"{S3_HTTPS_BASE}/{quoted}",
        method="HEAD",
        headers={"User-Agent": "mulbio-1000g-downloader/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            clen = int(resp.headers.get("Content-Length", "0"))
            etag = (resp.headers.get("ETag") or "").strip().strip('"')
            return S3ObjectInfo(key=key, size=clen, etag=etag)
    except Exception:
        return None


_CHROM_TOKEN_RE = re.compile(
    r"(?:^|[._-])chr(?P<chrom>[0-9]{1,2}|X|Y|MT)(?:[._-]|$)", re.IGNORECASE
)


def _score_vcf_candidate(filename: str, release_name: str) -> tuple[int, int, str]:
    """Rank candidate VCFs for a chromosome so `.v2.vcf.gz` or full genotypes supersede older drafts."""
    low = filename.lower()
    version_bonus = 0
    vm = re.search(r"\.v(\d+)\.vcf\.gz$", low)
    if vm:
        version_bonus = int(vm.group(1)) * 10
    elif "v5b" in low:
        version_bonus = 52
    elif "v5a" in low:
        version_bonus = 51
    elif "v2a" in low or "v2b" in low:
        version_bonus = 21
    elif "v1b" in low:
        version_bonus = 12
    elif "v1a" in low:
        version_bonus = 11

    release_match_bonus = 0
    if release_name == "phase3_grch37":
        if (
            low.startswith("all.chr")
            and ".genotypes.vcf.gz" in low
            and "svs" not in low
            and "cs" not in low
        ):
            release_match_bonus = 100
    elif "phased" in low and "filtered" in low:
        release_match_bonus = 100

    return (release_match_bonus, version_bonus, filename)


def select_chromosome_objects(
    objects: list[S3ObjectInfo],
    requested_chroms: list[str],
    release_name: str,
    include_tbi: bool = True,
) -> tuple[list[S3ObjectInfo], list[str]]:
    """Select the canonical `.vcf.gz` (and matching `.tbi` index) per requested chromosome."""
    by_name = {obj.filename: obj for obj in objects}
    vcfs_by_chrom: dict[str, list[S3ObjectInfo]] = {}

    for obj in objects:
        fname = obj.filename
        if not fname.endswith(".vcf.gz"):
            continue
        low = fname.lower()
        if release_name == "phase3_grch37" and any(
            skip in low
            for skip in ("wgs_svs", "chip.", "exome", "only", "sites.vcf.gz")
        ):
            continue
        if "sites.vcf.gz" in low or "unphased" in low:
            continue
        m = _CHROM_TOKEN_RE.search(fname)
        if not m:
            continue
        chrom = m.group("chrom").upper()
        vcfs_by_chrom.setdefault(chrom, []).append(obj)

    selected: list[S3ObjectInfo] = []
    missing_chroms: list[str] = []

    for chrom in requested_chroms:
        cands = vcfs_by_chrom.get(chrom, [])
        if not cands:
            missing_chroms.append(chrom)
            continue
        best_vcf = max(
            cands, key=lambda o: _score_vcf_candidate(o.filename, release_name)
        )
        selected.append(best_vcf)
        if include_tbi:
            for idx_ext in (".tbi", ".csi"):
                idx_name = best_vcf.filename + idx_ext
                if idx_name in by_name:
                    selected.append(by_name[idx_name])
                    break

    for obj in sorted(objects, key=lambda o: o.filename):
        low = obj.filename.lower()
        if obj.size <= 10 * 1024 * 1024 and (
            low.endswith((".manifest", ".md5", "md5sums.txt", "sha256sums.txt"))
            or low.startswith("readme")
        ):
            selected.append(obj)

    return selected, missing_chroms


def verify_bgzf_and_size(path: Path, expected_size: int) -> None:
    """Validate exact byte count and BGZF gzip framing on `.vcf.gz` / `.tbi` files."""
    actual = path.stat().st_size
    if expected_size > 0 and actual != expected_size:
        raise RuntimeError(
            f"Size mismatch on {path.name}: expected {expected_size:,} bytes, got {actual:,} bytes."
        )
    if path.name.endswith((".vcf.gz", ".tbi")):
        if actual < 28:
            raise RuntimeError(
                f"Compressed genomic file {path.name} is truncated ({actual} bytes)."
            )
        with open(path, "rb") as fh:
            head = fh.read(2)
            fh.seek(-28, os.SEEK_END)
            tail = fh.read(28)
        if head != b"\x1f\x8b":
            raise RuntimeError(
                f"{path.name} does not start with valid gzip magic bytes."
            )
        if tail != BGZF_EOF_BLOCK:
            raise RuntimeError(
                f"{path.name} is missing the standard 28-byte BGZF EOF marker (likely truncated transfer)."
            )


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def remove_corrupt_archives(present: list[Path]) -> set[str]:
    """Delete every archive holding a corrupt block so it will be re-downloaded.

    `download_s3_object` skips a file whose byte count matches the S3 object,
    checking only the size and the trailing BGZF marker. Corruption inside a
    block changes neither, so such a file is skipped on every re-run and no
    amount of re-running replaces it. Deleting it is what makes the next run
    fetch it again.

    The cached `.bgzf_ok` marker goes too: leaving it would let a later
    verification pass trust a file that is no longer there.

    Args:
        present: Files already on disk. Non-`.gz` entries are ignored.

    Returns:
        The filenames removed, empty when everything inflated cleanly.
    """
    archives = [p for p in present if p.suffix == ".gz"]
    print(
        f"[1_download] --repair: inflating {len(archives)} present archive(s) to "
        "find corrupt blocks..."
    )
    corrupt = verify_bgzf_sources(archives, use_cache=False)
    if not corrupt:
        print("[1_download] --repair: every present archive is readable.")
        return set()
    removed: set[str] = set()
    for bad_path, bad_offset in corrupt:
        print(
            f"[1_download] --repair: {bad_path.name} is corrupt at byte "
            f"{bad_offset:,}; removing so it is re-downloaded."
        )
        bad_path.unlink(missing_ok=True)
        bad_path.with_suffix(bad_path.suffix + ".bgzf_ok").unlink(missing_ok=True)
        removed.add(bad_path.name)
    return removed


def load_manifest_md5s(raw_dir: Path) -> dict[str, str]:
    """Parse any `.manifest` or `.md5` files downloaded into `raw_dir` for checksum verification."""
    md5_map: dict[str, str] = {}
    hex32_re = re.compile(r"^[0-9a-fA-F]{32}$")
    for mf in sorted(raw_dir.iterdir()):
        if not mf.is_file():
            continue
        low = mf.name.lower()
        if not low.endswith((".manifest", ".md5", "md5sums.txt")):
            continue
        for raw_line in mf.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = raw_line.strip().split()
            if len(parts) < 2:
                continue
            md5_tok = next((t.lower() for t in parts if hex32_re.match(t)), None)
            file_tok = next(
                (
                    Path(t.lstrip("*./")).name
                    for t in parts
                    if not hex32_re.match(t) and not t.isdigit()
                ),
                None,
            )
            if md5_tok and file_tok:
                md5_map[file_tok] = md5_tok
    return md5_map


def resolve_backend(requested: str) -> str:
    if requested == "aws":
        if shutil.which("aws") is None:
            raise SystemExit(
                "`--backend aws` requested, but `aws` CLI was not found on PATH."
            )
        return "aws"
    if requested == "https":
        return "https"
    return "aws" if shutil.which("aws") is not None else "https"


def download_s3_object(
    obj: S3ObjectInfo,
    dest_path: Path,
    *,
    backend: str,
    min_free_gb: float,
    force: bool = False,
) -> bool:
    """Download one S3 object atomically into `dest_path`. Returns True if newly downloaded."""
    if dest_path.is_file() and not force:
        # `obj.size == 0` means the listing gave back no size, which is not
        # evidence the local copy is good. Treating it as a match authorized a
        # skip, and verification then failed against the local file -- reporting a
        # listing problem as "your file is truncated".
        if obj.size > 0 and dest_path.stat().st_size == obj.size:
            verify_bgzf_and_size(dest_path, obj.size)
            print(
                f"[1_download] SKIP {dest_path.name} ({obj.size / (1024**2):.1f} MB already verified)"
            )
            return False

    ensure_local_space(
        dest_path.parent, required_bytes=obj.size, min_free_gb=min_free_gb
    )
    part_path = dest_path.parent / f".tmp_{dest_path.name}.part"

    if backend == "aws" and not obj.url:
        s3_uri = f"s3://{S3_BUCKET}/{obj.key}"
        cmd = [
            "aws",
            "s3",
            "cp",
            "--no-sign-request",
            "--region",
            S3_REGION,
            s3_uri,
            str(part_path),
        ]
        if not sys.stdout.isatty():
            cmd.append("--no-progress")
        print(
            f"[1_download] aws s3 cp --no-sign-request {s3_uri} ({obj.size / (1024**2):.1f} MB)"
        )
        subprocess.run(cmd, check=True)
    else:
        quoted_key = urllib.parse.quote(obj.key, safe="/")
        https_url = obj.url or f"{S3_HTTPS_BASE}/{quoted_key}"
        if shutil.which("wget") is not None:
            cmd = [
                "wget",
                "-c",
                "--retry-connrefused",
                "--waitretry=5",
                "--tries=10",
                "-O",
                str(part_path),
                https_url,
            ]
            if not sys.stdout.isatty():
                cmd.insert(2, "-nv")
            print(f"[1_download] wget {https_url} ({obj.size / (1024**2):.1f} MB)")
            subprocess.run(cmd, check=True)
        else:
            print(
                f"[1_download] urllib GET {https_url} ({obj.size / (1024**2):.1f} MB)"
            )
            req = urllib.request.Request(
                https_url, headers={"User-Agent": "mulbio-1000g-downloader/1.0"}
            )
            with (
                urllib.request.urlopen(req, timeout=120) as resp,
                open(part_path, "wb") as out_fh,
            ):
                shutil.copyfileobj(resp, out_fh, length=8 * 1024 * 1024)

    verify_bgzf_and_size(part_path, obj.size)

    if dest_path.name.endswith(".vcf.gz"):
        corrupt = verify_bgzf_sources([part_path], use_cache=False)
        if corrupt:
            _, bad_offset = corrupt[0]
            part_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded archive {dest_path.name} failed BGZF inflation at byte {bad_offset:,}."
            )

    if re.fullmatch(r"[0-9a-fA-F]{32}", obj.etag):
        actual_md5 = compute_md5(part_path)
        if actual_md5 != obj.etag.lower():
            part_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"S3 ETag MD5 mismatch on {dest_path.name}: expected {obj.etag.lower()}, got {actual_md5}."
            )

    part_path.replace(dest_path)
    return True


def list_s3_subprefixes(prefix: str, timeout_sec: float = 30.0) -> list[str]:
    """List the immediate sub-directories of `prefix` (S3 `CommonPrefixes`).

    `list_s3_prefix_https` deliberately ignores these, because it wants objects.
    The failure path wants them: when a release prefix turns up empty, the useful
    question is what the bucket holds at that level instead.

    Args:
        prefix: Key prefix to list, ending in `/`. An empty string lists the
            bucket root.
        timeout_sec: Per-request socket timeout.

    Returns:
        Sub-directory prefixes, each ending in `/`. Empty if `prefix` has none.
    """
    params = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": "1000"}
    url = f"{S3_HTTPS_BASE}/?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url, headers={"User-Agent": "mulbio-1000g-downloader/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    ns_match = re.match(r"^\{([^}]+)\}", root.tag)
    ns = f"{{{ns_match.group(1)}}}" if ns_match else ""
    found: list[str] = []
    for common in root.findall(f"{ns}CommonPrefixes"):
        el = common.find(f"{ns}Prefix")
        if el is not None and el.text:
            found.append(el.text.strip())
    return found


def describe_release_lookup(spec: ReleaseSpec) -> str:
    """Explain, per candidate prefix, why no VCFs were found.

    The old message said `Could not list VCF objects ... (None)`, which reads like
    a network failure but is what a *successful* listing of a wrong prefix produces:
    no exception, no `.vcf.gz`. That sent the reader looking at connectivity rather
    than at the path. This reports what each prefix actually returned, and what the
    bucket holds one level up, which is where a moved release shows itself.

    Args:
        spec: The release whose `candidate_prefixes` were tried.

    Returns:
        An indented multi-line report, one block per candidate prefix.
    """
    lines: list[str] = []
    for prefix in spec.candidate_prefixes:
        try:
            objs = list_s3_prefix_https(prefix)
        except Exception as exc:  # noqa: BLE001 - reported, not handled
            lines.append(f"  {prefix}\n      request failed: {type(exc).__name__}: {exc}")
            continue
        if not objs:
            lines.append(f"  {prefix}\n      listed 0 objects: this prefix does not exist")
        else:
            exts = sorted({("." + o.filename.split(".", 1)[1]) if "." in o.filename else "(none)" for o in objs})
            lines.append(
                f"  {prefix}\n      listed {len(objs)} object(s) but no .vcf.gz; "
                f"suffixes present: {', '.join(exts[:8])}"
            )
        parent = prefix.rstrip("/")
        parent = parent.rsplit("/", 1)[0] + "/" if "/" in parent else ""
        try:
            subs = list_s3_subprefixes(parent)
        except Exception:  # noqa: BLE001 - diagnosis is best-effort
            continue
        if subs:
            shown = ", ".join(p.rstrip("/").rsplit("/", 1)[-1] for p in subs[:12])
            lines.append(f"      {parent or '<bucket root>'} contains: {shown}")
    return "\n".join(lines)

def _rank_discovered_prefix(prefix: str) -> tuple[int, str]:
    """Order discovered prefixes: phased callsets first, then newest by date.

    Args:
        prefix: A key prefix such as `.../working/20201028_3202_phased/`.

    Returns:
        A sort key; larger sorts first under `reverse=True`.
    """
    leaf = prefix.rstrip("/").rsplit("/", 1)[-1].lower()
    phased = 1 if "phased" in leaf and "unphased" not in leaf else 0
    stamp = re.match(r"(\d{8})", leaf)
    return (phased, stamp.group(1) if stamp else "")


def discover_release_prefixes(
    spec: ReleaseSpec, max_depth: int = 2, max_prefixes: int = 40
) -> list[tuple[str, int]]:
    """Search `spec.discovery_root` for prefixes that hold `.vcf.gz` objects.

    Used only once the declared `candidate_prefixes` have all come up empty. The
    search is breadth-first and bounded, so a reorganised bucket costs a handful
    of list calls rather than a walk of the whole collection.

    Args:
        spec: The release being resolved.
        max_depth: How many directory levels below `discovery_root` to descend.
        max_prefixes: Hard ceiling on prefixes visited; each visit costs up to
            two list calls (objects, then sub-directories). Depth alone is not a
            bound:
            `1000G_2504_high_coverage/data/` holds one directory per sample, so a
            breadth-first walk rooted anywhere near it issues thousands of
            requests and looks like a hang. `working/` is small, but the ceiling
            keeps a reorganised bucket from turning this into one.

    Returns:
        `(prefix, vcf_count)` pairs, phased callsets first and newest first.
        Empty if nothing in the subtree holds VCFs.
    """
    found: list[tuple[str, int]] = []
    queue: list[tuple[str, int]] = [(spec.discovery_root, 0)]
    seen: set[str] = set()
    while queue:
        prefix, depth = queue.pop(0)
        if prefix in seen or depth > max_depth:
            continue
        if len(seen) >= max_prefixes:
            print(
                f"[1_download] Discovery stopped after {max_prefixes} prefixes; "
                f"pass --prefix to name the release directory directly.",
                file=sys.stderr,
            )
            break
        seen.add(prefix)
        try:
            objs = list_s3_prefix_https(prefix)
        except Exception:  # noqa: BLE001 - a dead branch must not abort the search
            continue
        n_vcf = sum(1 for o in objs if o.filename.endswith(".vcf.gz") and o.size > 0)
        if n_vcf:
            found.append((prefix, n_vcf))
            continue
        try:
            subs = list_s3_subprefixes(prefix)
        except Exception:  # noqa: BLE001 - same
            continue
        queue.extend((sub, depth + 1) for sub in subs)
    found.sort(key=lambda pair: _rank_discovered_prefix(pair[0]), reverse=True)
    return found

def list_ebi_prefix_https(prefix: str, timeout_sec: float = 30.0) -> list[S3ObjectInfo]:
    """List files in an EBI HTTPS directory index as `S3ObjectInfo` records."""
    norm = prefix.strip("/") + "/"
    index_url = f"{EBI_HTTPS_BASE}/{norm}"
    req = urllib.request.Request(
        index_url, headers={"User-Agent": "mulbio-1000g-downloader/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    objs: list[S3ObjectInfo] = []
    seen: set[str] = set()
    for href in re.findall(r'href="([^"]+)"', html):
        if href.startswith(("?", "/", "http://", "https://")) or href.endswith("/"):
            continue
        name = urllib.parse.unquote(href)
        if name in seen:
            continue
        seen.add(name)
        objs.append(
            S3ObjectInfo(
                key=f"{norm}{name}",
                size=0,
                url=f"{index_url}{href}",
            )
        )
    return objs


def local_chromosome_coverage(
    raw_dir: Path, requested_chroms: list[str]
) -> tuple[dict[str, Path], list[str]]:
    """Find which requested chromosomes already have a usable VCF in `raw_dir`.

    Keyed on the chromosome parsed out of the filename rather than on any one
    release's naming, so a cohort fetched from a different mirror still counts.
    The same chromosome ships as
    `1kGP_high_coverage_Illumina.chr1.filtered.SNV_INDEL_SV_phased_panel.vcf.gz`
    from EBI and as `CCDG_..._chr1.filtered.shapeit2-duohmm-phased.vcf.gz` in the
    20201028 S3 callset.

    A file counts only if it is non-empty and carries BGZF framing at both ends,
    so a truncated download is reported missing rather than silently accepted.

    Args:
        raw_dir: The cohort's `1_raw` directory.
        requested_chroms: Chromosomes as `parse_requested_chroms` returns them.

    Returns:
        `(covered, missing)`; `covered` maps chromosome to the file found.
    """
    covered: dict[str, Path] = {}
    if raw_dir.is_dir():
        for path in sorted(raw_dir.glob("*.vcf.gz")):
            match = _CHROM_TOKEN_RE.search(path.name)
            if match is None:
                continue
            chrom = match.group("chrom").upper().removeprefix("CHR")
            if chrom in covered or chrom not in requested_chroms:
                continue
            low = path.name.lower()
            if "sites.vcf.gz" in low or "unphased" in low:
                continue
            try:
                verify_bgzf_and_size(path, 0)
            except RuntimeError:
                continue
            covered[chrom] = path
    return covered, [c for c in requested_chroms if c not in covered]

def resolve_release_objects(
    spec: ReleaseSpec,
    override_prefix: str | None = None,
    discover: bool = True,
    allow_mirror: bool = False,
) -> tuple[str, list[S3ObjectInfo]]:
    """Find the active S3 prefix for `spec` and return `(resolved_prefix, objects)`.

    Args:
        spec: The release to resolve.
        override_prefix: Use this prefix instead of searching. Fails loudly if it
            holds no `.vcf.gz`, rather than falling back and hiding the typo.
        discover: When the declared prefixes are all empty, search
            `spec.discovery_root` for one that is not. The bucket gets
            reorganised, so this is what keeps a stale constant from stopping a
            multi-day download.

    Returns:
        `(prefix, objects)` for the first prefix holding VCFs.

    Raises:
        RuntimeError: If no prefix yields any `.vcf.gz`.
    """
    if override_prefix:
        prefix = override_prefix if override_prefix.endswith("/") else override_prefix + "/"
        objs = list_s3_prefix_https(prefix)
        if not any(o.filename.endswith(".vcf.gz") for o in objs):
            raise RuntimeError(
                f"--prefix {prefix!r} listed {len(objs)} object(s) and no .vcf.gz."
            )
        return prefix, objs

    last_err: Exception | None = None
    for prefix in spec.candidate_prefixes:
        try:
            objs = list_s3_prefix_https(prefix)
            non_empty = [o for o in objs if o.size > 0]
            if any(o.filename.endswith(".vcf.gz") for o in non_empty):
                return prefix, non_empty
        except Exception as exc:
            last_err = exc

    # The declared mirror is tried before discovery: a guessed sibling directory
    # can hold a different callset entirely. `20201028_3202_raw_GT_with_annot/`
    # has 50 non-empty VCFs of unphased raw GATK genotypes, and discovery would
    # have served those as the phased SNV+INDEL+SV panel.

    if allow_mirror and spec.ebi_mirror_prefix:
        try:
            mirror_objs = list_ebi_prefix_https(spec.ebi_mirror_prefix)
            if any(o.filename.endswith(".vcf.gz") for o in mirror_objs):
                print(
                    f"[1_download] S3 holds no non-empty VCFs for {spec.name}; "
                    f"falling back to EBI HTTPS mirror ({EBI_HTTPS_BASE}/{spec.ebi_mirror_prefix}).",
                    file=sys.stderr,
                )
                return spec.ebi_mirror_prefix, mirror_objs
        except Exception as exc:
            last_err = exc

    if discover:
        for prefix, n_vcf in discover_release_prefixes(spec):
            owner = next(
                (
                    other
                    for other in RELEASES.values()
                    if other.name != spec.name and prefix in other.candidate_prefixes
                ),
                None,
            )
            if owner is not None:
                # Recovering from a reorganised bucket is one thing; quietly handing
                # back a different callset is another. The 20201028 release is
                # shapeit2-duohmm phased SNV+INDEL with no structural variants, so
                # standing in for the SNV+INDEL+SV panel would change the science,
                # not just the path. Discovery is a path search, not a data choice.
                raise RuntimeError(
                    f"Release {spec.name!r} has no VCFs at its declared prefixes, and "
                    f"the only candidate found was {prefix}, which belongs to release "
                    f"{owner.name!r} ({owner.description}).\n"
                    f"  That is a different callset, so it is not substituted "
                    f"automatically.\n"
                    f"  Re-run with `--release {owner.name}` to choose it deliberately, "
                    f"or `--prefix` to name a path."
                )
            print(
                f"[1_download] Declared prefixes hold no VCFs; discovered "
                f"{prefix} with {n_vcf} .vcf.gz, which matches no other known "
                f"release. Using it.",
                file=sys.stderr,
            )
            return prefix, [o for o in list_s3_prefix_https(prefix) if o.size > 0]

    detail = describe_release_lookup(spec)
    cause = f"last error: {last_err}" if last_err is not None else (
        "no request failed, so the prefixes listed cleanly and simply hold no .vcf.gz"
    )
    raise RuntimeError(
        f"No VCF objects for release {spec.name!r} in s3://{S3_BUCKET} ({cause}).\n"
        f"{detail}\n"
        "  If the release moved, pass the new prefix via --release or update "
        "RELEASES[...].candidate_prefixes."
    )


def resolve_metadata_objects(spec: ReleaseSpec) -> list[S3ObjectInfo]:
    found: list[S3ObjectInfo] = []
    seen_names: set[str] = set()
    for candidate_group in spec.metadata_keys:
        for key in candidate_group:
            info = head_s3_key_https(key)
            if info is not None and info.filename not in seen_names:
                found.append(info)
                seen_names.add(info.filename)
                break
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download 1000 Genomes phased VCFs and sample metadata from s3://1000genomes into 1_raw."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Override datasets/1000_genomes/1_raw directory.",
    )
    parser.add_argument(
        "--release",
        choices=tuple(RELEASES.keys()),
        default="nygc_30x_grch38",
        help="1000 Genomes callset to pull (default: nygc_30x_grch38 for GRCh38 / NTv3 alignment).",
    )
    parser.add_argument(
        "--chroms",
        nargs="+",
        default=["autosomes"],
        help="Chromosomes to pull: e.g. `22`, `21 22`, `1-5`, `autosomes` (1..22, default), or `all` (1..22,X,Y).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "aws", "https"],
        default="auto",
        help="Transfer tool: `aws` (`aws s3 cp --no-sign-request`), `https` (`wget`/HTTPS), or `auto` (default).",
    )
    parser.add_argument(
        "--no-tbi", action="store_true", help="Skip `.tbi`/`.csi` tabix index files."
    )
    parser.add_argument(
        "--no-metadata",
        action="store_true",
        help="Skip sample population `.panel`/`.ped` files.",
    )
    parser.add_argument(
        "--no-verify-md5",
        action="store_true",
        help="Skip post-download manifest MD5 verification.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=MIN_LOCAL_FREE_GB_DEFAULT,
        help="Disk reserve floor (GB).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List resolved S3 keys and sizes without downloading.",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help=(
            "Inflate every already-present archive and re-download only the ones "
            "holding a corrupt block. Unlike --force this re-fetches nothing that "
            "is readable, so a single bad chromosome costs one file rather than "
            "the whole release."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present and verified.",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help=(
            "S3 key prefix to pull VCFs from, bypassing the release's built-in "
            "candidates and the discovery search. Use when the bucket has been "
            "reorganised and you already know the new path."
        ),
    )
    args = parser.parse_args(argv)

    raw_dir = cohort_raw_dir(__file__, args.dest)
    spec = RELEASES[args.release]
    requested_chroms = parse_requested_chroms(args.chroms)
    backend = resolve_backend(args.backend)

    if not args.force and not args.prefix:
        covered, missing_local = local_chromosome_coverage(raw_dir, requested_chroms)
        unmet = [
            c
            for c in missing_local
            if not (c == "Y" and spec.name.startswith("nygc_30x"))
        ]
        if covered and not unmet:
            print(
                f"[1_download] All {len(covered)} requested chromosome(s) already present "
                f"and BGZF-framed in {raw_dir}; nothing to download."
            )
            for chrom in requested_chroms:
                found = covered.get(chrom)
                if found is not None:
                    print(
                        f"[1_download]   chr{chrom}: {found.name} "
                        f"({found.stat().st_size / (1024**3):.2f} GB)"
                    )
            print(
                "[1_download] Re-run with --force to download again, or delete the "
                "files you want replaced."
            )
            return 0

    print(
        f"[1_download] Querying s3://{S3_BUCKET} ({S3_REGION}) for release={spec.name} ({spec.genome_build}) ..."
    )
    resolved_prefix, prefix_objects = resolve_release_objects(
        spec, args.prefix, allow_mirror=(args.prefix is None)
    )
    selected_objs, missing_chroms = select_chromosome_objects(
        prefix_objects,
        requested_chroms=requested_chroms,
        release_name=spec.name,
        include_tbi=not args.no_tbi,
    )

    if missing_chroms:
        if missing_chroms == ["Y"] and spec.name.startswith("nygc_30x"):
            print(
                "[1_download] Note: NYGC 30x phased panels cover chr1..22 + chrX (chrY is omitted upstream)."
            )
        else:
            raise RuntimeError(
                f"Could not find phased VCFs for chromosome(s) {missing_chroms} under s3://{S3_BUCKET}/{resolved_prefix}"
            )

    metadata_objs = [] if args.no_metadata else resolve_metadata_objects(spec)
    if not args.no_metadata and not metadata_objs:
        # Silent until now: the plan simply carried no panel. `2_preprocess
        # --unrelated-only` needs `integrated_call_samples_v3.20130502.ALL.panel`
        # to cut 3,202 samples down to the 2,504 unrelated founders, and would
        # fail only after this download had finished.
        print(
            "[1_download] WARNING: none of the release's metadata keys resolved, so no "
            "`.panel` file will be fetched. `2_preprocess.py --unrelated-only` needs it; "
            "re-run with --prefix/--release pointing at a release whose metadata exists, "
            "or fetch the panel by hand.",
            file=sys.stderr,
        )
    plan: list[S3ObjectInfo] = []
    seen_filenames: set[str] = set()
    for item in (*metadata_objs, *selected_objs):
        if item.filename not in seen_filenames:
            plan.append(item)
            seen_filenames.add(item.filename)

    total_bytes = sum(o.size for o in plan)
    print(
        f"[1_download] Resolved {len(plan)} file(s) ({total_bytes / (1024**3):.2f} GB total) "
        f"via backend={backend} -> {raw_dir}"
    )
    for item in plan:
        print(f"  - s3://{S3_BUCKET}/{item.key}  ({item.size / (1024**2):.2f} MB)")

    if args.dry_run:
        return 0

    raw_dir.mkdir(parents=True, exist_ok=True)
    bytes_remaining = sum(
        o.size
        for o in plan
        if args.force
        or not (raw_dir / o.filename).is_file()
        or (raw_dir / o.filename).stat().st_size != o.size
    )
    ensure_local_space(
        raw_dir, required_bytes=bytes_remaining, min_free_gb=args.min_free_gb
    )

    repair_targets: set[str] = set()
    if args.repair:
        repair_targets = remove_corrupt_archives(
            [raw_dir / o.filename for o in plan if (raw_dir / o.filename).is_file()]
        )

    downloaded_count = 0
    for item in plan:
        dest_file = raw_dir / item.filename
        if download_s3_object(
            item,
            dest_file,
            backend=backend,
            min_free_gb=args.min_free_gb,
            force=args.force,
        ):
            downloaded_count += 1

    if repair_targets:
        # Closes the loop on --repair: the removals are printed as they happen, but
        # until now nothing confirmed the replacements actually came back.
        still_missing = sorted(n for n in repair_targets if not (raw_dir / n).is_file())
        if still_missing:
            print(
                f"[1_download] --repair: {len(still_missing)} removed archive(s) were "
                f"NOT re-downloaded: {', '.join(still_missing)}",
                file=sys.stderr,
            )
        else:
            print(
                f"[1_download] --repair: re-downloaded all "
                f"{len(repair_targets)} corrupt archive(s)."
            )

    if not args.no_verify_md5:
        manifest_md5s = load_manifest_md5s(raw_dir)
        checked_md5 = 0
        unchecked: list[str] = []
        for item in plan:
            expected_md5 = manifest_md5s.get(item.filename)
            if not expected_md5:
                unchecked.append(item.filename)
                continue
            local_file = raw_dir / item.filename
            if local_file.is_file():
                actual_md5 = compute_md5(local_file)
                if actual_md5 != expected_md5:
                    raise RuntimeError(
                        f"Manifest MD5 mismatch on {item.filename}: expected {expected_md5}, got {actual_md5}"
                    )
                checked_md5 += 1
        if unchecked:
            print(
                f"[1_download] NOTE: {len(unchecked)} file(s) have no entry in any "
                "MD5 manifest, so only their byte count and trailing BGZF marker "
                "were checked. Neither sees a corrupt block in the middle of a "
                "file. Run with --repair to inflate them and find out."
            )
        if checked_md5:
            print(
                f"[1_download] Verified {checked_md5} file(s) against upstream MD5 manifest."
            )

    receipt = {
        "dataset": "1000_genomes",
        "release": spec.name,
        "genome_build": spec.genome_build,
        "description": spec.description,
        "s3_bucket": S3_BUCKET,
        "s3_region": S3_REGION,
        "s3_prefix": resolved_prefix,
        "requested_chroms": requested_chroms,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": [
            {
                "filename": o.filename,
                "s3_key": o.key,
                "size_bytes": o.size,
                "etag": o.etag,
            }
            for o in plan
        ],
    }
    tmp_receipt = raw_dir / ".tmp_download_manifest.json"
    tmp_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    tmp_receipt.replace(raw_dir / "download_manifest.json")

    print(
        f"[DONE] 1000 Genomes Tier-1 ready in {raw_dir} | "
        f"release={spec.name} ({spec.genome_build}) | newly_downloaded={downloaded_count}/{len(plan)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
