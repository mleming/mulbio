#!/usr/bin/env python3
"""
datasets/hgdp/1_download.py

Downloads open-access Human Genome Diversity Project (HGDP, GRCh38 WGS)
per-chromosome VCFs (`.vcf.gz` + `.tbi`) and sample population metadata
into `datasets/hgdp/1_raw/` with no login or credentials.

Upstream mirror families (`--release`):
  - `auto` (default): Tries Sanger FTP/HTTP (`stat_phasing` then root `hgdp_wgs.20190516`
    full `.vcf.gz`), then falls back automatically to the gnomAD v3.1.2 HGDP+1KG GRCh38
    callset on Google Cloud Public Data / AWS Open Data.
  - `gnomad_v3_grch38`: GCS / AWS S3 gnomAD v3.1.2 HGDP+1KG subset
    (`gnomad.genomes.v3.1.2.hgdp_tgp.chr<N>.vcf.bgz`, saved locally as `.vcf.gz`).
  - `sanger_phased_grch38` / `sanger_full_grch38`: Sanger FTP/HTTP mirrors.

Usage:
    python3 datasets/hgdp/1_download.py --chroms 22
    python3 datasets/hgdp/1_download.py --release gnomad_v3_grch38 --chroms 22
    python3 datasets/hgdp/1_download.py --chroms 22 --base-url <mirror_url>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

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


MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

BGZF_EOF_BLOCK = (
    b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00\x42\x43"
    b"\x02\x00\x1b\x00\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00"
)

AUTOSOMES: tuple[str, ...] = tuple(str(i) for i in range(1, 23))
ALL_CHROMS: tuple[str, ...] = (*AUTOSOMES, "X", "Y")


@dataclass(frozen=True)
class HGDPReleaseSpec:
    name: str
    genome_build: str
    description: str
    vcf_bases: tuple[str, ...]
    vcf_patterns: tuple[str, ...]
    metadata_urls: tuple[str, ...]


RELEASES: dict[str, HGDPReleaseSpec] = {
    "sanger_phased_grch38": HGDPReleaseSpec(
        name="sanger_phased_grch38",
        genome_build="GRCh38",
        description="Sanger HGDP 30x GRCh38 Statistically Phased Autosomes (929 samples, 54 populations)",
        vcf_bases=(
            "ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/stat_phasing",
            "http://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/stat_phasing",
            "ftp://ftp.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/stat_phasing",
            "https://ftp.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/stat_phasing",
        ),
        vcf_patterns=("hgdp_wgs.20190516.statphase.autosomes.chr{chrom}.vcf.gz",),
        metadata_urls=(
            "ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/metadata/hgdp_wgs.20190516.metadata.txt",
            "http://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/metadata/hgdp_wgs.20190516.metadata.txt",
            "ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/hgdp_wgs.20190516.metadata.txt",
            "https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/metadata/genomes/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz",
        ),
    ),
    "sanger_full_grch38": HGDPReleaseSpec(
        name="sanger_full_grch38",
        genome_build="GRCh38",
        description="Sanger HGDP 30x GRCh38 Full WGS SNV+INDEL chr1-22,X,Y (929 samples)",
        vcf_bases=(
            "ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516",
            "http://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516",
            "ftp://ftp.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516",
            "https://ftp.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516",
        ),
        vcf_patterns=("hgdp_wgs.20190516.full.chr{chrom}.vcf.gz",),
        metadata_urls=(
            "ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/metadata/hgdp_wgs.20190516.metadata.txt",
            "http://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/metadata/hgdp_wgs.20190516.metadata.txt",
            "ftp://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/hgdp_wgs.20190516.metadata.txt",
            "https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/metadata/genomes/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz",
        ),
    ),
    "gnomad_v3_grch38": HGDPReleaseSpec(
        name="gnomad_v3_grch38",
        genome_build="GRCh38",
        description="gnomAD v3.1.2 High-Coverage GRCh38 HGDP + 1KG Callset (GCS & AWS Open Data)",
        vcf_bases=(
            "https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/vcf/genomes",
            "https://gnomad-public-us-east-1.s3.amazonaws.com/release/3.1.2/vcf/genomes",
        ),
        vcf_patterns=("gnomad.genomes.v3.1.2.hgdp_tgp.chr{chrom}.vcf.bgz",),
        metadata_urls=(
            "https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/metadata/genomes/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz",
            "https://gnomad-public-us-east-1.s3.amazonaws.com/release/3.1.2/metadata/genomes/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz",
        ),
    ),
}

_HREF_RE = re.compile(r'href=["\']([^"\'?#]+)["\']', re.IGNORECASE)
_CHROM_TOKEN_RE = re.compile(
    r"(?:^|[._-])chr(?P<chrom>[0-9]{1,2}|X|Y|MT)(?:[._-]|$)", re.IGNORECASE
)
_CURL_BIN = shutil.which("curl")


def _local_dest_filename(remote_filename: str) -> str:
    """Save `.bgz` files as `.gz` so `mulbio.data.utils.open_text_stream` pipes via `pigz`/`gzip`."""
    if remote_filename.endswith(".vcf.bgz"):
        return remote_filename[:-4] + ".gz"
    if remote_filename.endswith(".vcf.bgz.tbi"):
        return remote_filename[:-8] + ".gz.tbi"
    if remote_filename.endswith(".tsv.bgz"):
        return remote_filename[:-4] + ".gz"
    return remote_filename


def ensure_local_space(
    target_dir: Path, required_bytes: int, min_free_gb: float
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(target_dir).free
    floor_bytes = int(min_free_gb * (1024**3))
    if free_bytes - required_bytes < floor_bytes:
        raise SystemExit(
            f"[DISK GUARDRAIL] Downloading {required_bytes / (1024**3):.2f} GB into {target_dir} "
            f"({free_bytes / (1024**3):.2f} GB free) would drop below {min_free_gb:.1f} GB reserve floor."
        )


def parse_requested_chroms(raw_tokens: list[str]) -> list[str]:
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
            if cleaned not in ALL_CHROMS:
                raise SystemExit(
                    f"Unsupported chromosome token {item!r}. Expected 1..22, X, Y, range 1-5, 'autosomes', or 'all'."
                )
            expanded.append(cleaned)

    deduped = list(dict.fromkeys(expanded))
    if not deduped:
        raise SystemExit("No chromosomes specified.")
    return deduped


def verify_bgzf_eof(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 28:
        return False
    with open(path, "rb") as fh:
        head = fh.read(2)
        fh.seek(-28, os.SEEK_END)
        tail = fh.read(28)
    return head == b"\x1f\x8b" and tail == BGZF_EOF_BLOCK


def _probe_url(url: str, timeout_sec: float = 15.0) -> tuple[int | None, str]:
    if url.startswith("file://"):
        lp = Path(urllib.request.url2pathname(url[7:]))
        return (
            (lp.stat().st_size, "ok")
            if lp.is_file()
            else (None, "local file not found")
        )

    if url.startswith("ftp://"):
        if _CURL_BIN:
            res = subprocess.run(
                [_CURL_BIN, "-fsSIL", "--max-time", str(int(max(5, timeout_sec))), url],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                m = re.search(
                    r"Content-Length:\s*(\d+)", res.stdout, flags=re.IGNORECASE
                )
                return (int(m.group(1)) if m else 0, "ok")
            msg = (res.stderr or f"curl exit {res.returncode}").strip()
            return (None, msg.splitlines()[-1] if msg else "ftp probe failed")
        try:
            with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
                clen = resp.headers.get("Content-Length")
                return (int(clen) if clen and clen.isdigit() else 0, "ok")
        except Exception as exc:
            return (None, f"{type(exc).__name__}: {exc}")

    req = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": "mulbio-hgdp-downloader/1.1"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            clen = resp.headers.get("Content-Length")
            return (int(clen) if clen and clen.isdigit() else 0, "ok")
    except urllib.error.HTTPError as err:
        if err.code in (403, 405):
            req_g = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "mulbio-hgdp-downloader/1.1",
                    "Range": "bytes=0-0",
                },
            )
            try:
                with urllib.request.urlopen(req_g, timeout=timeout_sec) as resp:
                    cr = resp.headers.get("Content-Range", "")
                    sz = (
                        int(cr.rsplit("/", 1)[-1])
                        if ("/" in cr and cr.rsplit("/", 1)[-1].isdigit())
                        else 0
                    )
                    return (sz, "ok")
            except Exception as exc2:
                return (
                    None,
                    f"HTTP {err.code} / Range GET {type(exc2).__name__}: {exc2}",
                )
        return (None, f"HTTP {err.code} {err.reason}")
    except ssl.SSLError as ssl_err:
        return (None, f"SSLError: {ssl_err}")
    except Exception as exc:
        return (None, f"{type(exc).__name__}: {exc}")


def _discover_index_filenames(base_url: str, timeout_sec: float = 15.0) -> list[str]:
    if base_url.startswith("file://"):
        lp = Path(urllib.request.url2pathname(base_url[7:]))
        return (
            sorted(p.name for p in lp.iterdir() if p.is_file()) if lp.is_dir() else []
        )
    if base_url.startswith("ftp://") and _CURL_BIN:
        res = subprocess.run(
            [
                _CURL_BIN,
                "-fsSL",
                "--list-only",
                "--max-time",
                str(int(max(5, timeout_sec))),
                base_url.rstrip("/") + "/",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return sorted(
                {
                    ln.strip()
                    for ln in res.stdout.splitlines()
                    if ln.strip() and not ln.startswith(".")
                }
            )
        return []
    req = urllib.request.Request(
        base_url.rstrip("/") + "/", headers={"User-Agent": "mulbio-hgdp-downloader/1.1"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        names: list[str] = []
        for href in _HREF_RE.findall(html):
            clean = urllib.parse.unquote(href.rstrip("/")).rsplit("/", 1)[-1]
            if clean and not clean.startswith("."):
                names.append(clean)
        return sorted(set(names))
    except Exception:
        return []


def resolve_chrom_urls_for_spec(
    chroms: list[str],
    spec: HGDPReleaseSpec,
    explicit_base: str | None,
    timeout_sec: float = 15.0,
) -> tuple[list[tuple[str, str, int]], list[str]]:
    env_base = os.environ.get("HGDP_BASE_URL", "").strip()
    bases = (
        [explicit_base.rstrip("/")]
        if explicit_base
        else (
            [env_base.rstrip("/")]
            if env_base
            else [b.rstrip("/") for b in spec.vcf_bases]
        )
    )

    diags: list[str] = []
    for base in bases:
        listing = _discover_index_filenames(base, timeout_sec=timeout_sec)
        by_chrom: dict[str, str] = {}
        for fname in listing:
            low = fname.lower()
            if not low.endswith((".vcf.gz", ".vcf.bgz")):
                continue
            m = _CHROM_TOKEN_RE.search(fname)
            if m:
                by_chrom.setdefault(m.group("chrom").upper(), fname)

        candidate_items: list[tuple[str, str, int]] = []
        first_err = ""
        for chrom in chroms:
            remote_name = by_chrom.get(chrom)
            sz: int | None = None
            if remote_name is not None:
                sz, err = _probe_url(f"{base}/{remote_name}", timeout_sec=timeout_sec)
                if sz is None:
                    first_err = first_err or err
                    remote_name = None
            if remote_name is None:
                for pat in spec.vcf_patterns:
                    cand = pat.format(chrom=chrom)
                    cand_sz, err = _probe_url(f"{base}/{cand}", timeout_sec=timeout_sec)
                    if cand_sz is not None:
                        remote_name = cand
                        sz = cand_sz
                        break
                    first_err = first_err or f"{cand} -> {err}"

            if remote_name is not None:
                local_vcf = _local_dest_filename(remote_name)
                candidate_items.append((local_vcf, f"{base}/{remote_name}", sz or 0))
                tbi_remote = f"{remote_name}.tbi"
                tbi_sz, _ = _probe_url(f"{base}/{tbi_remote}", timeout_sec=timeout_sec)
                if tbi_remote in listing or tbi_sz is not None:
                    candidate_items.append(
                        (
                            _local_dest_filename(tbi_remote),
                            f"{base}/{tbi_remote}",
                            tbi_sz or 0,
                        )
                    )

        if any(fn.endswith(".vcf.gz") for fn, _, _ in candidate_items):
            return candidate_items, diags
        diags.append(
            f"  - [{spec.name}] {base}: {first_err or 'no matching chr VCFs found'}"
        )

    return [], diags


def resolve_metadata_url(
    spec: HGDPReleaseSpec,
    explicit_base: str | None,
    timeout_sec: float = 15.0,
) -> tuple[str, str] | None:
    candidates: list[str] = []
    if explicit_base:
        base = explicit_base.rstrip("/")
        candidates.extend(
            [
                f"{base}/hgdp_wgs.20190516.metadata.txt",
                f"{base}/metadata/hgdp_wgs.20190516.metadata.txt",
                f"{base}/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz",
            ]
        )
        for fn in _discover_index_filenames(base, timeout_sec=timeout_sec):
            if any(
                fn.lower().endswith(ext)
                for ext in (
                    ".metadata.txt",
                    "_metadata.tsv",
                    ".tsv.bgz",
                    ".panel",
                    "sample_info.tsv",
                )
            ):
                candidates.append(f"{base}/{fn}")
    candidates.extend(spec.metadata_urls)

    for url in dict.fromkeys(candidates):
        sz, _ = _probe_url(url, timeout_sec=timeout_sec)
        if sz is not None:
            remote_fn = url.rsplit("/", 1)[-1]
            return _local_dest_filename(remote_fn), url
    return None


def download_file_atomic(
    url: str, dest: Path, timeout_sec: float = 60.0
) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / f".part_{dest.name}"

    if url.startswith("ftp://") and _CURL_BIN:
        cmd = [_CURL_BIN, "-fL", "--retry", "3", "-C", "-", "-o", str(part), url]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"curl FTP download failed (exit {res.returncode}) for {url}"
            )
    else:
        existing = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": "mulbio-hgdp-downloader/1.1"}
        if existing > 0 and url.startswith(("http://", "https://")):
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            code = getattr(resp, "status", 200)
            mode = "ab" if (existing > 0 and code == 206) else "wb"
            with open(part, mode) as out_fh:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)

    digest = hashlib.sha256()
    total = 0
    with open(part, "rb") as fh:
        while True:
            blk = fh.read(4 * 1024 * 1024)
            if not blk:
                break
            digest.update(blk)
            total += len(blk)
    part.replace(dest)
    return total, digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download open-access HGDP GRCh38 WGS VCFs and metadata into datasets/hgdp/1_raw."
    )
    p.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Override datasets/hgdp/1_raw directory.",
    )
    p.add_argument(
        "--release",
        choices=["auto", *RELEASES.keys()],
        default="auto",
        help="Upstream release: 'auto' tries Sanger FTP/HTTP then gnomAD v3.1.2 GCS/S3 (default: auto).",
    )
    p.add_argument(
        "--chroms",
        nargs="+",
        default=["autosomes"],
        help="Chromosomes to download: e.g. `22`, `1-5`, `autosomes` (default), or `all`.",
    )
    p.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Override upstream HGDP VCF directory URL.",
    )
    p.add_argument(
        "--no-metadata",
        action="store_true",
        help="Skip downloading HGDP sample population metadata.",
    )
    p.add_argument(
        "--no-verify-bgzf",
        action="store_true",
        help="Disable 28-byte BGZF EOF verification.",
    )
    p.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    p.add_argument("--timeout", type=float, default=20.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = cohort_raw_dir(__file__, args.dest)
    req_chroms = parse_requested_chroms(args.chroms)

    if args.release == "auto":
        spec_order = [
            RELEASES["sanger_phased_grch38"],
            RELEASES["sanger_full_grch38"],
            RELEASES["gnomad_v3_grch38"],
        ]
    else:
        spec_order = [RELEASES[args.release]]

    chosen_spec: HGDPReleaseSpec | None = None
    items: list[tuple[str, str, int]] = []
    all_diags: list[str] = []

    for cand_spec in spec_order:
        eff_chroms = (
            [c for c in req_chroms if c not in ("X", "Y")]
            if cand_spec.name == "sanger_phased_grch38"
            else req_chroms
        )
        if not eff_chroms:
            continue
        found_items, diags = resolve_chrom_urls_for_spec(
            eff_chroms, cand_spec, args.base_url, timeout_sec=args.timeout
        )
        all_diags.extend(diags)
        if found_items:
            chosen_spec = cand_spec
            items = found_items
            break

    if chosen_spec is None or not items:
        diag_block = "\n".join(all_diags) if all_diags else "  (no mirror responses)"
        raise SystemExit(
            f"Could not resolve HGDP VCFs for chroms={req_chroms}. Probe diagnostics:\n"
            f"{diag_block}\n"
            "Pass `--release gnomad_v3_grch38` or `--base-url <mirror_url>` (or set `HGDP_BASE_URL`)."
        )

    print(f"[MIRROR] Selected release `{chosen_spec.name}` ({chosen_spec.description})")
    meta_pair = (
        None
        if args.no_metadata
        else resolve_metadata_url(chosen_spec, args.base_url, timeout_sec=args.timeout)
    )

    if args.dry_run:
        print(f"[DRY-RUN] Resolved {len(items)} HGDP file(s) -> {raw_dir}")
        if meta_pair:
            print(f"  - {meta_pair[0]:<52} <- {meta_pair[1]}")
        for fn, u, sz in items:
            print(f"  - {fn:<52} ({sz / (1024**2):.2f} MB) <- {u}")
        return 0

    ensure_local_space(
        raw_dir,
        required_bytes=sum(sz for _, _, sz in items),
        min_free_gb=args.min_free_gb,
    )

    manifest_files: list[dict[str, object]] = []
    if meta_pair is not None:
        m_name, m_url = meta_pair
        m_dest = raw_dir / m_name
        if not m_dest.is_file() or args.overwrite:
            print(f"[GET]  {m_url} -> {m_dest}")
            nb, sha = download_file_atomic(m_url, m_dest, timeout_sec=args.timeout)
            manifest_files.append(
                {"filename": m_name, "url": m_url, "size_bytes": nb, "sha256": sha}
            )

    for local_fname, url, est_sz in items:
        dest = raw_dir / local_fname
        is_bgzf = local_fname.lower().endswith((".vcf.gz", ".tbi", ".tsv.gz"))
        if dest.is_file() and not args.overwrite:
            if not is_bgzf or args.no_verify_bgzf or verify_bgzf_eof(dest):
                print(f"[SKIP] {local_fname} already present and valid.")
                continue
        ensure_local_space(raw_dir, required_bytes=est_sz, min_free_gb=args.min_free_gb)
        print(f"[GET]  {url} -> {dest}")
        nb, sha = download_file_atomic(url, dest, timeout_sec=args.timeout)
        if is_bgzf and not args.no_verify_bgzf and not verify_bgzf_eof(dest):
            dest.unlink(missing_ok=True)
            raise SystemExit(
                f"Downloaded BGZF file `{local_fname}` is missing its 28-byte EOF block (deleted)."
            )
        manifest_files.append(
            {"filename": local_fname, "url": url, "size_bytes": nb, "sha256": sha}
        )
        print(f"[OK]   {local_fname} ({nb / (1024**2):.2f} MB)")

    if manifest_files:
        (raw_dir / "download_manifest.json").write_text(
            json.dumps(
                {
                    "dataset": "hgdp",
                    "release": chosen_spec.name,
                    "genome_build": chosen_spec.genome_build,
                    "downloaded_at_utc": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    "files": manifest_files,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(f"[DONE] HGDP raw mirror ready in {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
