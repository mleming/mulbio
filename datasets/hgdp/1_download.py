#!/usr/bin/env python3
"""
datasets/hgdp/1_download.py

Downloads open-access Human Genome Diversity Project (HGDP, Bergstrom et al.,
Science 2020; 929 high-coverage GRCh38 whole genomes across 54 global populations)
per-chromosome VCFs (`.vcf.gz` + `.tbi`) and sample metadata (`hgdp_wgs.20190516.metadata.txt`)
into `datasets/hgdp/1_raw/` with no login or credentials.

Intentionally imports nothing from `src/mulbio` so raw acquisition can run
standalone on any VM or transfer node.

Usage:
    python3 datasets/hgdp/1_download.py --chroms 22 --dry-run
    python3 datasets/hgdp/1_download.py --chroms 21 22
    python3 datasets/hgdp/1_download.py --chroms autosomes
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request

DATASETS_DIR = Path(__file__).resolve().parents[1]
if str(DATASETS_DIR) not in sys.path:
    sys.path.insert(0, str(DATASETS_DIR))

try:
    from _download_utils import cohort_raw_dir
except ImportError:
    def cohort_raw_dir(script_file: str | Path, override: Path | None = None) -> Path:
        return override.resolve() if override is not None else Path(script_file).resolve().parent / "1_raw"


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
        description="Sanger/IGSR HGDP 30x GRCh38 Statistically Phased Autosomes (929 samples, 54 populations)",
        vcf_bases=(
            "https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/stat_phasing",
            "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/HGDP/data",
        ),
        vcf_patterns=(
            "hgdp_wgs.20190516.statphase.autosomes.chr{chrom}.vcf.gz",
            "hgdp_wgs.20190516.full.chr{chrom}.vcf.gz",
        ),
        metadata_urls=(
            "https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/metadata/hgdp_wgs.20190516.metadata.txt",
            "https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/hgdp_wgs.20190516.metadata.txt",
            "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/HGDP/hgdp_wgs.20190516.metadata.txt",
        ),
    ),
    "sanger_full_grch38": HGDPReleaseSpec(
        name="sanger_full_grch38",
        genome_build="GRCh38",
        description="Sanger/IGSR HGDP 30x GRCh38 Full WGS SNV+INDEL chr1-22,X,Y (929 samples)",
        vcf_bases=(
            "https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516",
            "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/HGDP/data",
        ),
        vcf_patterns=(
            "hgdp_wgs.20190516.full.chr{chrom}.vcf.gz",
        ),
        metadata_urls=(
            "https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/metadata/hgdp_wgs.20190516.metadata.txt",
            "https://ngs.sanger.ac.uk/production/hgdp/hgdp_wgs.20190516/hgdp_wgs.20190516.metadata.txt",
        ),
    ),
}

_HREF_RE = re.compile(r'href=["\']([^"\'?#]+)["\']', re.IGNORECASE)
_CHROM_TOKEN_RE = re.compile(r"(?:^|[._-])chr(?P<chrom>[0-9]{1,2}|X|Y|MT)(?:[._-]|$)", re.IGNORECASE)


def ensure_local_space(target_dir: Path, required_bytes: int, min_free_gb: float) -> None:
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


def _probe_url(url: str, timeout_sec: float = 20.0) -> int | None:
    if url.startswith("file://"):
        lp = Path(urllib.request.url2pathname(url[7:]))
        return lp.stat().st_size if lp.is_file() else None
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "mulbio-hgdp-downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            clen = resp.headers.get("Content-Length")
            return int(clen) if clen and clen.isdigit() else 0
    except urllib.error.HTTPError as err:
        if err.code == 405:
            req_g = urllib.request.Request(
                url,
                headers={"User-Agent": "mulbio-hgdp-downloader/1.0", "Range": "bytes=0-0"},
            )
            try:
                with urllib.request.urlopen(req_g, timeout=timeout_sec) as resp:
                    cr = resp.headers.get("Content-Range", "")
                    return int(cr.rsplit("/", 1)[-1]) if ("/" in cr and cr.rsplit("/", 1)[-1].isdigit()) else 0
            except Exception:
                return None
        return None
    except Exception:
        return None


def _discover_index_filenames(base_url: str, timeout_sec: float = 20.0) -> list[str]:
    if base_url.startswith("file://"):
        lp = Path(urllib.request.url2pathname(base_url[7:]))
        return sorted(p.name for p in lp.iterdir() if p.is_file()) if lp.is_dir() else []
    req = urllib.request.Request(base_url.rstrip("/") + "/", headers={"User-Agent": "mulbio-hgdp-downloader/1.0"})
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


def resolve_chrom_urls(
    chroms: list[str],
    spec: HGDPReleaseSpec,
    explicit_base: str | None,
    timeout_sec: float = 20.0,
) -> list[tuple[str, str, int]]:
    env_base = os.environ.get("HGDP_BASE_URL", "").strip()
    bases = (
        [explicit_base.rstrip("/")]
        if explicit_base
        else ([env_base.rstrip("/")] if env_base else [b.rstrip("/") for b in spec.vcf_bases])
    )

    resolved: list[tuple[str, str, int]] = []
    for base in bases:
        listing = _discover_index_filenames(base, timeout_sec=timeout_sec)
        by_chrom: dict[str, str] = {}
        for fname in listing:
            if not fname.lower().endswith(".vcf.gz"):
                continue
            m = _CHROM_TOKEN_RE.search(fname)
            if m:
                by_chrom.setdefault(m.group("chrom").upper(), fname)

        candidate_items: list[tuple[str, str, int]] = []
        for chrom in chroms:
            chosen_name = by_chrom.get(chrom)
            if chosen_name is None:
                for pat in spec.vcf_patterns:
                    cand = pat.format(chrom=chrom)
                    if _probe_url(f"{base}/{cand}", timeout_sec=timeout_sec) is not None:
                        chosen_name = cand
                        break
            if chosen_name is not None:
                vcf_url = f"{base}/{chosen_name}"
                sz = _probe_url(vcf_url, timeout_sec=timeout_sec) or 0
                candidate_items.append((chosen_name, vcf_url, sz))
                tbi_name = f"{chosen_name}.tbi"
                tbi_url = f"{base}/{tbi_name}"
                if tbi_name in listing or _probe_url(tbi_url, timeout_sec=timeout_sec) is not None:
                    tbi_sz = _probe_url(tbi_url, timeout_sec=timeout_sec) or 0
                    candidate_items.append((tbi_name, tbi_url, tbi_sz))

        if candidate_items:
            resolved = candidate_items
            break

    if not any(fn.endswith(".vcf.gz") for fn, _, _ in resolved):
        raise SystemExit(
            f"Could not resolve HGDP VCFs for chroms={chroms} on mirror(s): {bases}.\n"
            "Verify upstream mirror URLs at https://www.internationalgenome.org/data-portal/data-collection/hgdp "
            "and pass `--base-url <mirror_url>` (or set `HGDP_BASE_URL`)."
        )
    return resolved


def resolve_metadata_url(
    spec: HGDPReleaseSpec,
    explicit_base: str | None,
    timeout_sec: float = 20.0,
) -> tuple[str, str] | None:
    candidates: list[str] = []
    if explicit_base:
        base = explicit_base.rstrip("/")
        candidates.extend(
            [
                f"{base}/hgdp_wgs.20190516.metadata.txt",
                f"{base}/metadata/hgdp_wgs.20190516.metadata.txt",
            ]
        )
        for fn in _discover_index_filenames(base, timeout_sec=timeout_sec):
            if any(fn.lower().endswith(ext) for ext in (".metadata.txt", "_metadata.tsv", ".panel", "sample_info.tsv")):
                candidates.append(f"{base}/{fn}")
    candidates.extend(spec.metadata_urls)

    for url in candidates:
        if _probe_url(url, timeout_sec=timeout_sec) is not None:
            return url.rsplit("/", 1)[-1], url
    return None


def download_file_atomic(url: str, dest: Path, timeout_sec: float = 60.0) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / f".part_{dest.name}"
    existing = part.stat().st_size if part.is_file() else 0

    headers = {"User-Agent": "mulbio-hgdp-downloader/1.0"}
    if existing > 0 and not url.startswith("file://"):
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
    p = argparse.ArgumentParser(description="Download open-access HGDP GRCh38 phased VCFs and metadata into datasets/hgdp/1_raw.")
    p.add_argument("--dest", type=Path, default=None, help="Override datasets/hgdp/1_raw directory.")
    p.add_argument("--release", choices=list(RELEASES), default="sanger_phased_grch38")
    p.add_argument(
        "--chroms",
        nargs="+",
        default=["autosomes"],
        help="Chromosomes to download: e.g. `22`, `1-5`, `autosomes` (default), or `all`.",
    )
    p.add_argument("--base-url", type=str, default=None, help="Override upstream HGDP VCF directory URL.")
    p.add_argument("--no-metadata", action="store_true", help="Skip downloading HGDP sample population metadata.")
    p.add_argument("--no-verify-bgzf", action="store_true", help="Disable 28-byte BGZF EOF verification.")
    p.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = cohort_raw_dir(__file__, args.dest)
    spec = RELEASES[args.release]
    chroms = parse_requested_chroms(args.chroms)
    if spec.name == "sanger_phased_grch38" and any(c in ("X", "Y") for c in chroms):
        print("[NOTE] sanger_phased_grch38 publishes phased autosomes (1..22); use --release sanger_full_grch38 for X/Y.")
        chroms = [c for c in chroms if c not in ("X", "Y")]
        if not chroms:
            raise SystemExit("No autosomes remaining after filtering X/Y.")

    if args.dry_run and not args.base_url:
        base_disp = spec.vcf_bases[0]
        pat = spec.vcf_patterns[0]
        print(f"[DRY-RUN] HGDP 1_download ({spec.name}) -> {raw_dir}")
        if not args.no_metadata:
            print(f"  - {spec.metadata_urls[0]}")
        for c in chroms:
            print(f"  - {base_disp}/{pat.format(chrom=c)} (+ .tbi)")
        return 0

    items = resolve_chrom_urls(chroms, spec, args.base_url, timeout_sec=args.timeout)
    meta_pair = None if args.no_metadata else resolve_metadata_url(spec, args.base_url, timeout_sec=args.timeout)

    if args.dry_run:
        print(f"[DRY-RUN] Resolved {len(items)} HGDP archive(s) -> {raw_dir}")
        if meta_pair:
            print(f"  - {meta_pair[1]}")
        for fn, u, sz in items:
            print(f"  - {fn:<56} ({sz / (1024**2):.2f} MB) <- {u}")
        return 0

    ensure_local_space(raw_dir, required_bytes=sum(sz for _, _, sz in items), min_free_gb=args.min_free_gb)

    manifest_files: list[dict[str, object]] = []
    if meta_pair is not None:
        m_name, m_url = meta_pair
        m_dest = raw_dir / m_name
        if not m_dest.is_file() or args.overwrite:
            print(f"[GET]  {m_url} -> {m_dest}")
            nb, sha = download_file_atomic(m_url, m_dest, timeout_sec=args.timeout)
            manifest_files.append({"filename": m_name, "url": m_url, "size_bytes": nb, "sha256": sha})

    for fname, url, est_sz in items:
        dest = raw_dir / fname
        is_bgzf = fname.lower().endswith((".vcf.gz", ".tbi"))
        if dest.is_file() and not args.overwrite:
            if not is_bgzf or args.no_verify_bgzf or verify_bgzf_eof(dest):
                print(f"[SKIP] {fname} already present and valid.")
                continue
        ensure_local_space(raw_dir, required_bytes=est_sz, min_free_gb=args.min_free_gb)
        print(f"[GET]  {url} -> {dest}")
        nb, sha = download_file_atomic(url, dest, timeout_sec=args.timeout)
        if is_bgzf and not args.no_verify_bgzf and not verify_bgzf_eof(dest):
            dest.unlink(missing_ok=True)
            raise SystemExit(f"Downloaded BGZF file `{fname}` is missing its 28-byte EOF block (deleted).")
        manifest_files.append({"filename": fname, "url": url, "size_bytes": nb, "sha256": sha})
        print(f"[OK]   {fname} ({nb / (1024**2):.2f} MB)")

    if manifest_files:
        (raw_dir / "download_manifest.json").write_text(
            json.dumps(
                {
                    "dataset": "hgdp",
                    "release": spec.name,
                    "genome_build": spec.genome_build,
                    "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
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