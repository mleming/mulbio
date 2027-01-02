#!/usr/bin/env python3
"""Download CADD v1.7 GRCh38 whole-genome SNVs, shard by chromosome, and upload
to a Hugging Face Dataset repository (`mulbio/cadd-grch38-v1.7`).

Usage:
    python3 scripts/publish_cadd_to_hf.py \
        --work-dir /data/cadd_work \
        --repo-id mulbio/cadd-grch38-v1.7 \
        --chroms 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 X Y

Notes:
    - If `tabix` / `bgzip` (from htslib) or `pysam` is installed, each chromosome
      shard is extracted directly via remote/local tabix range query and indexed
      with `.tbi` so inference can perform O(log N) random-access lookups.
    - Uses `HfApi.upload_large_folder()` for resumable, multi-threaded uploads.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_CADD_URL = (
    "https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs.tsv.gz"
)
DEFAULT_CHROMS: tuple[str, ...] = (
    *(str(i) for i in range(1, 23)),
    "X",
    "Y",
)

README_TEMPLATE = """---
license: other
task_categories:
  - tabular-classification
pretty_name: CADD v1.7 GRCh38 Whole-Genome SNVs (Chromosome-Sharded)
tags:
  - genomics
  - cadd
  - grch38
  - mulbio
---

# CADD v1.7 GRCh38 (Chromosome-Sharded for MulBio)

Precomputed CADD v1.7 raw and PHRED-scaled deleteriousness scores for GRCh38
single-nucleotide variants, sharded by chromosome (`bgzip/chr<C>.tsv.gz` + `.tbi`)
for on-demand download during `mulbio` inference.

## License & Attribution
CADD scores are freely available for **non-commercial academic use**; commercial
use requires a license from the University of Washington.

Please cite:
- Schubach M, Maass T, Nazaretyan L, Röner S, Kircher M. *CADD v1.7: using protein
  language models, regulatory CNNs and other nucleotide-level scores to improve
  genome-wide variant predictions.* Nucleic Acids Research, 2024; 52(D1):D1143–D1154.
"""


def _load_hf_token(explicit_token: str | None) -> str | None:
    if explicit_token:
        return explicit_token
    for var in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    secrets = Path.home() / ".config" / "mulbio" / "secrets.env"
    if secrets.is_file():
        for line in secrets.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                    return v.strip().strip("\"'")
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _load_existing_manifest_shards(out_dir: Path) -> dict[str, dict[str, object]]:
    """Load previously recorded shard metadata from `manifest.json` if present."""
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    shards = data.get("shards")
    return shards if isinstance(shards, dict) else {}


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"  [SKIP] Already downloaded: {dest}")
        return
    if shutil.which("curl"):
        subprocess.run(["curl", "-fL", "-C", "-", "-o", str(dest), url], check=True)
    elif shutil.which("wget"):
        subprocess.run(["wget", "-c", "-O", str(dest), url], check=True)
    else:
        print(f"  [DL] Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)


def _norm_chrom(chrom: str) -> str:
    c = chrom.strip()
    return c[3:] if c.lower().startswith("chr") else c


def _shard_via_tabix(source_gz: Path, out_dir: Path, chroms: list[str]) -> dict[str, dict[str, object]]:
    """Fast path: use `tabix` + `bgzip` to slice each chromosome and build `.tbi` indexes."""
    tabix_bin = shutil.which("tabix")
    bgzip_bin = shutil.which("bgzip")
    if not (tabix_bin and bgzip_bin):
        raise RuntimeError("`tabix` and `bgzip` binaries are required for tabix sharding.")

    bgzip_dir = out_dir / "bgzip"
    bgzip_dir.mkdir(parents=True, exist_ok=True)
    existing_shards = _load_existing_manifest_shards(out_dir)
    manifest_shards: dict[str, dict[str, object]] = {}

    # Read header lines once (only needed if at least one chromosome is missing)
    header_lines: list[bytes] | None = None

    for idx, raw_c in enumerate(chroms, start=1):
        c = _norm_chrom(raw_c)
        chrom_key = f"chr{c}"
        out_gz = bgzip_dir / f"chr{c}.tsv.gz"
        out_tbi = bgzip_dir / f"chr{c}.tsv.gz.tbi"
        if not (out_gz.is_file() and out_tbi.is_file()):
            if header_lines is None:
                header_lines = []
                with gzip.open(source_gz, "rb") as fh:
                    for line in fh:
                        if line.startswith(b"#"):
                            header_lines.append(line)
                        else:
                            break
            print(f"  [SHARD {idx}/{len(chroms)}] Extracting {chrom_key} via tabix...")
            tmp_tsv = bgzip_dir / f"chr{c}.tsv.tmp"
            with tmp_tsv.open("wb") as out_f:
                for hline in header_lines:
                    out_f.write(hline)
                subprocess.run(
                    [tabix_bin, str(source_gz), c],
                    stdout=out_f,
                    check=True,
                )
            with out_gz.open("wb") as gz_f:
                subprocess.run([bgzip_bin, "-c", str(tmp_tsv)], stdout=gz_f, check=True)
            tmp_tsv.unlink(missing_ok=True)
            subprocess.run([tabix_bin, "-s", "1", "-b", "2", "-e", "2", str(out_gz)], check=True)
            size_bytes = out_gz.stat().st_size
            print(f"  [HASH  {idx}/{len(chroms)}] Hashing {chrom_key} ({size_bytes / (1024**2):.1f} MB)...")
            sha256 = _sha256_file(out_gz)
        else:
            size_bytes = out_gz.stat().st_size
            prev = existing_shards.get(chrom_key)
            prev_sha = prev.get("sha256") if isinstance(prev, dict) else None
            if (
                isinstance(prev, dict)
                and prev.get("size_bytes") == size_bytes
                and isinstance(prev_sha, str)
                and len(prev_sha) == 64
            ):
                sha256 = prev_sha
                print(
                    f"  [SKIP  {idx}/{len(chroms)}] {chrom_key} already sharded "
                    f"(reused cached SHA-256, {size_bytes / (1024**2):.1f} MB)."
                )
            else:
                print(
                    f"  [HASH  {idx}/{len(chroms)}] {chrom_key} already sharded; "
                    f"computing SHA-256 ({size_bytes / (1024**2):.1f} MB)..."
                )
                sha256 = _sha256_file(out_gz)

        manifest_shards[chrom_key] = {
            "file": f"bgzip/chr{c}.tsv.gz",
            "index": f"bgzip/chr{c}.tsv.gz.tbi",
            "size_bytes": size_bytes,
            "sha256": sha256,
        }
    return manifest_shards


def _shard_streaming_python(
    source_gz: Path, out_dir: Path, chroms: list[str]
) -> dict[str, dict[str, object]]:
    """Fallback single-pass streaming splitter in pure Python (gzip output; indexes with
    `pysam.tabix_index` or `tabix` if available)."""
    wanted = {_norm_chrom(c) for c in chroms}
    bgzip_dir = out_dir / "bgzip"
    bgzip_dir.mkdir(parents=True, exist_ok=True)

    handles: dict[str, gzip.GzipFile] = {}
    header_lines: list[bytes] = []
    try:
        with gzip.open(source_gz, "rb") as src:
            for line in src:
                if line.startswith(b"#"):
                    header_lines.append(line)
                    continue
                chrom_b = line.split(b"\t", 1)[0].decode("ascii", errors="ignore")
                c = _norm_chrom(chrom_b)
                if c not in wanted:
                    continue
                if c not in handles:
                    out_gz = bgzip_dir / f"chr{c}.tsv.gz"
                    fh = gzip.open(out_gz, "wb")
                    for hline in header_lines:
                        fh.write(hline)
                    handles[c] = fh
                handles[c].write(line)
    finally:
        for fh in handles.values():
            fh.close()

    manifest_shards: dict[str, dict[str, object]] = {}
    for raw_c in chroms:
        c = _norm_chrom(raw_c)
        out_gz = bgzip_dir / f"chr{c}.tsv.gz"
        if not out_gz.is_file():
            continue
        index_rel: str | None = None
        if shutil.which("bgzip") and shutil.which("tabix"):
            # Re-compress as BGZF and build tabix index
            tmp_bgz = bgzip_dir / f"chr{c}.tsv.bgz"
            with gzip.open(out_gz, "rb") as r_f, tmp_bgz.open("wb") as w_f:
                p = subprocess.Popen(["bgzip", "-c"], stdin=subprocess.PIPE, stdout=w_f)
                assert p.stdin is not None
                shutil.copyfileobj(r_f, p.stdin)
                p.stdin.close()
                if p.wait() != 0:
                    raise RuntimeError(f"bgzip failed on chr{c}")
            tmp_bgz.replace(out_gz)
            subprocess.run(["tabix", "-s", "1", "-b", "2", "-e", "2", str(out_gz)], check=True)
            index_rel = f"bgzip/chr{c}.tsv.gz.tbi"
        manifest_shards[f"chr{c}"] = {
            "file": f"bgzip/chr{c}.tsv.gz",
            "index": index_rel,
            "size_bytes": out_gz.stat().st_size,
            "sha256": _sha256_file(out_gz),
        }
    return manifest_shards


def write_dataset_metadata(
    out_dir: Path,
    shards: dict[str, dict[str, object]],
    source_url: str,
    build: str = "GRCh38",
    cadd_version: str = "v1.7",
) -> Path:
    manifest = {
        "schema_version": 1,
        "cadd_version": cadd_version,
        "genome_build": build,
        "source_url": source_url,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "shards": shards,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme_path = out_dir / "README.md"
    if not readme_path.is_file():
        readme_path.write_text(README_TEMPLATE, encoding="utf-8")
    return manifest_path


def upload_to_hf(
    folder_path: Path,
    repo_id: str,
    *,
    private: bool = True,
    token: str | None = None,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=_load_hf_token(token))
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    # `upload_large_folder` is resumable and commits in batches, which is what a
    # tens-of-GB CADD tree needs -- but it does not exist in huggingface_hub 2.x,
    # and this project declares `huggingface-hub>=0.24` with no upper bound, so on
    # a current install the attribute access alone raised AttributeError.
    upload_large = getattr(api, "upload_large_folder", None)
    if callable(upload_large):
        upload_large(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(folder_path),
        )
    else:
        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(folder_path),
        )
    print(f"  [OK] Uploaded CADD dataset to https://huggingface.co/datasets/{repo_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "MULBIO_CADD_CACHE_DIR",
                str(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "mulbio" / "cadd"),
            )
        ).expanduser(),
        help="Working directory for raw CADD download and sharded output (default: ~/.cache/mulbio/cadd).",
    )
    parser.add_argument("--source-tsv-gz", type=Path, default=None, help="Existing local whole_genome_SNVs.tsv.gz (skips download).")
    parser.add_argument("--source-url", type=str, default=DEFAULT_CADD_URL, help="Upstream CADD whole_genome_SNVs.tsv.gz URL.")
    parser.add_argument("--repo-id", type=str, default="mulbio/cadd-grch38-v1.7", help="Target HF dataset repo ID.")
    parser.add_argument("--chroms", nargs="+", default=list(DEFAULT_CHROMS), help="Chromosomes to shard (default: 1..22 X Y).")
    parser.add_argument("--public", action="store_true", help="Create/upload as a public dataset (default: private).")
    parser.add_argument("--skip-upload", action="store_true", help="Only download and shard locally; do not push to HF.")
    parser.add_argument("--token", type=str, default=None, help="Optional HF token (defaults to env or ~/.config/mulbio/secrets.env).")
    args = parser.parse_args(argv)

    raw_dir = args.work_dir / "raw"
    stage_dir = args.work_dir / "hf_stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    if args.source_tsv_gz is not None:
        source_gz = args.source_tsv_gz
        if not source_gz.is_file():
            sys.exit(f"Error: --source-tsv-gz not found: {source_gz}")
    else:
        source_gz = raw_dir / "whole_genome_SNVs.tsv.gz"
        _download_file(args.source_url, source_gz)
        _download_file(args.source_url + ".tbi", raw_dir / "whole_genome_SNVs.tsv.gz.tbi")

    tbi_path = Path(str(source_gz) + ".tbi")
    if tbi_path.is_file() and shutil.which("tabix") and shutil.which("bgzip"):
        shards = _shard_via_tabix(source_gz, stage_dir, args.chroms)
    else:
        shards = _shard_streaming_python(source_gz, stage_dir, args.chroms)

    write_dataset_metadata(stage_dir, shards, source_url=args.source_url)
    print(f"  [OK] Prepared {len(shards)} chromosome shard(s) in {stage_dir}")

    if not args.skip_upload:
        upload_to_hf(stage_dir, args.repo_id, private=not args.public, token=args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
