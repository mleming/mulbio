"""
Downloads 1000 Genomes 30x High-Coverage GRCh38 phased panel VCFs (+ .tbi)
into data/raw/1000_genomes/data/vcf_all/ with rclone Drive backup/cache support,
0-KB file auditing, and a 25 GB minimum free disk space guardrail.

Usage (on GCP VM):
    python data/raw/1000_genomes/data/download.py
    python data/raw/1000_genomes/data/download.py --chroms chr21 chr22 --no-drive
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RAW_DATA_DIR = Path(__file__).resolve().parent
VCF_ALL_DIR = RAW_DATA_DIR / "vcf_all"

RCLONE_REMOTE = os.environ.get(
    "MULBIO_RCLONE_REMOTE",
    "gdrive:colab_files/science_datasets/genetic_data/1000_genomes",
)
CACHE_DIR = Path(
    os.environ.get("MULBIO_CACHE_DIR", str(RAW_DATA_DIR / "_drive_cache"))
)

BASE_URL = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV"
)
ALL_CHROMOSOMES = [f"chr{i}" for i in range(1, 23)] + ["chrX"]

MIN_VCF_BYTES = 1024
MIN_TBI_BYTES = 64
MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

RCLONE_FLAGS = (
    "--drive-chunk-size 128M --transfers 4 --checkers 8 --tpslimit 8 "
    "--retries 2 --low-level-retries 3 --retries-sleep 5s "
    "--stats 30s --stats-one-line --log-level NOTICE"
)


class DiskSpaceError(RuntimeError):
    """Raised when free disk space drops below MIN_LOCAL_FREE_GB."""


def min_valid_size(filename: str) -> int:
    return MIN_TBI_BYTES if filename.endswith(".tbi") else MIN_VCF_BYTES


def panel_filename(chrom: str) -> str:
    if chrom == "chrX":
        return "1kGP_high_coverage_Illumina.chrX.filtered.SNV_INDEL_SV_phased_panel.v2.vcf.gz"
    return f"1kGP_high_coverage_Illumina.{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"


def ensure_local_space(extra_bytes: int = 0, context: str = "") -> None:
    VCF_ALL_DIR.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(VCF_ALL_DIR).free / (1024**3)
    needed_gb = (extra_bytes / (1024**3)) + MIN_LOCAL_FREE_GB
    if free_gb < needed_gb:
        prefix = f"[{context}] " if context else ""
        raise DiskSpaceError(
            f"{prefix}Stopping to protect disk '{VCF_ALL_DIR}': "
            f"{free_gb:.2f} GB free < {needed_gb:.2f} GB required (incl. {MIN_LOCAL_FREE_GB:.1f} GB buffer)."
        )


def list_drive_vcfs(use_drive: bool) -> dict[str, int]:
    if not use_drive:
        return {}
    target = f"{RCLONE_REMOTE.rstrip('/')}/vcf_all"
    try:
        res = subprocess.run(
            ["rclone", "lsjson", "--files-only", "--tpslimit", "8", target],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode == 0:
            return {item["Name"]: int(item.get("Size", 0)) for item in json.loads(res.stdout)}
    except Exception as exc:
        print(f"[DRIVE WARNING] Could not query {target} ({exc}); falling back to EBI FTP.")
    return {}


def pull_from_drive(filename: str, dst: Path) -> bool:
    src = f"{RCLONE_REMOTE.rstrip('/')}/vcf_all/{filename}"
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    ensure_local_space(context=f"pull {filename}")
    res = subprocess.run(f'rclone copyto "{src}" "{tmp}" {RCLONE_FLAGS}', shell=True)
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size >= min_valid_size(filename):
        tmp.replace(dst)
        return True
    tmp.unlink(missing_ok=True)
    return False


def push_to_drive(src: Path, use_drive: bool) -> None:
    if not use_drive:
        return
    dst = f"{RCLONE_REMOTE.rstrip('/')}/vcf_all/{src.name}"
    res = subprocess.run(f'rclone copyto "{src}" "{dst}" {RCLONE_FLAGS}', shell=True)
    if res.returncode != 0:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[DRIVE WARNING] Could not back up {src.name} to Drive; continuing with local copy.")


def download_ftp(url: str, dst: Path) -> None:
    part = dst.with_suffix(dst.suffix + ".part")
    ensure_local_space(context=f"wget {dst.name}")
    print(f"[DOWNLOADING FTP] {dst.name}")
    subprocess.run(f'wget -c -q --show-progress "{url}" -O "{part}"', shell=True, check=True)
    if not part.is_file() or part.stat().st_size < min_valid_size(dst.name):
        raise RuntimeError(f"Downloaded file {part} is empty or truncated!")
    part.replace(dst)


def extract_sample_ids() -> None:
    samples_txt = RAW_DATA_DIR / "sample_ids.txt"
    if samples_txt.is_file() and samples_txt.stat().st_size > 0:
        return
    # Use any already-downloaded panel VCF to dump the 3,202 sample IDs
    candidates = sorted(VCF_ALL_DIR.glob("*.vcf.gz"))
    if not candidates or shutil.which("bcftools") is None:
        return
    subprocess.run(f'bcftools query -l "{candidates[0]}" > "{samples_txt}"', shell=True, check=True)
    print(f"[INFO] Wrote sample manifest: {samples_txt}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download 1000 Genomes 30x GRCh38 panel VCFs.")
    parser.add_argument("--chroms", nargs="*", default=ALL_CHROMOSOMES, help="Subset of chromosomes.")
    parser.add_argument("--no-drive", action="store_true", help="Skip rclone Google Drive sync.")
    args = parser.parse_args()

    use_drive = (not args.no_drive) and (shutil.which("rclone") is not None)
    VCF_ALL_DIR.mkdir(parents=True, exist_ok=True)
    ensure_local_space(context="startup")

    drive_files = list_drive_vcfs(use_drive)

    for chrom in args.chroms:
        for fname in (panel_filename(chrom), panel_filename(chrom) + ".tbi"):
            local_f = VCF_ALL_DIR / fname
            min_sz = min_valid_size(fname)
            if local_f.is_file():
                if local_f.stat().st_size >= min_sz:
                    continue
                print(f"[PURGING 0-KB/TRUNCATED FILE] {local_f}")
                local_f.unlink()

            if use_drive and drive_files.get(fname, 0) >= min_sz:
                print(f"[PULLING FROM DRIVE] {fname}")
                if pull_from_drive(fname, local_f):
                    continue

            download_ftp(f"{BASE_URL}/{fname}", local_f)
            push_to_drive(local_f, use_drive=use_drive)

    extract_sample_ids()
    print(f"[DONE] Raw panel VCFs ready in {VCF_ALL_DIR}")


if __name__ == "__main__":
    try:
        main()
    except DiskSpaceError as err:
        print(f"\n[DISK SPACE GUARDRAIL]\n{err}", file=sys.stderr)
        sys.exit(2)
