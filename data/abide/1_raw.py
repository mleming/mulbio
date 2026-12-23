"""
Downloads open-access ABIDE neuroimaging derivatives and phenotypic metadata directly
from the public FCP-INDI AWS S3 bucket (`s3://fcp-indi/data/Projects/ABIDE_Initiative`)
into data/raw/abide/data/ without requiring AWS credentials.

Usage:
    python data/raw/abide/data/download.py --max-subjects 25
    python data/raw/abide/data/download.py --derivative anat_thickness --max-subjects 100
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

RAW_DATA_DIR = Path(__file__).resolve().parent
MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

PHENO_URL = (
    "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/"
    "Phenotypic_V1_0b_preprocessed1.csv"
)
S3_OUTPUTS_BASE = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs"

DERIVATIVE_URLS = {
    "anat_thickness": f"{S3_OUTPUTS_BASE}/ants/anat_thickness/{{file_id}}_anat_thickness.nii.gz",
    "reho": f"{S3_OUTPUTS_BASE}/cpac/filt_global/reho/{{file_id}}_reho.nii.gz",
    "falff": f"{S3_OUTPUTS_BASE}/cpac/filt_global/falff/{{file_id}}_falff.nii.gz",
}


def ensure_local_space() -> None:
    free_gb = shutil.disk_usage(RAW_DATA_DIR).free / (1024**3)
    if free_gb < MIN_LOCAL_FREE_GB:
        sys.exit(f"[DISK GUARDRAIL] {free_gb:.2f} GB free < {MIN_LOCAL_FREE_GB:.1f} GB required.")


def fetch_url(url: str, dst: Path) -> bool:
    if dst.is_file() and dst.stat().st_size > 1024:
        return True
    ensure_local_space()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, str(tmp))
        if tmp.stat().st_size < 1024:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(dst)
        return True
    except urllib.error.HTTPError as err:
        tmp.unlink(missing_ok=True)
        if err.code != 404:
            print(f"[WARN] HTTP {err.code} for {url}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ABIDE 3D brain volumes from public FCP-INDI S3.")
    parser.add_argument(
        "--derivative",
        choices=list(DERIVATIVE_URLS.keys()),
        default="anat_thickness",
        help="3D volumetric derivative to download from FCP-INDI S3.",
    )
    parser.add_argument("--max-subjects", type=int, default=25, help="Max subjects to download (0 = all ~1,112).")
    args = parser.parse_args()

    pheno_csv = RAW_DATA_DIR / "Phenotypic_V1_0b_preprocessed1.csv"
    print(f"[ABIDE] Downloading phenotypic summary -> {pheno_csv}")
    if not fetch_url(PHENO_URL, pheno_csv):
        raise RuntimeError(f"Could not download ABIDE phenotypic CSV from {PHENO_URL}")

    url_template = DERIVATIVE_URLS[args.derivative]
    downloaded = 0

    with pheno_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            file_id = row.get("FILE_ID", "").strip()
            if not file_id or file_id == "no_filename":
                continue
            dst = RAW_DATA_DIR / "volumes" / file_id / f"{file_id}_{args.derivative}.nii.gz"
            if fetch_url(url_template.format(file_id=file_id), dst):
                downloaded += 1
                print(f"  -> [{downloaded}] {file_id}")
                if 0 < args.max_subjects <= downloaded:
                    break

    print(f"[DONE] Downloaded {downloaded} ABIDE volumes into {RAW_DATA_DIR / 'volumes'}")


if __name__ == "__main__":
    main()
