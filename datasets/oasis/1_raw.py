"""
Downloads OASIS neuroimaging sessions into data/raw/oasis/data/.
Supports two modes:
  1. OASIS-3 NITRC-IR / XNAT REST session download (requires free NITRC/OASIS DUA account:
     set NITRC_USERNAME and NITRC_PASSWORD, plus a CSV/TXT list of experiment IDs such as
     OAS30001_MR_d0129).
  2. Open-access OASIS-1 cross-sectional disc archives (--oasis1-disc 1) for immediate
     no-login pipeline testing.

Usage:
    NITRC_USERNAME=myuser NITRC_PASSWORD=mypw python data/raw/oasis/data/download.py --sessions OAS30001_MR_d0129
    python data/raw/oasis/data/download.py --oasis1-disc 1
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

RAW_DATA_DIR = Path(__file__).resolve().parent
MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
XNAT_HOST = os.environ.get("OASIS_XNAT_HOST", "https://www.nitrc.org/ir")


def ensure_local_space() -> None:
    free_gb = shutil.disk_usage(RAW_DATA_DIR).free / (1024**3)
    if free_gb < MIN_LOCAL_FREE_GB:
        sys.exit(f"[DISK GUARDRAIL] {free_gb:.2f} GB free < {MIN_LOCAL_FREE_GB:.1f} GB required.")


def download_oasis3_sessions(sessions: list[str], scan_type: str, user: str, password: str) -> None:
    # Obtain single XNAT JSESSIONID cookie so we don't hit login rate limits
    res = subprocess.run(
        ["curl", "-s", "-f", "-u", f"{user}:{password}", f"{XNAT_HOST}/data/JSESSION"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(
            f"Failed to authenticate against {XNAT_HOST}. Verify NITRC_USERNAME/NITRC_PASSWORD and OASIS-3 DUA."
        )
    jsession = res.stdout.strip()

    for exp_id in sessions:
        ensure_local_space()
        subj_id = exp_id.split("_")[0]
        out_dir = RAW_DATA_DIR / subj_id / exp_id
        if any(out_dir.rglob("*.nii*")):
            print(f"[SKIP] {exp_id} already extracted.")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_dst = RAW_DATA_DIR / f"{exp_id}.zip"
        url = f"{XNAT_HOST}/data/archive/projects/OASIS3/subjects/{subj_id}/experiments/{exp_id}/scans/{scan_type}/files?format=zip"
        print(f"[OASIS-3 DOWNLOAD] {exp_id} ({scan_type}) -> {out_dir}")
        subprocess.run(
            ["curl", "-f", "-L", "--cookie", f"JSESSIONID={jsession}", "-o", str(zip_dst), url],
            check=True,
        )
        with zipfile.ZipFile(zip_dst, "r") as zf:
            zf.extractall(out_dir)
        zip_dst.unlink(missing_ok=True)


def download_oasis1_open_disc(disc_num: int) -> None:
    ensure_local_space()
    tar_name = f"oasis_cross-sectional_disc{disc_num}.tar.gz"
    url = f"https://download.nrg.wustl.edu/data/{tar_name}"
    dst = RAW_DATA_DIR / tar_name
    print(f"[OASIS-1 OPEN DOWNLOAD] {url}")
    subprocess.run(["wget", "-c", "--show-progress", "-O", str(dst), url], check=True)
    subprocess.run(["tar", "-xzf", str(dst), "-C", str(RAW_DATA_DIR)], check=True)
    dst.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OASIS MRI scans.")
    parser.add_argument("--sessions", nargs="*", default=[], help="OASIS-3 experiment IDs (e.g., OAS30001_MR_d0129).")
    parser.add_argument("--sessions-file", type=Path, default=None, help="Text/CSV file with one experiment ID per line.")
    parser.add_argument("--scan-type", type=str, default="T1w", help="XNAT scan type filter (default: T1w).")
    parser.add_argument("--oasis1-disc", type=int, choices=range(1, 13), default=None, help="Open OASIS-1 disc (1-12).")
    args = parser.parse_args()

    if args.oasis1_disc is not None:
        download_oasis1_open_disc(args.oasis1_disc)
        return

    sessions = list(args.sessions)
    if args.sessions_file and args.sessions_file.is_file():
        for line in args.sessions_file.read_text().splitlines():
            tok = line.strip().split(",")[0].strip()
            if tok and not tok.lower().startswith("experiment"):
                sessions.append(tok)

    if not sessions:
        raise SystemExit("Pass --sessions OAS30001_MR_d0129 (or --sessions-file) for OASIS-3, or --oasis1-disc 1.")

    user = os.environ.get("NITRC_USERNAME")
    pw = os.environ.get("NITRC_PASSWORD")
    if not user or not pw:
        raise SystemExit("Set NITRC_USERNAME and NITRC_PASSWORD environment variables for OASIS-3 NITRC-IR.")

    download_oasis3_sessions(sessions, args.scan_type, user, pw)
    print(f"[DONE] OASIS scans saved in {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
