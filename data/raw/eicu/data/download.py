"""
Downloads the eICU Collaborative Research Database (v2.0, or open eicu-crd-demo v2.0.1
with --demo) from PhysioNet into data/raw/eicu/data/.

Usage:
    python data/raw/eicu/data/download.py --demo
    PHYSIONET_USERNAME=myuser python data/raw/eicu/data/download.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

RAW_DATA_DIR = Path(__file__).resolve().parent
MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download eICU-CRD or eICU Demo from PhysioNet.")
    parser.add_argument("--demo", action="store_true", help="Download open eicu-crd-demo (no PhysioNet login).")
    parser.add_argument("--version", type=str, default=None, help="Dataset version (default: 2.0 or 2.0.1 for demo).")
    parser.add_argument("--user", type=str, default=os.environ.get("PHYSIONET_USERNAME"), help="PhysioNet username.")
    args = parser.parse_args()

    free_gb = shutil.disk_usage(RAW_DATA_DIR).free / (1024**3)
    if free_gb < MIN_LOCAL_FREE_GB:
        sys.exit(f"[DISK GUARDRAIL] {free_gb:.2f} GB free < {MIN_LOCAL_FREE_GB:.1f} GB required.")

    if args.demo:
        ver = args.version or "2.0.1"
        url = f"https://physionet.org/files/eicu-crd-demo/{ver}/"
        cmd = [
            "wget", "-r", "-N", "-c", "-np", "-nH", "--cut-dirs=3",
            "-R", "index.html*", "-P", str(RAW_DATA_DIR), url,
        ]
    else:
        ver = args.version or "2.0"
        if not args.user:
            raise SystemExit("Error: Set PHYSIONET_USERNAME or pass --demo for open demo data.")
        url = f"https://physionet.org/files/eicu-crd/{ver}/"
        cmd = [
            "wget", "-r", "-N", "-c", "-np", "-nH", "--cut-dirs=3",
            "-R", "index.html*", f"--user={args.user}",
        ]
        pw = os.environ.get("PHYSIONET_PASSWORD")
        cmd.append(f"--password={pw}" if pw else "--ask-password")
        cmd.extend(["-P", str(RAW_DATA_DIR), url])

    print(f"[eICU DOWNLOAD] Fetching {url} -> {RAW_DATA_DIR}")
    subprocess.run(cmd, check=True)
    print(f"[DONE] eICU raw tables saved in {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
