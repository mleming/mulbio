"""
Downloads MIMIC-IV (credentialed v3.1, or open mimic-iv-demo v2.2 with --demo)
from PhysioNet into data/raw/mimic_iv/data/ with a 25 GB free disk space guardrail.

Credentials (for full MIMIC-IV):
    export PHYSIONET_USERNAME="your_physionet_user"
    export PHYSIONET_PASSWORD="your_physionet_password"   # or use --ask-password

Usage:
    python data/raw/mimic_iv/data/download.py --demo
    python data/raw/mimic_iv/data/download.py --version 3.1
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


def ensure_local_space() -> None:
    free_gb = shutil.disk_usage(RAW_DATA_DIR).free / (1024**3)
    if free_gb < MIN_LOCAL_FREE_GB:
        print(
            f"[DISK GUARDRAIL] Only {free_gb:.2f} GB free in {RAW_DATA_DIR} "
            f"(minimum {MIN_LOCAL_FREE_GB:.1f} GB required).",
            file=sys.stderr,
        )
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MIMIC-IV or MIMIC-IV Demo from PhysioNet.")
    parser.add_argument("--demo", action="store_true", help="Download open 100-patient mimic-iv-demo (no DUA login).")
    parser.add_argument("--version", type=str, default=None, help="PhysioNet release version (default: 3.1 or 2.2 for demo).")
    parser.add_argument("--user", type=str, default=os.environ.get("PHYSIONET_USERNAME"), help="PhysioNet username.")
    args = parser.parse_args()

    ensure_local_space()

    if args.demo:
        ver = args.version or "2.2"
        url = f"https://physionet.org/files/mimic-iv-demo/{ver}/"
        cmd = [
            "wget", "-r", "-N", "-c", "-np", "-nH", "--cut-dirs=3",
            "-R", "index.html*", "-P", str(RAW_DATA_DIR), url,
        ]
    else:
        ver = args.version or "3.1"
        if not args.user:
            raise SystemExit(
                "Error: Full MIMIC-IV requires PhysioNet credentials. "
                "Set PHYSIONET_USERNAME (and PHYSIONET_PASSWORD) or run with --demo."
            )
        url = f"https://physionet.org/files/mimiciv/{ver}/"
        cmd = [
            "wget", "-r", "-N", "-c", "-np", "-nH", "--cut-dirs=3",
            "-R", "index.html*", f"--user={args.user}",
        ]
        pw = os.environ.get("PHYSIONET_PASSWORD")
        cmd.append(f"--password={pw}" if pw else "--ask-password")
        cmd.extend(["-P", str(RAW_DATA_DIR), url])

    print(f"[MIMIC-IV DOWNLOAD] Fetching {url} -> {RAW_DATA_DIR}")
    subprocess.run(cmd, check=True)
    print(f"[DONE] MIMIC-IV raw tables available under {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
