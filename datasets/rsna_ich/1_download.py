#!/usr/bin/env python3
"""Stage 1 ETL: Download RSNA Intracranial Hemorrhage Detection data from Kaggle.

Downloads the competition archive (`rsna-intracranial-hemorrhage-detection`) into
`datasets/rsna_ich/1_raw/` with disk-space preflight guardrails and bounded local
extraction defaults so you do not accidentally unpack ~400+ GB of DICOMs.

Credentials:
    - Standard Kaggle config: `~/.kaggle/kaggle.json` (`chmod 600`)
    - Environment variables: `KAGGLE_USERNAME` and `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`)
    - MulBio secrets file: `~/.config/mulbio/secrets.env` (`chmod 600`)

Usage:
    python3 datasets/rsna_ich/1_download.py --labels-only
    python3 datasets/rsna_ich/1_download.py --max-dicoms 5000
    python3 datasets/rsna_ich/1_download.py --full-extract
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

COMPETITION_SLUG = "rsna-intracranial-hemorrhage-detection"
DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = DATASET_DIR / "1_raw"

LABEL_FILES: tuple[str, ...] = (
    "stage_2_train.csv",
    "stage_2_sample_submission.csv",
)
ARCHIVE_NAME = f"{COMPETITION_SLUG}.zip"

# Conservative disk guardrails (GB)
FULL_ZIP_ESTIMATED_GB = 190.0
FULL_EXTRACT_ESTIMATED_GB = 450.0
DEFAULT_MAX_DICOMS = 2000


def _load_secrets_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip("\"'")
    return out


def _resolve_kaggle_env() -> dict[str, str]:
    """Build subprocess env with Kaggle credentials from env, secrets.env, or ~/.kaggle/kaggle.json."""
    env = os.environ.copy()
    secrets = _load_secrets_env(Path.home() / ".config" / "mulbio" / "secrets.env")
    for key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        if not env.get(key) and secrets.get(key):
            env[key] = secrets[key]

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_creds = (
        kaggle_json.is_file()
        or bool(env.get("KAGGLE_API_TOKEN"))
        or (bool(env.get("KAGGLE_USERNAME")) and bool(env.get("KAGGLE_KEY")))
    )
    if not has_creds:
        sys.exit(
            "Kaggle credentials not found. Place your API token in ~/.kaggle/kaggle.json "
            "(chmod 600) or set KAGGLE_USERNAME and KAGGLE_KEY in ~/.config/mulbio/secrets.env.\n"
            f"Also ensure you accepted the rules at: https://www.kaggle.com/competitions/{COMPETITION_SLUG}/rules"
        )
    return env


def _check_free_space(dest: Path, required_gb: float, label: str, allow_low_disk: bool) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(dest).free / (1024**3)
    if free_gb < required_gb:
        msg = (
            f"[DISK] {label} requires ~{required_gb:.1f} GB free, but only "
            f"{free_gb:.1f} GB is available on {dest}."
        )
        if allow_low_disk:
            print(f"{msg} Continuing because --allow-low-disk was set.")
        else:
            sys.exit(f"{msg} Use --labels-only / --max-dicoms N, or pass --allow-low-disk.")


def _require_kaggle_cli() -> str:
    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        sys.exit(
            "`kaggle` CLI not found in PATH. Install it in your active environment with:\n"
            "  pip install kaggle"
        )
    return kaggle_bin


def _download_labels_only(raw_dir: Path, kaggle_bin: str, env: dict[str, str]) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname in LABEL_FILES:
        dest = raw_dir / fname
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"  [SKIP] Already present: {dest}")
            continue
        print(f"  [DL] Downloading {fname} -> {raw_dir}")
        subprocess.run(
            [
                kaggle_bin,
                "competitions",
                "download",
                "-c",
                COMPETITION_SLUG,
                "-f",
                fname,
                "-p",
                str(raw_dir),
            ],
            env=env,
            check=True,
        )
        zipped = raw_dir / f"{fname}.zip"
        if zipped.is_file():
            with zipfile.ZipFile(zipped) as zf:
                zf.extractall(raw_dir)
            zipped.unlink()


def _download_full_archive(
    raw_dir: Path,
    kaggle_bin: str,
    env: dict[str, str],
    min_free_gb: float,
    allow_low_disk: bool,
) -> Path:
    archive_path = raw_dir / ARCHIVE_NAME
    if archive_path.is_file() and archive_path.stat().st_size > 0:
        print(f"  [SKIP] Competition archive already downloaded: {archive_path}")
        return archive_path

    _check_free_space(
        raw_dir,
        max(min_free_gb, FULL_ZIP_ESTIMATED_GB),
        "RSNA ICH full Kaggle archive (~180 GB)",
        allow_low_disk,
    )
    print(f"  [DL] Downloading {COMPETITION_SLUG} archive -> {raw_dir}")
    subprocess.run(
        [
            kaggle_bin,
            "competitions",
            "download",
            "-c",
            COMPETITION_SLUG,
            "-p",
            str(raw_dir),
        ],
        env=env,
        check=True,
    )
    if not archive_path.is_file():
        sys.exit(f"Expected downloaded archive not found: {archive_path}")
    return archive_path


def _extract_archive(
    archive_path: Path,
    raw_dir: Path,
    *,
    split: str,
    max_dicoms: int | None,
    min_free_gb: float,
    allow_low_disk: bool,
) -> dict[str, int]:
    """Extract CSVs plus a bounded (or full) set of DICOM slices locally."""
    if max_dicoms is None:
        _check_free_space(
            raw_dir,
            max(min_free_gb, FULL_EXTRACT_ESTIMATED_GB),
            "Full RSNA ICH DICOM extraction (~450 GB)",
            allow_low_disk,
        )
    else:
        est_gb = max(min_free_gb, max_dicoms * 0.0006 + 2.0)
        _check_free_space(raw_dir, est_gb, f"Bounded extraction ({max_dicoms:,} DICOMs)", allow_low_disk)

    extracted_csvs = 0
    extracted_dcms = 0
    skipped_dcms = 0

    with zipfile.ZipFile(archive_path) as zf:
        infos = zf.infolist()
        for info in infos:
            if info.is_dir():
                continue
            name = info.filename
            out_path = raw_dir / name

            # Always extract label CSVs
            if name.endswith(".csv"):
                if not (out_path.is_file() and out_path.stat().st_size == info.file_size):
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, out_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                extracted_csvs += 1
                continue

            if not name.lower().endswith(".dcm"):
                continue

            is_train = "stage_2_train" in name
            is_test = "stage_2_test" in name
            if split == "train" and not is_train:
                continue
            if split == "test" and not is_test:
                continue

            if max_dicoms is not None and (extracted_dcms + skipped_dcms) >= max_dicoms:
                continue

            if out_path.is_file() and out_path.stat().st_size == info.file_size:
                skipped_dcms += 1
                continue

            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted_dcms += 1
            if extracted_dcms % 1000 == 0:
                print(f"  [EXTRACT] Extracted {extracted_dcms:,} DICOM slice(s)...")

    print(
        f"  [OK] Extraction complete: {extracted_csvs} CSV(s), "
        f"{extracted_dcms:,} new DICOM(s), {skipped_dcms:,} existing DICOM(s)."
    )
    return {
        "csvs": extracted_csvs,
        "dicoms_extracted": extracted_dcms,
        "dicoms_skipped": skipped_dcms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Destination directory for raw files (default: {DEFAULT_RAW_DIR}).",
    )
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="Download only stage_2_train.csv and stage_2_sample_submission.csv.",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Skip Kaggle download and extract from an existing local competition .zip in --raw-dir.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "test", "all"),
        default="train",
        help="Which DICOM split to extract from the archive (default: train).",
    )
    parser.add_argument(
        "--max-dicoms",
        type=int,
        default=DEFAULT_MAX_DICOMS,
        help=f"Cap extracted DICOM slices to protect disk space (default: {DEFAULT_MAX_DICOMS}; ignored with --full-extract).",
    )
    parser.add_argument(
        "--full-extract",
        action="store_true",
        help="Extract all DICOM slices from the archive (~450 GB free disk required).",
    )
    parser.add_argument(
        "--remove-zip-after-extract",
        action="store_true",
        help="Delete the downloaded .zip archive after successful extraction to reclaim ~180 GB.",
    )
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument(
        "--allow-low-disk",
        action="store_true",
        help="Bypass free-disk preflight checks.",
    )
    args = parser.parse_args(argv)

    raw_dir = args.raw_dir.expanduser().resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, object] = {
        "competition": COMPETITION_SLUG,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }

    if args.labels_only:
        env = _resolve_kaggle_env()
        kaggle_bin = _require_kaggle_cli()
        _download_labels_only(raw_dir, kaggle_bin, env)
        stats["mode"] = "labels_only"
    else:
        if args.extract_only:
            archive_path = raw_dir / ARCHIVE_NAME
            if not archive_path.is_file():
                sys.exit(f"--extract-only set, but archive not found: {archive_path}")
        else:
            env = _resolve_kaggle_env()
            kaggle_bin = _require_kaggle_cli()
            archive_path = _download_full_archive(
                raw_dir, kaggle_bin, env, args.min_free_gb, args.allow_low_disk
            )

        max_dicoms = None if args.full_extract else max(0, args.max_dicoms)
        ext_stats = _extract_archive(
            archive_path,
            raw_dir,
            split=args.split,
            max_dicoms=max_dicoms,
            min_free_gb=args.min_free_gb,
            allow_low_disk=args.allow_low_disk,
        )
        stats["mode"] = "full_extract" if args.full_extract else "bounded_extract"
        stats["split"] = args.split
        stats["extraction"] = ext_stats

        if args.remove_zip_after_extract and args.full_extract:
            print(f"  [CLEAN] Removing {archive_path}")
            archive_path.unlink(missing_ok=True)

    manifest_path = raw_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"  [OK] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
