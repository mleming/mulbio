#!/usr/bin/env python3
"""
sync_drive_subset.py
Copies a capped number of files (and/or capped total GB) from Google Drive directly
into their matching raw or preprocessed locations inside a local `mulbio` clone on a VM,
using `rclone lsjson` and `rclone copyto` (no FUSE mount required).

Features:
  - Enforces `--max-files` (per dataset/rule) and `--max-gb` (total transfer cap)
  - Skips 0-KB / truncated files on Google Drive automatically
  - Unpacks `<subject_id>_whole_genome.zarr.tar` directly into
    `data/preprocessed/gen/1000_genomes/<subject_id>/whole_genome.zarr`
  - Halts cleanly if VM free disk space would drop below `--min-free-gb` (default 25 GB)
  - Supports `--dry-run` to preview exact source -> destination mappings before downloading

Usage examples (from ~/mulbio on your GCP VM):
    python3 sync_drive_subset.py --dry-run
    python3 sync_drive_subset.py --datasets 1000_genomes_zarr --max-files 5
    python3 sync_drive_subset.py --datasets 1000_genomes_panels --max-files 4
    python3 sync_drive_subset.py --datasets mimic_iv oasis abide --max-files 10 --max-gb 30
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MULBIO_ROOT = Path(__file__).resolve().parent
DEFAULT_DRIVE_BASE = os.environ.get("MULBIO_DRIVE_BASE", "gdrive:colab_files/science_datasets")


class DiskSpaceError(RuntimeError):
    """Raised when VM free disk space drops below the configured safety buffer."""


@dataclass(frozen=True)
class SyncRoute:
    """Maps a Google Drive directory to its target location in the `mulbio` repo."""

    key: str
    remote_rel_dir: str
    local_rel_dir: str
    mode: str = "raw_mirror"  # "raw_mirror" | "zarr_tar_unpack" | "companion_tbi"
    modality: str = ""
    dataset_name: str = ""
    min_bytes: int = 1024
    description: str = ""


# Edit `remote_rel_dir` values below if your Google Drive folder names differ
ROUTES: dict[str, SyncRoute] = {
    "1000_genomes_zarr": SyncRoute(
        key="1000_genomes_zarr",
        remote_rel_dir="genetic_data/1000_genomes/zarr",
        local_rel_dir="datasets/preprocessed/gen/1000_genomes",
        mode="zarr_tar_unpack",
        modality="gen",
        dataset_name="1000_genomes",
        min_bytes=1024,
        description="Preprocessed 1000G .zarr.tar archives -> data/preprocessed/gen/1000_genomes/<sid>/whole_genome.zarr",
    ),
    "1000_genomes_panels": SyncRoute(
        key="1000_genomes_panels",
        remote_rel_dir="genetic_data/1000_genomes/vcf_all",
        local_rel_dir="datasets/raw/1000_genomes/data/vcf_all",
        mode="companion_tbi",
        min_bytes=1024,
        description="Multi-sample 1000G chromosome panel VCFs (+ .tbi) -> data/raw/1000_genomes/data/vcf_all/",
    ),
    "1000_genomes_subjects": SyncRoute(
        key="1000_genomes_subjects",
        remote_rel_dir="genetic_data/1000_genomes/per_subject",
        local_rel_dir="datasets/raw/1000_genomes/data/_scratch_per_subject",
        mode="companion_tbi",
        min_bytes=1024,
        description="Per-subject 1000G VCFs (+ .tbi) -> data/raw/1000_genomes/data/_scratch_per_subject/",
    ),
    "mimic_iv": SyncRoute(
        key="mimic_iv",
        remote_rel_dir="ehr_data/mimic_iv",
        local_rel_dir="datasets/raw/mimic_iv/data",
        mode="raw_mirror",
        min_bytes=64,
        description="Raw MIMIC-IV tables -> data/raw/mimic_iv/data/",
    ),
    "eicu": SyncRoute(
        key="eicu",
        remote_rel_dir="ehr_data/eicu",
        local_rel_dir="datasets/raw/eicu/data",
        mode="raw_mirror",
        min_bytes=64,
        description="Raw eICU tables -> data/raw/eicu/data/",
    ),
    "oasis": SyncRoute(
        key="oasis",
        remote_rel_dir="imaging_data/oasis",
        local_rel_dir="datasets/raw/oasis/data",
        mode="raw_mirror",
        min_bytes=1024,
        description="Raw OASIS MRI scans -> data/raw/oasis/data/",
    ),
    "abide": SyncRoute(
        key="abide",
        remote_rel_dir="imaging_data/abide",
        local_rel_dir="datasets/raw/abide/data",
        mode="raw_mirror",
        min_bytes=1024,
        description="Raw ABIDE MRI volumes -> data/raw/abide/data/",
    ),
    "adni": SyncRoute(
        key="adni",
        remote_rel_dir="imaging_data/adni",
        local_rel_dir="datasets/raw/adni/data",
        mode="raw_mirror",
        min_bytes=1024,
        description="Raw ADNI archives/DICOMs -> data/raw/adni/data/",
    ),
}

ZARR_TAR_RE = re.compile(r"^(?P<sid>[A-Za-z0-9_-]+)_whole_genome\.zarr\.tar$")


def ensure_local_space(target_dir: Path, extra_bytes: int, min_free_gb: float) -> None:
    """Verify `target_dir` keeps at least `min_free_gb` free after writing `extra_bytes`."""
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_bytes = shutil.disk_usage(probe).free
    free_gb = free_bytes / (1024**3)
    needed_gb = (extra_bytes / (1024**3)) + min_free_gb
    if free_gb < needed_gb:
        raise DiskSpaceError(
            f"Disk guardrail triggered on '{probe}': {free_gb:.2f} GB free, "
            f"need {needed_gb:.2f} GB (including {min_free_gb:.1f} GB safety buffer)."
        )


def list_remote_objects(remote_dir: str, recursive: bool, tpslimit: int) -> list[dict]:
    """List files in `remote_dir` via `rclone lsjson` without mounting Drive."""
    cmd = [
        "rclone",
        "lsjson",
        "--files-only",
        "--no-mimetype",
        "--tpslimit",
        str(tpslimit),
    ]
    if recursive:
        cmd.append("-R")
    cmd.append(remote_dir)

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "unknown error"
        print(f"  [SKIP ROUTE] Could not list '{remote_dir}': {err}")
        return []
    try:
        items = json.loads(res.stdout)
    except json.JSONDecodeError:
        return []
    return sorted(items, key=lambda x: x.get("Path", x.get("Name", "")))


def rclone_copy_single(remote_src: str, local_dst: Path, tpslimit: int) -> None:
    """Copy a single file from Drive to a `.part` path and atomically rename on completion."""
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = local_dst.with_name(local_dst.name + ".part")
    cmd = [
        "rclone",
        "copyto",
        remote_src,
        str(tmp_dst),
        "--drive-chunk-size",
        "128M",
        "--tpslimit",
        str(tpslimit),
        "--retries",
        "3",
        "--retries-sleep",
        "5s",
        "--stats",
        "20s",
        "--stats-one-line",
        "--log-level",
        "NOTICE",
    ]
    try:
        subprocess.run(cmd, check=True)
        tmp_dst.replace(local_dst)
    except Exception:
        tmp_dst.unlink(missing_ok=True)
        raise


def sync_route(
    route: SyncRoute,
    mulbio_root: Path,
    drive_base: str,
    max_files: int,
    remaining_budget_bytes: float,
    min_free_gb: float,
    tpslimit: int,
    name_filter: re.Pattern[str] | None,
    dry_run: bool,
) -> tuple[int, int]:
    """Sync up to `max_files` for a single `SyncRoute`. Returns `(files_copied, bytes_copied)`."""
    remote_dir = f"{drive_base.rstrip('/')}/{route.remote_rel_dir.strip('/')}"
    local_base = mulbio_root / route.local_rel_dir
    recursive = route.mode == "raw_mirror"

    print(f"\n==> [{route.key}] Scanning {remote_dir}")
    print(f"    Target: {local_base}")
    items = list_remote_objects(remote_dir, recursive=recursive, tpslimit=tpslimit)
    if not items:
        return 0, 0

    by_rel_path = {it.get("Path", it["Name"]): it for it in items}
    copied_count = 0
    copied_bytes = 0

    for it in items:
        if copied_count >= max_files:
            print(f"  [LIMIT REACHED] Copied {copied_count}/{max_files} files for '{route.key}'.")
            break

        rel_path = it.get("Path", it["Name"])
        fname = it["Name"]
        fsize = int(it.get("Size", 0))

        # Ignore temp artifacts, 0-KB stubs, and standalone .tbi files (handled alongside parent VCF)
        if fname.endswith((".tmp", ".part")):
            continue
        if route.mode == "companion_tbi" and fname.endswith(".tbi"):
            continue
        if fsize < route.min_bytes:
            continue
        if name_filter is not None and not name_filter.search(rel_path):
            continue

        # Mode A: Unpack <sid>_whole_genome.zarr.tar -> data/preprocessed/gen/1000_genomes/<sid>/whole_genome.zarr
        if route.mode == "zarr_tar_unpack":
            m = ZARR_TAR_RE.match(fname)
            if not m:
                continue
            sid = m.group("sid")
            subj_dir = local_base / sid
            final_zarr = subj_dir / "whole_genome.zarr"
            if (final_zarr / "calldata" / "GT").exists() and (final_zarr / "variants" / "POS").exists():
                continue

            if copied_bytes + fsize > remaining_budget_bytes:
                print("  [MAX-GB CAP] Stopping before exceeding --max-gb transfer cap.")
                break

            remote_src = f"{remote_dir}/{rel_path}"
            if dry_run:
                print(f"  [DRY-RUN] {remote_src} ({fsize / (1024**2):.1f} MB) -> unpack {final_zarr}")
                copied_count += 1
                copied_bytes += fsize
                continue

            # Require 2x tar size temporarily (tar + unpacked zarr) above safety buffer
            ensure_local_space(local_base, extra_bytes=fsize * 2, min_free_gb=min_free_gb)
            subj_dir.mkdir(parents=True, exist_ok=True)
            tmp_tar = subj_dir / fname
            print(f"  [COPY+UNPACK {copied_count + 1}/{max_files}] {fname} ({fsize / (1024**2):.1f} MB) -> {final_zarr}")
            rclone_copy_single(remote_src, tmp_tar, tpslimit=tpslimit)
            try:
                subprocess.run(["tar", "-xf", str(tmp_tar), "-C", str(subj_dir)], check=True)
                extracted_named = subj_dir / f"{sid}_whole_genome.zarr"
                if extracted_named.exists() and extracted_named != final_zarr:
                    shutil.rmtree(final_zarr, ignore_errors=True)
                    extracted_named.replace(final_zarr)
            finally:
                tmp_tar.unlink(missing_ok=True)

            copied_count += 1
            copied_bytes += fsize
            continue

        # Mode B: VCF with companion .tbi index, or generic raw file mirror
        local_dst = local_base / rel_path
        tbi_rel = f"{rel_path}.tbi" if route.mode == "companion_tbi" else None
        tbi_item = by_rel_path.get(tbi_rel) if tbi_rel else None
        tbi_size = int(tbi_item.get("Size", 0)) if tbi_item else 0

        already_have_main = local_dst.is_file() and local_dst.stat().st_size == fsize
        already_have_tbi = (
            True
            if not tbi_item
            else (Path(str(local_dst) + ".tbi").is_file() and Path(str(local_dst) + ".tbi").stat().st_size == tbi_size)
        )
        if already_have_main and already_have_tbi:
            continue

        bundle_bytes = (0 if already_have_main else fsize) + (0 if already_have_tbi else tbi_size)
        if copied_bytes + bundle_bytes > remaining_budget_bytes:
            print("  [MAX-GB CAP] Stopping before exceeding --max-gb transfer cap.")
            break

        remote_src = f"{remote_dir}/{rel_path}"
        if dry_run:
            tbi_note = " (+ .tbi)" if tbi_item else ""
            print(f"  [DRY-RUN] {remote_src}{tbi_note} ({bundle_bytes / (1024**2):.1f} MB) -> {local_dst}")
            copied_count += 1
            copied_bytes += bundle_bytes
            continue

        ensure_local_space(local_base, extra_bytes=bundle_bytes, min_free_gb=min_free_gb)
        if not already_have_main:
            print(f"  [COPY {copied_count + 1}/{max_files}] {rel_path} ({fsize / (1024**2):.1f} MB) -> {local_dst}")
            rclone_copy_single(remote_src, local_dst, tpslimit=tpslimit)

        if tbi_item and not already_have_tbi and tbi_size >= 64:
            tbi_dst = Path(str(local_dst) + ".tbi")
            rclone_copy_single(f"{remote_dir}/{tbi_rel}", tbi_dst, tpslimit=tpslimit)

        copied_count += 1
        copied_bytes += bundle_bytes

    return copied_count, copied_bytes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Copy a limited subset of files from Google Drive into your VM mulbio clone."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["1000_genomes_zarr"],
        choices=[*ROUTES.keys(), "all"],
        help="Which dataset route(s) to pull from Drive (default: 1000_genomes_zarr).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=5,
        help="Maximum number of primary files/subjects to copy per dataset route (default: 5).",
    )
    parser.add_argument(
        "--max-gb",
        type=float,
        default=50.0,
        help="Maximum total gigabytes to transfer across this run (default: 50.0).",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=25.0,
        help="Stop automatically if VM free disk space would fall below this threshold (default: 25.0).",
    )
    parser.add_argument(
        "--drive-base",
        type=str,
        default=DEFAULT_DRIVE_BASE,
        help=f"Base rclone remote path (default: '{DEFAULT_DRIVE_BASE}').",
    )
    parser.add_argument(
        "--mulbio-root",
        type=Path,
        default=DEFAULT_MULBIO_ROOT,
        help="Path to local mulbio repository root (default: directory containing this script).",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Optional regex filter on filenames/paths (e.g., 'chr2[12]' or 'HG0009').",
    )
    parser.add_argument(
        "--custom-map",
        action="append",
        default=[],
        metavar="REMOTE_SUBDIR:LOCAL_REL_DIR",
        help="Ad-hoc mapping, e.g. --custom-map 'my_folder/oasis:data/raw/oasis/data'",
    )
    parser.add_argument(
        "--tpslimit",
        type=int,
        default=6,
        help="rclone transactions-per-second cap to avoid Drive 403 rate limits (default: 6).",
    )
    parser.add_argument(
        "--list-routes",
        action="store_true",
        help="Print configured Drive -> mulbio folder mappings and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview which files would be copied without downloading anything.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.list_routes:
        print("Drive base remote:", args.drive_base)
        print("Configured routes:")
        for key, r in ROUTES.items():
            print(f"  - {key:<22}: {args.drive_base.rstrip('/')}/{r.remote_rel_dir} -> {r.local_rel_dir}")
            print(f"      ({r.description})")
        return 0

    if shutil.which("rclone") is None:
        sys.exit("Error: `rclone` is not installed or not on PATH.")

    mulbio_root = args.mulbio_root.resolve()
    if not (mulbio_root / "pyproject.toml").is_file():
        print(
            f"[WARNING] '{mulbio_root}' does not contain pyproject.toml; writing relative to {mulbio_root} anyway.",
            file=sys.stderr,
        )

    selected_keys = list(ROUTES.keys()) if "all" in args.datasets else args.datasets
    active_routes = [ROUTES[k] for k in selected_keys]

    for idx, spec in enumerate(args.custom_map, 1):
        if ":" not in spec:
            sys.exit(f"Error: --custom-map '{spec}' must have format 'REMOTE_SUBDIR:LOCAL_REL_DIR'.")
        rem_sub, loc_rel = spec.split(":", 1)
        active_routes.append(
            SyncRoute(
                key=f"custom_{idx}",
                remote_rel_dir=rem_sub,
                local_rel_dir=loc_rel,
                mode="raw_mirror",
                min_bytes=1,
                description="Custom user mapping",
            )
        )

    name_regex = re.compile(args.filter) if args.filter else None
    max_total_bytes = args.max_gb * (1024**3)
    total_files = 0
    total_bytes = 0

    try:
        for route in active_routes:
            rem_budget = max_total_bytes - total_bytes
            if rem_budget <= 0:
                print("\n[MAX-GB CAP] Reached total transfer budget; stopping.")
                break
            c_files, c_bytes = sync_route(
                route=route,
                mulbio_root=mulbio_root,
                drive_base=args.drive_base,
                max_files=args.max_files,
                remaining_budget_bytes=rem_budget,
                min_free_gb=args.min_free_gb,
                tpslimit=args.tpslimit,
                name_filter=name_regex,
                dry_run=args.dry_run,
            )
            total_files += c_files
            total_bytes += c_bytes
    except DiskSpaceError as err:
        print(f"\n[DISK SPACE GUARDRAIL]\n{err}", file=sys.stderr)
        return 2

    mode_str = "Would copy" if args.dry_run else "Copied"
    print(f"\n[SUMMARY] {mode_str} {total_files} item(s) ({total_bytes / (1024**3):.2f} GB) into {mulbio_root}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
