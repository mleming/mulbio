#!/usr/bin/env python3
"""
data/adni/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed):
Converts ADNI imaging folders from unsplit `.zip` archives or DICOM/NIfTI trees
under `data/adni/1_raw/` into compressed `.nii.gz` volumes under:
    data/adni/2_preprocessed/<subject_id>/im/

Run from repo root:
    python3 -m data.adni.2_preprocess --max-subjects 5 --dry-run
    python3 -m data.adni.2_preprocess --max-subjects 20 --min-free-gb 25
"""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

from data.utils import (
    DiskSpaceError,
    ModalityName,
    atomic_subject_dir,
    ensure_free_space,
    extract_folder_from_zip,
    get_subject_dir,
    get_tier_dir,
    index_zip_by_regex,
    temp_scratch_dir,
)

DATASET_NAME = "adni"
MODALITY: ModalityName = "im"
ADNI_SUBJECT_RE = re.compile(r"(?:^|/)(\d{3}_S_\d{4})(?=/|$)")
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")


def discover_unzipped_subjects(root_dir: Path) -> dict[str, Path]:
    """Find top-most `<subject_id>/` directories anywhere inside `1_raw/`."""
    found: dict[str, Path] = {}
    for path in sorted(root_dir.rglob("*")):
        if path.is_dir() and re.fullmatch(r"\d{3}_S_\d{4}", path.name):
            found.setdefault(path.name, path)
    return found


def is_subject_complete(subject_im_dir: Path) -> bool:
    """Return True when `2_preprocessed/<sid>/im` already contains `.nii.gz` files."""
    return subject_im_dir.is_dir() and any(subject_im_dir.glob("*.nii.gz"))


def copy_existing_niftis(src_dir: Path, out_dir: Path) -> int:
    """Copy `.nii.gz` or gzip `.nii` volumes already present in `src_dir`."""
    copied = 0
    for nii in sorted(src_dir.rglob("*.nii*")):
        if nii.name.endswith(".nii.gz"):
            dst = out_dir / nii.name
            if dst.exists():
                dst = out_dir / f"{nii.parent.name}_{nii.name}"
            shutil.copy2(nii, dst)
            copied += 1
        elif nii.name.endswith(".nii"):
            dst = out_dir / f"{nii.name}.gz"
            with open(nii, "rb") as f_in, gzip.open(dst, "wb", compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
            copied += 1
    return copied


def convert_dicom_tree_to_nifti(
    dicom_root: Path,
    out_dir: Path,
    series_filter: re.Pattern[str] | None = None,
) -> int:
    """Convert DICOM series under `dicom_root` into `.nii.gz` inside `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nifti_count = copy_existing_niftis(dicom_root, out_dir)

    has_dicoms = any(
        p.is_file() and p.suffix.lower() in {".dcm", ".ima", ""} and not p.name.startswith(".")
        for p in dicom_root.rglob("*")
    )
    if not has_dicoms:
        return nifti_count

    dcm2niix_bin = shutil.which("dcm2niix")
    if dcm2niix_bin is not None:
        cmd = [
            dcm2niix_bin,
            "-z",
            "y",
            "-b",
            "y",
            "-i",
            "y",
            "-f",
            "ses-%t_%p_s%s",
            "-o",
            str(out_dir),
            str(dicom_root),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        generated = list(out_dir.glob("*.nii.gz"))
        if not generated and res.returncode != 0:
            err_tail = res.stderr.strip() or res.stdout.strip()
            raise RuntimeError(f"dcm2niix produced 0 NIfTIs for {dicom_root.name}: {err_tail[-300:]}")
    else:
        try:
            import dicom2nifti  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Neither `dcm2niix` CLI nor `dicom2nifti` package is installed. "
                "Install `dcm2niix` via `sudo apt-get install -y dcm2niix` or `brew install dcm2niix`."
            ) from exc
        dicom2nifti.convert_directory(str(dicom_root), str(out_dir), compression=True, reorient=True)

    for nii_path in list(out_dir.glob("*.nii.gz")):
        if series_filter is not None and not series_filter.search(nii_path.name):
            nii_path.unlink(missing_ok=True)
            nii_path.with_name(nii_path.name[:-7] + ".json").unlink(missing_ok=True)

    return len(list(out_dir.glob("*.nii.gz")))


def process_unzipped_subject(
    sid: str,
    src_subj_dir: Path,
    dataset: str,
    min_free_gb: float,
    series_filter: re.Pattern[str] | None,
) -> None:
    """Convert an unzipped raw ADNI subject into `data/<dataset>/2_preprocessed/<sid>/im`."""
    out_dir = get_subject_dir(dataset, "2_preprocessed", sid, MODALITY)
    ensure_free_space(out_dir.parent, extra_bytes=512 * (1024**2), min_free_gb=min_free_gb)

    with atomic_subject_dir(out_dir) as staging_dir:
        kept = convert_dicom_tree_to_nifti(src_subj_dir, staging_dir, series_filter=series_filter)
        if kept == 0:
            raise ValueError(f"No matching NIfTI volumes produced for {sid}")
        print(f"      -> Saved {kept} .nii.gz volume(s) to {out_dir}")


def process_zip_source(
    zip_path: Path,
    dataset: str,
    allowed_subjects: set[str] | None,
    remaining_limit: int,
    min_free_gb: float,
    series_filter: re.Pattern[str] | None,
    overwrite: bool,
    dry_run: bool,
) -> int:
    """Unpack one subject at a time to scratch, convert to `.nii.gz`, and delete scratch DICOMs."""
    print(f"[ZIP] Indexing central directory of {zip_path} ...")
    processed = 0
    scratch_parent = get_tier_dir(dataset, "2_preprocessed")

    with zipfile.ZipFile(zip_path, "r") as zf:
        subject_index = index_zip_by_regex(zf, ADNI_SUBJECT_RE)
        print(f"      Found {len(subject_index)} subject(s) inside {zip_path.name}.")

        for sid, (archive_prefix, members) in subject_index.items():
            if processed >= remaining_limit:
                break
            if allowed_subjects is not None and sid not in allowed_subjects:
                continue

            out_dir = get_subject_dir(dataset, "2_preprocessed", sid, MODALITY)
            if not overwrite and is_subject_complete(out_dir):
                continue

            raw_bytes = sum(m.file_size for m in members)
            raw_mb = raw_bytes / (1024**2)
            if dry_run:
                print(
                    f"  [DRY-RUN] {zip_path.name}:{archive_prefix}/ "
                    f"({len(members)} files, {raw_mb:.1f} MB scratch) -> {out_dir}"
                )
                processed += 1
                continue

            print(f"  [ZIP->NIFTI] {sid} ({len(members)} files, {raw_mb:.1f} MB scratch) -> {out_dir}")
            ensure_free_space(scratch_parent, extra_bytes=raw_bytes + 512 * (1024**2), min_free_gb=min_free_gb)

            try:
                with temp_scratch_dir(scratch_parent, prefix=f".scratch_{sid}_") as scratch_dir:
                    extract_folder_from_zip(
                        zip_path=zip_path,
                        folder_in_zip=archive_prefix,
                        dest_dir=scratch_dir,
                        strip_prefix=True,
                        min_free_gb=min_free_gb,
                        zf=zf,
                        preindexed_members=members,
                    )
                    with atomic_subject_dir(out_dir) as staging_dir:
                        kept = convert_dicom_tree_to_nifti(
                            scratch_dir, staging_dir, series_filter=series_filter
                        )
                        if kept == 0:
                            print(f"  [SKIP] {sid}: 0 matching NIfTI series after filtering.")
                            continue
                        print(f"      -> Saved {kept} .nii.gz volume(s) to {out_dir}")
                processed += 1
            except DiskSpaceError:
                raise
            except Exception as err:
                print(f"  [WARN] Skipping {sid}: {err}", file=sys.stderr)

    return processed


def process_dir_source(
    source_dir: Path,
    dataset: str,
    allowed_subjects: set[str] | None,
    remaining_limit: int,
    min_free_gb: float,
    series_filter: re.Pattern[str] | None,
    overwrite: bool,
    dry_run: bool,
) -> int:
    """Process unzipped raw subject trees and any `.zip` archives inside `1_raw/`."""
    processed = 0
    unzipped = discover_unzipped_subjects(source_dir)
    if unzipped:
        print(f"[DIR] Found {len(unzipped)} unzipped subject folder(s) under {source_dir}.")

    for sid, src_subj_dir in unzipped.items():
        if processed >= remaining_limit:
            return processed
        if allowed_subjects is not None and sid not in allowed_subjects:
            continue

        out_dir = get_subject_dir(dataset, "2_preprocessed", sid, MODALITY)
        if not overwrite and is_subject_complete(out_dir):
            continue

        if dry_run:
            print(f"  [DRY-RUN] {src_subj_dir} -> {out_dir} (.nii.gz)")
            processed += 1
            continue

        print(f"  [DIR->NIFTI] {sid} from {src_subj_dir} -> {out_dir}")
        try:
            process_unzipped_subject(
                sid=sid,
                src_subj_dir=src_subj_dir,
                dataset=dataset,
                min_free_gb=min_free_gb,
                series_filter=series_filter,
            )
            processed += 1
        except DiskSpaceError:
            raise
        except Exception as err:
            print(f"  [WARN] Skipping {sid}: {err}", file=sys.stderr)

    for zp in sorted(source_dir.rglob("*.zip")):
        if processed >= remaining_limit:
            break
        processed += process_zip_source(
            zip_path=zp,
            dataset=dataset,
            allowed_subjects=allowed_subjects,
            remaining_limit=remaining_limit - processed,
            min_free_gb=min_free_gb,
            series_filter=series_filter,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    return processed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ADNI Step 2 (1_raw -> 2_preprocessed/<sid>/im): convert raw zips/DICOMs to .nii.gz."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=50)
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    parser.add_argument(
        "--series-regex",
        type=str,
        default=None,
        help="Optional regex filter on output NIfTI names (e.g. '(?i)(mprage|spgr|t1)').",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = args.source.resolve()
    if not source.exists():
        sys.exit(f"Error: ADNI raw source path does not exist: {source}")

    allowed = set(args.subjects) if args.subjects else None
    series_re = re.compile(args.series_regex) if args.series_regex else None

    try:
        if source.is_file() and source.suffix.lower() == ".zip":
            count = process_zip_source(
                zip_path=source,
                dataset=args.dataset,
                allowed_subjects=allowed,
                remaining_limit=args.max_subjects,
                min_free_gb=args.min_free_gb,
                series_filter=series_re,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        elif source.is_dir():
            count = process_dir_source(
                source_dir=source,
                dataset=args.dataset,
                allowed_subjects=allowed,
                remaining_limit=args.max_subjects,
                min_free_gb=args.min_free_gb,
                series_filter=series_re,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        else:
            sys.exit(f"Error: --source must be a .zip file or directory, got: {source}")
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    action = "Would convert" if args.dry_run else "Converted"
    out_root = get_tier_dir(args.dataset, "2_preprocessed")
    print(f"\n[SUMMARY] {action} {count} ADNI subject(s) into {out_root}/<subject_id>/{MODALITY}/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
