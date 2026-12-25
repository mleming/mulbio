#!/usr/bin/env python3
"""
data/adni/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed):
Extracts per-subject ADNI imaging sessions from unsplit `.zip` archives or
DICOM/NIfTI trees in `data/adni/1_raw/`, converts to `.nii.gz` + `.json`,
anchors each subject's earliest acquisition date as `t0_iso` in
`data/adni/2_preprocessed/<subject_id>/subject_timeline.json`, and names files:

    data/adni/2_preprocessed/<subject_id>/im/YYYY-MM-DD[THHMM]_d+NNNNN_<desc>.nii.gz

Run from repo root:
    python3 -m data.adni.2_preprocess --max-subjects 5 --dry-run
    python3 -m data.adni.2_preprocess --max-subjects 20 --min-free-gb 25
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.utils import (
    DiskSpaceError,
    ModalityName,
    TEMPORAL_PREFIX_RE,
    atomic_subject_dir,
    compute_days_from_t0,
    ensure_free_space,
    extract_folder_from_zip,
    format_temporal_filename,
    get_subject_dir,
    get_subject_root,
    get_tier_dir,
    index_zip_by_regex,
    parse_iso_timestamp,
    read_subject_timeline,
    temp_scratch_dir,
    write_subject_timeline,
)

DATASET_NAME = "adni"
MODALITY: ModalityName = "im"
ADNI_SUBJECT_RE = re.compile(r"(?:^|/)(\d{3}_S_\d{4})(?=/|$)")
# Matches ADNI directory date stamps like 2006-05-02_10_15_32.0 or 2006-05-02
ADNI_PATH_DATE_RE = re.compile(
    r"((?:19|20)\d{2}-\d{2}-\d{2})(?:[_T](\d{2})[_:](\d{2})(?:[_:](\d{2}))?)?"
)
# Matches dcm2niix `%t` token (`ses-YYYYMMDDHHMMSS`)
DCM2NIIX_TIME_RE = re.compile(r"ses-((?:19|20)\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")


def discover_unzipped_subjects(root_dir: Path) -> dict[str, Path]:
    """Find top-most `<subject_id>/` directories anywhere inside `1_raw/`."""
    found: dict[str, Path] = {}
    for path in sorted(root_dir.rglob("*")):
        if path.is_dir() and re.fullmatch(r"\d{3}_S_\d{4}", path.name):
            found.setdefault(path.name, path)
    return found


def is_subject_complete(subject_im_dir: Path) -> bool:
    """Return True when `2_preprocessed/<sid>/im` already contains temporally prefixed `.nii.gz` files."""
    if not subject_im_dir.is_dir():
        return False
    niftis = list(subject_im_dir.glob("*.nii.gz"))
    return bool(niftis) and all(TEMPORAL_PREFIX_RE.match(p.name) for p in niftis)


def _normalize_dicom_dt(date_str: str | None, time_str: str | None = None) -> str | None:
    """Convert DICOM DA (`YYYYMMDD` or `YYYY-MM-DD`) + TM (`HHMMSS.frac`) into ISO-8601."""
    if not date_str:
        return None
    clean_d = re.sub(r"[^0-9]", "", date_str)
    if len(clean_d) < 8:
        return None
    iso_date = f"{clean_d[:4]}-{clean_d[4:6]}-{clean_d[6:8]}"
    try:
        datetime.fromisoformat(iso_date)
    except ValueError:
        return None

    if time_str:
        clean_t = re.sub(r"[^0-9]", "", time_str.split(".")[0])
        if len(clean_t) >= 4:
            hh, mm = clean_t[:2], clean_t[2:4]
            ss = clean_t[4:6] if len(clean_t) >= 6 else "00"
            if int(hh) < 24 and int(mm) < 60 and int(ss) < 60:
                if (hh, mm) != ("00", "00"):
                    return f"{iso_date}T{hh}:{mm}:{ss}"
    return iso_date


def extract_dicom_dates_fallback(dicom_root: Path) -> list[str]:
    """Extract acquisition dates from ADNI directory paths or optional pydicom headers."""
    dates: list[str] = []
    for p in sorted(dicom_root.rglob("*")):
        m = ADNI_PATH_DATE_RE.search(str(p.relative_to(dicom_root)))
        if m:
            ymd, hh, mm, ss = m.group(1), m.group(2), m.group(3), m.group(4)
            if hh and mm and (hh, mm) != ("00", "00"):
                dates.append(f"{ymd}T{hh}:{mm}:{ss or '00'}")
            else:
                dates.append(ymd)

    if dates:
        return sorted(set(dates))

    # Optional pydicom inspection on first few DICOM slices if folder names lack dates
    try:
        import pydicom  # type: ignore[import-not-found]

        inspected = 0
        for p in sorted(dicom_root.rglob("*")):
            if not p.is_file() or p.name.startswith(".") or p.suffix.lower() in {".nii", ".gz", ".json"}:
                continue
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True, specific_tags=[
                    "AcquisitionDateTime", "AcquisitionDate", "StudyDate", "AcquisitionTime", "StudyTime"
                ])
                acq_dt = str(getattr(ds, "AcquisitionDateTime", "") or "")
                if len(acq_dt) >= 8:
                    iso = _normalize_dicom_dt(acq_dt[:8], acq_dt[8:])
                else:
                    d_val = str(getattr(ds, "AcquisitionDate", "") or getattr(ds, "StudyDate", "") or "")
                    t_val = str(getattr(ds, "AcquisitionTime", "") or getattr(ds, "StudyTime", "") or "")
                    iso = _normalize_dicom_dt(d_val, t_val)
                if iso:
                    dates.append(iso)
            except Exception:
                pass
            inspected += 1
            if inspected >= 25 and dates:
                break
    except ImportError:
        pass

    return sorted(set(dates))


def infer_nifti_acquisition_iso(
    nii_path: Path,
    sidecar_data: dict[str, object],
    fallback_dates: list[str],
) -> str:
    """
    Resolve an ISO-8601 acquisition timestamp for a converted NIfTI volume using:
      1. JSON sidecar fields (`AcquisitionDateTime`, `AcquisitionDate`, `StudyDate`)
      2. dcm2niix `%t` filename token (`ses-YYYYMMDDHHMMSS`)
      3. Existing `YYYY-MM-DD` token in the NIfTI filename
      4. Raw directory / DICOM header fallback dates
    """
    for dt_key in ("AcquisitionDateTime", "StudyDateTime"):
        val = sidecar_data.get(dt_key)
        if isinstance(val, str) and val.strip():
            raw = val.strip()
            try:
                dt = parse_iso_timestamp(raw)
                if (dt.hour, dt.minute) != (0, 0):
                    return dt.strftime("%Y-%m-%dT%H:%M:%S")
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                iso = _normalize_dicom_dt(raw[:8], raw[8:])
                if iso:
                    return iso

    d_str = sidecar_data.get("AcquisitionDate") or sidecar_data.get("StudyDate")
    t_str = sidecar_data.get("AcquisitionTime") or sidecar_data.get("StudyTime")
    if isinstance(d_str, str):
        iso = _normalize_dicom_dt(d_str, t_str if isinstance(t_str, str) else None)
        if iso:
            return iso

    m_dcm = DCM2NIIX_TIME_RE.search(nii_path.name)
    if m_dcm:
        yr, mo, dy, hh, mm, ss = m_dcm.groups()
        iso = _normalize_dicom_dt(f"{yr}{mo}{dy}", f"{hh}{mm}{ss}")
        if iso:
            return iso

    m_path = ADNI_PATH_DATE_RE.search(nii_path.name)
    if m_path:
        ymd, hh, mm, ss = m_path.group(1), m_path.group(2), m_path.group(3), m_path.group(4)
        if hh and mm and (hh, mm) != ("00", "00"):
            return f"{ymd}T{hh}:{mm}:{ss or '00'}"
        return ymd

    if fallback_dates:
        return fallback_dates[0]

    raise ValueError(
        f"Could not determine acquisition date for {nii_path.name}; "
        "ensure dcm2niix -b y sidecars or ADNI date folders are preserved."
    )


def clean_series_descriptor(nii_name: str, sidecar_data: dict[str, object]) -> str:
    """Build a clean descriptor slug without redundant `ses-YYYYMMDD...` prefixes."""
    stem = nii_name[:-7] if nii_name.endswith(".nii.gz") else Path(nii_name).stem
    # Strip any prior temporal prefix or dcm2niix `ses-YYYYMMDDHHMMSS_` token
    m_pref = TEMPORAL_PREFIX_RE.match(nii_name)
    if m_pref:
        stem = m_pref.group("desc")
        if stem.endswith(".nii"):
            stem = stem[:-4]
    stem = re.sub(r"^ses-\d{8,14}_?", "", stem)
    if not stem:
        stem = str(sidecar_data.get("SeriesDescription", "scan"))
    return stem


def copy_existing_niftis(src_dir: Path, out_dir: Path) -> int:
    """Copy `.nii.gz` (and matching `.json`) or gzip `.nii` volumes already in `src_dir`."""
    copied = 0
    for nii in sorted(src_dir.rglob("*.nii*")):
        # Preserve parent date directory hint in temporary name if present
        date_hint = ""
        m = ADNI_PATH_DATE_RE.search(str(nii.relative_to(src_dir)))
        if m and not ADNI_PATH_DATE_RE.search(nii.name):
            date_hint = f"{m.group(1)}_"

        if nii.name.endswith(".nii.gz"):
            dst = out_dir / f"{date_hint}{nii.name}"
            if dst.exists():
                dst = out_dir / f"{date_hint}{nii.parent.name}_{nii.name}"
            shutil.copy2(nii, dst)
            src_json = nii.with_name(nii.name[:-7] + ".json")
            if src_json.is_file():
                shutil.copy2(src_json, dst.with_name(dst.name[:-7] + ".json"))
            copied += 1
        elif nii.name.endswith(".nii"):
            dst = out_dir / f"{date_hint}{nii.name}.gz"
            with open(nii, "rb") as f_in, gzip.open(dst, "wb", compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
            src_json = nii.with_suffix(".json")
            if src_json.is_file():
                shutil.copy2(src_json, dst.with_name(dst.name[:-7] + ".json"))
            copied += 1
    return copied


def convert_and_anchor_subject(
    sid: str,
    dicom_root: Path,
    staging_dir: Path,
    dataset: str,
    series_filter: re.Pattern[str] | None = None,
) -> tuple[int, str]:
    """
    Convert raw series under `dicom_root` into `.nii.gz` inside `staging_dir`,
    compute/update the subject's `t0_iso` anchor, and rename all volumes to
    `YYYY-MM-DD[THHMM]_d+NNNNN_<desc>.nii.gz`.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    fallback_dates = extract_dicom_dates_fallback(dicom_root)
    copy_existing_niftis(dicom_root, staging_dir)

    has_dicoms = any(
        p.is_file()
        and p.suffix.lower() not in {".nii", ".gz", ".json", ".txt", ".csv"}
        and not p.name.startswith(".")
        for p in dicom_root.rglob("*")
    )
    if has_dicoms:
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
                str(staging_dir),
                str(dicom_root),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if not list(staging_dir.glob("*.nii.gz")) and res.returncode != 0:
                err_tail = res.stderr.strip() or res.stdout.strip()
                raise RuntimeError(f"dcm2niix produced 0 NIfTIs for {sid}: {err_tail[-300:]}")
        else:
            try:
                import dicom2nifti  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Neither `dcm2niix` CLI nor `dicom2nifti` package is installed. "
                    "Install `dcm2niix` via `sudo apt-get install -y dcm2niix` or `brew install dcm2niix`."
                ) from exc
            dicom2nifti.convert_directory(str(dicom_root), str(staging_dir), compression=True, reorient=True)

    # Filter unwanted localizers/scouts or non-matching series
    for nii_path in sorted(staging_dir.glob("*.nii.gz")):
        if series_filter is not None and not series_filter.search(nii_path.name):
            nii_path.unlink(missing_ok=True)
            nii_path.with_name(nii_path.name[:-7] + ".json").unlink(missing_ok=True)

    raw_niftis = sorted(staging_dir.glob("*.nii.gz"))
    if not raw_niftis:
        return 0, ""

    # Gather timestamps for every volume in this subject
    records: list[tuple[Path, Path | None, dict[str, object], str, str]] = []
    discovered_isos: list[str] = []

    for nii_path in raw_niftis:
        json_path = nii_path.with_name(nii_path.name[:-7] + ".json")
        sidecar: dict[str, object] = {}
        if json_path.is_file():
            try:
                sidecar = json.loads(json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                sidecar = {}

        acq_iso = infer_nifti_acquisition_iso(nii_path, sidecar, fallback_dates)
        desc = clean_series_descriptor(nii_path.name, sidecar)
        discovered_isos.append(acq_iso)
        records.append((nii_path, json_path if json_path.is_file() else None, sidecar, acq_iso, desc))

    # Reconcile with existing subject_timeline.json (if another modality already set t0_iso)
    existing_tl = read_subject_timeline(dataset, "2_preprocessed", sid)
    candidate_t0s = list(discovered_isos)
    if existing_tl and isinstance(existing_tl.get("t0_iso"), str):
        candidate_t0s.append(str(existing_tl["t0_iso"]))

    t0_iso = min(candidate_t0s, key=lambda s: parse_iso_timestamp(s))

    # Rename each NIfTI + sidecar JSON to YYYY-MM-DD[THHMM]_d+NNNNN_<desc>
    used_names: set[str] = set()
    for idx, (nii_path, json_path, sidecar, acq_iso, desc) in enumerate(records, start=1):
        include_hm = "T" in acq_iso and not acq_iso.endswith("T00:00:00")
        target_name = format_temporal_filename(
            acq_iso=acq_iso,
            t0_iso=t0_iso,
            descriptor=desc,
            ext=".nii.gz",
            include_time_hm=include_hm,
        )
        if target_name in used_names:
            target_name = format_temporal_filename(
                acq_iso=acq_iso,
                t0_iso=t0_iso,
                descriptor=f"{desc}_{idx:02d}",
                ext=".nii.gz",
                include_time_hm=include_hm,
            )
        used_names.add(target_name)

        target_nii = staging_dir / target_name
        target_json = staging_dir / (target_name[:-7] + ".json")

        # Enrich JSON sidecar with canonical MulBio longitudinal fields
        enriched_sidecar = dict(sidecar)
        enriched_sidecar["mulbio_acq_date_iso"] = acq_iso
        enriched_sidecar["mulbio_t0_iso"] = t0_iso
        enriched_sidecar["mulbio_days_from_t0"] = round(compute_days_from_t0(acq_iso, t0_iso), 6)

        if nii_path != target_nii:
            nii_path.replace(target_nii)
        if json_path is not None and json_path.exists() and json_path != target_json:
            json_path.unlink(missing_ok=True)
        target_json.write_text(json.dumps(enriched_sidecar, indent=2) + "\n", encoding="utf-8")

    # Persist subject_timeline.json at data/<dataset>/2_preprocessed/<sid>/subject_timeline.json
    modalities = list((existing_tl or {}).get("modalities_present", []))
    if MODALITY not in modalities:
        modalities.append(MODALITY)
    write_subject_timeline(
        dataset=dataset,
        tier="2_preprocessed",
        subject_id=sid,
        t0_iso=t0_iso,
        t0_source=(existing_tl or {}).get("t0_source", "earliest_adni_mri_acquisition"),
        date_shift_note="ADNI calendar acquisition dates (study-specific de-identification).",
        static_covariates=(existing_tl or {}).get("static_covariates", {}),
        censoring=(existing_tl or {}).get("censoring", {}),
        modalities_present=sorted(modalities),
    )

    return len(used_names), t0_iso


def process_unzipped_subject(
    sid: str,
    src_subj_dir: Path,
    dataset: str,
    min_free_gb: float,
    series_filter: re.Pattern[str] | None,
) -> None:
    """Convert an unzipped raw ADNI subject into `2_preprocessed/<sid>/im`."""
    out_dir = get_subject_dir(dataset, "2_preprocessed", sid, MODALITY)
    ensure_free_space(out_dir.parent, extra_bytes=512 * (1024**2), min_free_gb=min_free_gb)

    with atomic_subject_dir(out_dir) as staging_dir:
        kept, t0_iso = convert_and_anchor_subject(
            sid=sid,
            dicom_root=src_subj_dir,
            staging_dir=staging_dir,
            dataset=dataset,
            series_filter=series_filter,
        )
        if kept == 0:
            raise ValueError(f"No matching dated NIfTI volumes produced for {sid}")
        print(f"      -> Saved {kept} dated .nii.gz volume(s) to {out_dir} (t0={t0_iso})")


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
    """Stream one subject at a time from a `.zip`, convert & anchor dates, and remove scratch."""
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
                    f"({len(members)} files, {raw_mb:.1f} MB scratch) -> {out_dir}/YYYY-MM-DD_d+NNNNN_*.nii.gz"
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
                        strip_prefix=False,  # Keep ADNI YYYY-MM-DD path hierarchy intact for fallback date parsing
                        min_free_gb=min_free_gb,
                        zf=zf,
                        preindexed_members=members,
                    )
                    with atomic_subject_dir(out_dir) as staging_dir:
                        kept, t0_iso = convert_and_anchor_subject(
                            sid=sid,
                            dicom_root=scratch_dir,
                            staging_dir=staging_dir,
                            dataset=dataset,
                            series_filter=series_filter,
                        )
                        if kept == 0:
                            raise ValueError("0 matching NIfTI series after filtering")
                        print(f"      -> Saved {kept} dated .nii.gz volume(s) to {out_dir} (t0={t0_iso})")
                processed += 1
            except DiskSpaceError:
                raise
            except Exception as err:
                subj_root = get_subject_root(dataset, "2_preprocessed", sid)
                if subj_root.exists() and not any(p.is_dir() for p in subj_root.iterdir()):
                    shutil.rmtree(subj_root, ignore_errors=True)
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
    """Process unzipped raw subject trees and `.zip` archives inside `1_raw/`."""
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
            print(f"  [DRY-RUN] {src_subj_dir} -> {out_dir}/YYYY-MM-DD_d+NNNNN_*.nii.gz")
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
        description="ADNI Step 2 (1_raw -> 2_preprocessed/<sid>/im): convert raw zips/DICOMs to dated .nii.gz."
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
