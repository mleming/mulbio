#!/usr/bin/env python3
"""
datasets/adni/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed) strictly for `adni`:
Automatically preprocesses all available ADNI raw modalities under `datasets/adni/1_raw/`:
  1. Imaging (`im`): Unzipped DICOM/NIfTI subject folders and imaging `.zip`
     archives -> `datasets/adni/2_preprocessed/<sid>/im/brain/YYYY-MM-DD[THHMM]_d+NNNNN_<desc>.nii.gz`
  2. Genomics (`gen`): Joint-called WGS `.vcf.tar` archives + fallback per-subject
     `*_snps.zip` archives (in `1_raw/gen` or `1_raw/`) ->
     `datasets/adni/2_preprocessed/<sid>/gen/static_variants.npz`

Run from repo root:
    python3 -m datasets.adni.2_preprocess --dry-run
    python3 -m datasets.adni.2_preprocess --max-subjects 0
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mulbio.data.demographics import covariates_for_subject, scan_demographics
from mulbio.data.ehr_tab_utils import run_adni_ehr_tab_preprocess
from mulbio.data.genomics_utils import run_genomics_preprocess
from mulbio.data.utils import (
    TEMPORAL_PREFIX_RE,
    DiskSpaceError,
    ModalityName,
    atomic_subject_dir,
    compute_days_from_t0,
    current_rss_mb,
    ensure_free_space,
    extract_folder_from_zip,
    format_temporal_filename,
    get_subject_dir,
    get_subject_root,
    get_tier_dir,
    index_zip_by_regex,
    is_modality_complete,
    normalize_dicom_dt,
    parse_iso_timestamp,
    read_subject_timeline,
    rebase_subject_t0_if_earlier,
    resolve_subject_limit,
    temp_scratch_dir,
    upsert_subject_timeline,
)

DATASET_NAME = "adni"
IM_MODALITY: ModalityName = "im"
ADNI_SUBJECT_RE = re.compile(r"(?:^|/)(\d{3}_S_\d{4})(?=/|$)")
ADNI_SID_EXACT_RE = re.compile(r"^\d{3}_S_\d{4}$")
ADNI_PATH_DATE_RE = re.compile(
    r"((?:19|20)\d{2}-\d{2}-\d{2})(?:[_T](\d{2})[_:](\d{2})(?:[_:](\d{2}))?)?"
)
DCM2NIIX_TIME_RE = re.compile(
    r"ses-((?:19|20)\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})"
)
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")


def _is_genetic_path(path: Path, source_root: Path) -> bool:
    lower_name = path.name.lower()
    if (
        lower_name.endswith(("_snps.zip", ".vcf", ".vcf.gz", ".vcf.bgz", ".vcf.tar"))
        or "deletions" in lower_name
        or "mito_genomes" in lower_name
    ):
        return True
    try:
        rel_parts = [pt.lower() for pt in path.relative_to(source_root).parts]
        if any(tag in rel_parts for tag in ("gen", "genetics", "genomics")):
            return True
    except ValueError:
        pass
    return False


def _discover_genetic_root(source: Path) -> Path | None:
    if not source.is_dir():
        return None
    for sub_name in ("gen", "genetics", "genomics"):
        cand = source / sub_name
        if cand.exists() and cand.resolve().is_dir():
            return cand.resolve()
    for p in source.iterdir():
        if p.name.lower().endswith((".vcf.tar", ".vcf.gz", ".vcf", "_snps.zip")):
            return source.resolve()
    return None


def discover_unzipped_subjects(root_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in sorted(root_dir.rglob("*")):
        if _is_genetic_path(path, root_dir):
            continue
        if path.is_dir() and ADNI_SID_EXACT_RE.match(path.name):
            found.setdefault(path.name, path)
    return found


def extract_dicom_dates_fallback(dicom_root: Path) -> list[str]:
    dates: list[str] = []
    for p in sorted(dicom_root.rglob("*")):
        m = ADNI_PATH_DATE_RE.search(str(p.relative_to(dicom_root)))
        if m:
            ymd, hh, mm, ss = m.group(1), m.group(2), m.group(3), m.group(4)
            dates.append(
                f"{ymd}T{hh}:{mm}:{ss or '00'}"
                if (hh and mm and (hh, mm) != ("00", "00"))
                else ymd
            )

    if dates:
        return sorted(set(dates))

    try:
        import pydicom  # type: ignore[import-not-found]

        inspected = 0
        for p in sorted(dicom_root.rglob("*")):
            if (
                not p.is_file()
                or p.name.startswith(".")
                or p.suffix.lower() in {".nii", ".gz", ".json"}
            ):
                continue
            try:
                ds = pydicom.dcmread(
                    str(p),
                    stop_before_pixels=True,
                    specific_tags=[
                        "AcquisitionDateTime",
                        "AcquisitionDate",
                        "StudyDate",
                        "AcquisitionTime",
                        "StudyTime",
                    ],
                )
                acq_dt = str(getattr(ds, "AcquisitionDateTime", "") or "")
                if len(acq_dt) >= 8:
                    iso = normalize_dicom_dt(acq_dt[:8], acq_dt[8:])
                else:
                    d_val = str(
                        getattr(ds, "AcquisitionDate", "")
                        or getattr(ds, "StudyDate", "")
                        or ""
                    )
                    t_val = str(
                        getattr(ds, "AcquisitionTime", "")
                        or getattr(ds, "StudyTime", "")
                        or ""
                    )
                    iso = normalize_dicom_dt(d_val, t_val)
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
    for dt_key in ("AcquisitionDateTime", "StudyDateTime"):
        val = sidecar_data.get(dt_key)
        if isinstance(val, str) and val.strip():
            raw = val.strip()
            try:
                dt = parse_iso_timestamp(raw)
                return (
                    dt.strftime("%Y-%m-%dT%H:%M:%S")
                    if (dt.hour, dt.minute) != (0, 0)
                    else dt.strftime("%Y-%m-%d")
                )
            except ValueError:
                iso = normalize_dicom_dt(raw[:8], raw[8:])
                if iso:
                    return iso

    d_str = sidecar_data.get("AcquisitionDate") or sidecar_data.get("StudyDate")
    t_str = sidecar_data.get("AcquisitionTime") or sidecar_data.get("StudyTime")
    if isinstance(d_str, str):
        iso = normalize_dicom_dt(d_str, t_str if isinstance(t_str, str) else None)
        if iso:
            return iso

    m_dcm = DCM2NIIX_TIME_RE.search(nii_path.name)
    if m_dcm:
        yr, mo, dy, hh, mm, ss = m_dcm.groups()
        iso = normalize_dicom_dt(f"{yr}{mo}{dy}", f"{hh}{mm}{ss}")
        if iso:
            return iso

    m_path = ADNI_PATH_DATE_RE.search(nii_path.name)
    if m_path:
        ymd, hh, mm, ss = (
            m_path.group(1),
            m_path.group(2),
            m_path.group(3),
            m_path.group(4),
        )
        return (
            f"{ymd}T{hh}:{mm}:{ss or '00'}"
            if (hh and mm and (hh, mm) != ("00", "00"))
            else ymd
        )

    if fallback_dates:
        return fallback_dates[0]

    raise ValueError(f"Could not determine acquisition date for {nii_path.name}.")


def clean_series_descriptor(nii_name: str, sidecar_data: dict[str, object]) -> str:
    stem = nii_name[:-7] if nii_name.endswith(".nii.gz") else Path(nii_name).stem
    m_pref = TEMPORAL_PREFIX_RE.match(nii_name)
    if m_pref:
        stem = m_pref.group("desc")
        if stem.endswith(".nii"):
            stem = stem[:-4]
    stem = re.sub(r"^ses-\d{8,14}_?", "", stem)
    return stem or str(sidecar_data.get("SeriesDescription", "scan"))


def copy_existing_niftis(src_dir: Path, out_dir: Path) -> int:
    copied = 0
    for nii in sorted(src_dir.rglob("*.nii*")):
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
            with (
                open(nii, "rb") as f_in,
                gzip.open(dst, "wb", compresslevel=6) as f_out,
            ):
                shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
            src_json = nii.with_suffix(".json")
            if src_json.is_file():
                shutil.copy2(src_json, dst.with_name(dst.name[:-7] + ".json"))
            copied += 1
    return copied


_DEMOGRAPHICS_CACHE: dict[str, dict[str, object]] | None = None


def adni_demographics() -> dict[str, dict[str, object]]:
    """Age / sex / DX / APOE from the ADNIMERGE-style CSVs staged under 1_raw.

    ADNI wrote no `static_covariates` at all, which blocked brain-age, the sex
    floor check and AD/MCI/CN stratification on the cohort where they matter most.
    Scanned once and cached: both conversion paths call the same upsert.
    """
    global _DEMOGRAPHICS_CACHE
    if _DEMOGRAPHICS_CACHE is None:
        raw_root = get_tier_dir(DATASET_NAME, "1_raw")
        _DEMOGRAPHICS_CACHE = scan_demographics(raw_root)
        if not _DEMOGRAPHICS_CACHE:
            print(
                "[2_preprocess] no ADNIMERGE-style CSVs under 1_raw: static_covariates "
                "will be empty, so age/sex/diagnosis probes cannot run on this cohort.",
                file=sys.stderr,
            )
    return _DEMOGRAPHICS_CACHE


def convert_and_anchor_subject(
    sid: str,
    dicom_root: Path,
    staging_dir: Path,
    series_filter: re.Pattern[str] | None = None,
) -> tuple[int, str]:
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
                raise RuntimeError(
                    f"dcm2niix produced 0 NIfTIs for {sid}: {err_tail[-300:]}"
                )
        else:
            try:
                import dicom2nifti  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Neither `dcm2niix` CLI nor `dicom2nifti` package is installed."
                ) from exc
            dicom2nifti.convert_directory(
                str(dicom_root), str(staging_dir), compression=True, reorient=True
            )

    for nii_path in sorted(staging_dir.glob("*.nii.gz")):
        if series_filter is not None and not series_filter.search(nii_path.name):
            nii_path.unlink(missing_ok=True)
            nii_path.with_name(nii_path.name[:-7] + ".json").unlink(missing_ok=True)

    raw_niftis = sorted(staging_dir.glob("*.nii.gz"))
    if not raw_niftis:
        return 0, ""

    records: list[tuple[Path, Path | None, dict[str, object], str, str]] = []
    discovered_isos: list[str] = []

    for nii_path in raw_niftis:
        # Named apart from the `json_path` unpacked below: this one is the candidate
        # path and always a Path, that one is `Path | None` once absence is recorded.
        candidate_json = nii_path.with_name(nii_path.name[:-7] + ".json")
        sidecar: dict[str, object] = {}
        if candidate_json.is_file():
            try:
                sidecar = json.loads(candidate_json.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                sidecar = {}

        acq_iso = infer_nifti_acquisition_iso(nii_path, sidecar, fallback_dates)
        desc = clean_series_descriptor(nii_path.name, sidecar)
        discovered_isos.append(acq_iso)
        records.append(
            (
                nii_path,
                candidate_json if candidate_json.is_file() else None,
                sidecar,
                acq_iso,
                desc,
            )
        )

    earliest_mri_iso = min(discovered_isos, key=lambda s: parse_iso_timestamp(s))

    existing_tl = read_subject_timeline(DATASET_NAME, "2_preprocessed", sid) or {}
    old_t0 = existing_tl.get("t0_iso")
    old_src = str(existing_tl.get("t0_source") or "")
    if isinstance(old_t0, str) and old_t0 and old_src != "static_germline_cohort":
        best_t0 = min((earliest_mri_iso, old_t0), key=lambda s: parse_iso_timestamp(s))
        t0_iso = rebase_subject_t0_if_earlier(
            DATASET_NAME, "2_preprocessed", sid, best_t0
        )
    else:
        t0_iso = earliest_mri_iso

    used_names: set[str] = set()
    for idx, (nii_path, json_path, sidecar, acq_iso, desc) in enumerate(
        records, start=1
    ):
        include_hm = "T" in acq_iso and not acq_iso.endswith("T00:00:00")
        target_name = format_temporal_filename(
            acq_iso, t0_iso, desc, ".nii.gz", include_time_hm=include_hm
        )
        if target_name in used_names:
            target_name = format_temporal_filename(
                acq_iso,
                t0_iso,
                f"{desc}_{idx:02d}",
                ".nii.gz",
                include_time_hm=include_hm,
            )
        used_names.add(target_name)

        target_nii = staging_dir / target_name
        target_json = staging_dir / (target_name[:-7] + ".json")

        enriched_sidecar = {
            **sidecar,
            "mulbio_acq_date_iso": acq_iso,
            "mulbio_t0_iso": t0_iso,
            "mulbio_days_from_t0": round(compute_days_from_t0(acq_iso, t0_iso), 6),
        }
        if nii_path != target_nii:
            nii_path.replace(target_nii)
        if json_path is not None and json_path.exists() and json_path != target_json:
            json_path.unlink(missing_ok=True)
        target_json.write_text(
            json.dumps(enriched_sidecar, indent=2) + "\n", encoding="utf-8"
        )

    t0_iso = upsert_subject_timeline(
        dataset=DATASET_NAME,
        tier="2_preprocessed",
        subject_id=sid,
        modality=IM_MODALITY,
        candidate_t0_iso=t0_iso,
        t0_source="earliest_adni_mri_acquisition",
        date_shift_note="ADNI calendar acquisition dates (study-specific de-identification).",
        static_covariates=covariates_for_subject(adni_demographics(), sid),
    )
    return len(used_names), t0_iso


def process_zip_source(
    zip_path: Path,
    allowed_subjects: set[str] | None,
    remaining_limit: int | None,
    min_free_gb: float,
    series_filter: re.Pattern[str] | None,
    overwrite: bool,
    dry_run: bool,
) -> int:
    print(
        f"[IM-ZIP] Indexing central directory of {zip_path} (RSS={current_rss_mb():.0f} MB)..."
    )
    processed = 0
    scratch_parent = get_tier_dir(DATASET_NAME, "2_preprocessed")

    with zipfile.ZipFile(zip_path, "r") as zf:
        subject_index = index_zip_by_regex(zf, ADNI_SUBJECT_RE)
        print(
            f"         Found {len(subject_index)} imaging subject(s) inside {zip_path.name}."
        )

        for sid, (archive_prefix, members) in subject_index.items():
            if remaining_limit is not None and processed >= remaining_limit:
                break
            if allowed_subjects is not None and sid not in allowed_subjects:
                continue

            out_dir = get_subject_dir(DATASET_NAME, "2_preprocessed", sid, IM_MODALITY)
            if not overwrite and is_modality_complete(out_dir, ".nii.gz"):
                continue

            raw_bytes = sum(m.file_size for m in members)
            raw_mb = raw_bytes / (1024**2)
            if dry_run:
                print(
                    f"  [DRY-RUN:IM] {zip_path.name}:{archive_prefix}/ "
                    f"({len(members)} files, {raw_mb:.1f} MB scratch) -> {out_dir}/YYYY-MM-DD_d+NNNNN_*.nii.gz"
                )
                processed += 1
                continue

            print(
                f"  [ZIP->NIFTI] {sid} ({len(members)} files, {raw_mb:.1f} MB scratch) -> {out_dir}"
            )
            ensure_free_space(
                scratch_parent,
                extra_bytes=raw_bytes + 512 * (1024**2),
                min_free_gb=min_free_gb,
            )

            try:
                with temp_scratch_dir(
                    scratch_parent, prefix=f".scratch_{sid}_"
                ) as scratch_dir:
                    extract_folder_from_zip(
                        zip_path=zip_path,
                        folder_in_zip=archive_prefix,
                        dest_dir=scratch_dir,
                        strip_prefix=False,
                        min_free_gb=min_free_gb,
                        zf=zf,
                        preindexed_members=members,
                    )
                    with atomic_subject_dir(out_dir) as staging_dir:
                        kept, t0_iso = convert_and_anchor_subject(
                            sid=sid,
                            dicom_root=scratch_dir,
                            staging_dir=staging_dir,
                            series_filter=series_filter,
                        )
                        if kept == 0:
                            raise ValueError("0 matching NIfTI series after filtering")
                        print(
                            f"      -> Saved {kept} dated .nii.gz volume(s) to {out_dir} "
                            f"(t0={t0_iso}, RSS={current_rss_mb():.0f} MB)"
                        )
                processed += 1
            except DiskSpaceError:
                raise
            except Exception as err:
                subj_root = get_subject_root(DATASET_NAME, "2_preprocessed", sid)
                if subj_root.exists() and not any(
                    p.is_dir() for p in subj_root.iterdir()
                ):
                    shutil.rmtree(subj_root, ignore_errors=True)
                print(f"  [WARN] Skipping {sid}: {err}", file=sys.stderr)

    return processed


def process_dir_imaging_source(
    source_dir: Path,
    allowed_subjects: set[str] | None,
    remaining_limit: int | None,
    min_free_gb: float,
    series_filter: re.Pattern[str] | None,
    overwrite: bool,
    dry_run: bool,
) -> int:
    processed = 0
    unzipped = discover_unzipped_subjects(source_dir)
    if unzipped:
        print(
            f"[IM-DIR] Found {len(unzipped)} unzipped imaging subject folder(s) under {source_dir}."
        )

    for sid, src_subj_dir in unzipped.items():
        if remaining_limit is not None and processed >= remaining_limit:
            return processed
        if allowed_subjects is not None and sid not in allowed_subjects:
            continue

        out_dir = get_subject_dir(DATASET_NAME, "2_preprocessed", sid, IM_MODALITY)
        if not overwrite and is_modality_complete(out_dir, ".nii.gz"):
            continue

        if dry_run:
            print(
                f"  [DRY-RUN:IM] {src_subj_dir} -> {out_dir}/YYYY-MM-DD_d+NNNNN_*.nii.gz"
            )
            processed += 1
            continue

        print(f"  [DIR->NIFTI] {sid} from {src_subj_dir} -> {out_dir}")
        try:
            ensure_free_space(
                out_dir.parent, extra_bytes=512 * (1024**2), min_free_gb=min_free_gb
            )
            with atomic_subject_dir(out_dir) as staging_dir:
                kept, t0_iso = convert_and_anchor_subject(
                    sid=sid,
                    dicom_root=src_subj_dir,
                    staging_dir=staging_dir,
                    series_filter=series_filter,
                )
                if kept == 0:
                    raise ValueError(
                        f"No matching dated NIfTI volumes produced for {sid}"
                    )
                print(
                    f"      -> Saved {kept} dated .nii.gz volume(s) to {out_dir} "
                    f"(t0={t0_iso}, RSS={current_rss_mb():.0f} MB)"
                )
            processed += 1
        except DiskSpaceError:
            raise
        except Exception as err:
            print(f"  [WARN] Skipping {sid}: {err}", file=sys.stderr)

    for zp in sorted(source_dir.rglob("*.zip")):
        if _is_genetic_path(zp, source_dir):
            continue
        if remaining_limit is not None and processed >= remaining_limit:
            break
        sub_limit = (
            (remaining_limit - processed) if remaining_limit is not None else None
        )
        processed += process_zip_source(
            zip_path=zp,
            allowed_subjects=allowed_subjects,
            remaining_limit=sub_limit,
            min_free_gb=min_free_gb,
            series_filter=series_filter,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    return processed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ADNI Step 2 (1_raw -> 2_preprocessed/<sid>/{im,gen}): preprocesses all ADNI imaging & genetics."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument(
        "--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL)."
    )
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    parser.add_argument(
        "--series-regex",
        type=str,
        default=None,
        help="Optional MRI NIfTI series regex filter.",
    )
    parser.add_argument(
        "--snps-only",
        action="store_true",
        help="Restrict genomic calls to biallelic SNPs.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = args.source.expanduser().resolve()
    if not source.exists():
        sys.exit(f"Error: ADNI raw source path does not exist: {source}")

    allowed = set(args.subjects) if args.subjects else None
    series_re = re.compile(args.series_regex) if args.series_regex else None
    limit = resolve_subject_limit(args.max_subjects)

    try:
        # 1. Imaging (`im`)
        if source.is_file() and source.suffix.lower() == ".zip":
            im_count = process_zip_source(
                zip_path=source,
                allowed_subjects=allowed,
                remaining_limit=limit,
                min_free_gb=args.min_free_gb,
                series_filter=series_re,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        elif source.is_dir():
            im_count = process_dir_imaging_source(
                source_dir=source,
                allowed_subjects=allowed,
                remaining_limit=limit,
                min_free_gb=args.min_free_gb,
                series_filter=series_re,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        else:
            sys.exit(f"Error: --source must be a .zip file or directory, got: {source}")

        action = "Would convert" if args.dry_run else "Converted"
        out_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
        print(
            f"\n[IM-SUMMARY] {action} {im_count:,} ADNI imaging subject(s) into "
            f"{out_root}/<subject_id>/{IM_MODALITY}/ (RSS={current_rss_mb():.0f} MB)."
        )

        # 2. Genomics (`gen`, whenever `1_raw/gen` or raw VCF archives exist)
        gen_root = _discover_genetic_root(source)
        if gen_root is not None:
            run_genomics_preprocess(
                dataset=DATASET_NAME,
                raw_source=gen_root,
                subjects=args.subjects,
                max_subjects=args.max_subjects,
                snps_only=args.snps_only,
                include_tar=True,
                include_snp_zips=True,
                valid_subject_id_fn=lambda sid: bool(ADNI_SID_EXACT_RE.match(sid)),
                min_free_gb=args.min_free_gb,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
        # 3. Tabular EHR (`ehr_tab`, whenever `ADNIMERGE2_*.csv` files are staged)
        tabular_dir = source / "tabular"
        if tabular_dir.is_dir():
            run_adni_ehr_tab_preprocess(
                tabular_dir=tabular_dir,
                subjects=args.subjects,
                max_subjects=args.max_subjects,
                min_free_gb=args.min_free_gb,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
