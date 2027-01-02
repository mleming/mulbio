#!/usr/bin/env python3
"""Stage 2 ETL: Preprocess RSNA Intracranial Hemorrhage DICOM slices into 3D NIfTI volumes.

Reads axial head CT DICOM slices from `1_raw/stage_2_train/` (and optionally `stage_2_test/`),
groups slices by `(PatientID, StudyInstanceUID, SeriesInstanceUID)` via a lightweight header-only
scan, sorts slices along `ImagePositionPatient[2]` (falling back to `InstanceNumber`), converts
pixel values to Hounsfield Units (HU), and writes:

    2_preprocessed/<subject_id>/
        subject_timeline.json
        im/brain/<YYYY-MM-DD>_d+00000_rsna_ct_<study_short>.nii.gz
        im/brain/<YYYY-MM-DD>_d+00000_rsna_ct_<study_short>.json

Usage:
    python3 datasets/rsna_ich/2_preprocess.py --max-subjects 50 --workers 4
    python3 datasets/rsna_ich/2_preprocess.py --max-subjects 0 --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom

REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = REPO_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mulbio.data.subject_record import SubjectRecord  # noqa: E402
from mulbio.data.utils import STATIC_PLACEHOLDER_T0  # noqa: E402

DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = DATASET_DIR / "1_raw"
DEFAULT_OUT_DIR = DATASET_DIR / "2_preprocessed"

ICH_SUBTYPES: tuple[str, ...] = (
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
)


@dataclass
class SliceHeaderInfo:
    path: str
    sop_uid: str
    patient_id: str
    study_uid: str
    series_uid: str
    z_pos: float | None
    instance_num: int


def _sanitize_id(raw: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw.strip())


def load_stage2_labels(csv_path: Path) -> dict[str, dict[str, int]]:
    """Parse `stage_2_train.csv` into `{sop_instance_uid: {subtype: 0|1}}`."""
    if not csv_path.is_file():
        print(f"[WARN] Label CSV not found: {csv_path}; proceeding without labels.")
        return {}

    labels: dict[str, dict[str, int]] = defaultdict(dict)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_id = (row.get("ID") or row.get("Id") or "").strip()
            raw_lbl = (row.get("Label") or "0").strip()
            if not raw_id or "_" not in raw_id:
                continue
            sop_uid, subtype = raw_id.rsplit("_", 1)
            subtype = subtype.replace("_hemorrhage", "")
            if subtype in ICH_SUBTYPES:
                labels[sop_uid][subtype] = int(float(raw_lbl) >= 0.5)
    print(f"[LABELS] Loaded slice-level ICH labels for {len(labels):,} SOPInstanceUID(s).")
    return dict(labels)


def _read_dicom_header(dcm_path: Path) -> SliceHeaderInfo | None:
    try:
        ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True, force=True)
    except Exception:
        return None

    sop_uid = str(getattr(ds, "SOPInstanceUID", dcm_path.stem)).strip()
    patient_id = _sanitize_id(str(getattr(ds, "PatientID", "") or f"subj_{sop_uid}"))
    study_uid = _sanitize_id(str(getattr(ds, "StudyInstanceUID", "") or sop_uid))
    series_uid = _sanitize_id(str(getattr(ds, "SeriesInstanceUID", "") or study_uid))

    z_pos: float | None = None
    ipp = getattr(ds, "ImagePositionPatient", None)
    if ipp is not None and len(ipp) >= 3:
        try:
            z_pos = float(ipp[2])
        except (TypeError, ValueError):
            z_pos = None

    inst_raw = getattr(ds, "InstanceNumber", 0)
    try:
        inst_num = int(inst_raw)
    except (TypeError, ValueError):
        inst_num = 0

    return SliceHeaderInfo(
        path=str(dcm_path),
        sop_uid=sop_uid,
        patient_id=patient_id,
        study_uid=study_uid,
        series_uid=series_uid,
        z_pos=z_pos,
        instance_num=inst_num,
    )


def _dicom_slice_to_hu(ds: pydicom.Dataset) -> np.ndarray:
    """Convert a single DICOM slice to float32 Hounsfield Units (handling known RSNA bit quirks)."""
    # Known RSNA 2019 issue: some DICOMs declare BitsStored=12 with PixelRepresentation=1
    arr: np.ndarray
    if (
        getattr(ds, "BitsStored", 16) == 12
        and getattr(ds, "PixelRepresentation", 0) == 1
        and int(getattr(ds, "RescaleIntercept", 0)) > -100
    ):
        raw_i16 = ds.pixel_array.astype(np.int16)
        raw_i16 = raw_i16 + 1000
        px_mode = 4096
        raw_i16[raw_i16 >= px_mode] -= px_mode
        arr = raw_i16.astype(np.float32) - 1000.0
    else:
        arr = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = arr * slope + intercept
    return np.clip(hu, -1024.0, 3071.0).astype(np.float32)


def _process_series_task(
    task: tuple[str, str, str, list[SliceHeaderInfo], dict[str, dict[str, int]], str, int, bool],
) -> tuple[str, str, str, dict[str, Any] | None]:
    """Assemble one 3D head CT series into a NIfTI plus its JSON sidecar.

    Returns the timeline event for the parent to collect; see the note where
    the event is built.
    """
    patient_id, study_uid, series_uid, slices, slice_labels, out_root_str, min_slices, overwrite = task
    out_root = Path(out_root_str)
    subj_dir = out_root / patient_id
    im_dir = subj_dir / "im" / "brain"
    short_uid = study_uid[-12:] if len(study_uid) > 12 else study_uid
    # Canonical Tier-2 name: `YYYY-MM-DD_d±NNNNN_<descriptor>`. The previous
    # `t0_rsna_ct_...` matched neither that nor `static_*`, so Tier-3 had no
    # way to order these in time and `SubjectRecord` now rejects it.
    stem = f"{STATIC_PLACEHOLDER_T0}_d+00000_rsna_ct_{short_uid}"
    nii_path = im_dir / f"{stem}.nii.gz"
    meta_path = im_dir / f"{stem}.json"

    if nii_path.is_file() and meta_path.is_file() and not overwrite:
        return patient_id, "skipped", str(nii_path), None

    if len(slices) < min_slices:
        return patient_id, "too_few_slices", f"{len(slices)} < {min_slices}", None

    # Sort slices inferior -> superior by ImagePositionPatient[2], fallback InstanceNumber
    if all(s.z_pos is not None for s in slices):
        slices_sorted = sorted(slices, key=lambda s: (float(s.z_pos), s.instance_num))  # type: ignore[arg-type]
    else:
        slices_sorted = sorted(slices, key=lambda s: s.instance_num)

    hu_slices: list[np.ndarray] = []
    px_spacing = (0.5, 0.5)
    z_positions: list[float] = []
    slice_thickness = 5.0
    per_slice_labels: list[dict[str, Any]] = []

    target_hw: tuple[int, int] | None = None
    for s in slices_sorted:
        try:
            ds = pydicom.dcmread(s.path, force=True)
            hu = _dicom_slice_to_hu(ds)
        except Exception:
            continue
        if hu.ndim != 2:
            continue
        if target_hw is None:
            target_hw = (int(hu.shape[0]), int(hu.shape[1]))
            ps = getattr(ds, "PixelSpacing", None)
            if ps is not None and len(ps) >= 2:
                px_spacing = (float(ps[0]), float(ps[1]))
            st = getattr(ds, "SliceThickness", None)
            if st is not None:
                try:
                    slice_thickness = float(st)
                except (TypeError, ValueError):
                    pass
        elif hu.shape != target_hw:
            continue

        hu_slices.append(hu)
        if s.z_pos is not None:
            z_positions.append(s.z_pos)
        lbl = slice_labels.get(s.sop_uid)
        per_slice_labels.append(
            {
                "sop_uid": s.sop_uid,
                "z_pos": s.z_pos,
                "labels": lbl,
            }
        )

    if len(hu_slices) < min_slices:
        return patient_id, "too_few_valid_slices", f"{len(hu_slices)} < {min_slices}", None

    # Stack to (H, W, Z) -> transpose to (W, H, Z) for standard NIfTI (X, Y, Z)
    vol_xyz = np.stack(hu_slices, axis=-1).transpose(1, 0, 2).astype(np.float32)

    dz = slice_thickness
    if len(z_positions) >= 2:
        diffs = np.diff(np.sort(z_positions))
        pos_diffs = diffs[diffs > 0.1]
        if len(pos_diffs) > 0:
            dz = float(np.median(pos_diffs))

    affine = np.diag([px_spacing[1], px_spacing[0], dz, 1.0])
    im_dir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol_xyz, affine), str(nii_path))

    # Aggregate study-level ICH labels
    labeled_slices = [row["labels"] for row in per_slice_labels if row["labels"]]
    has_labels = len(labeled_slices) > 0
    study_binary: dict[str, int] = {}
    study_pos_slices: dict[str, int] = {}
    if has_labels:
        for sub in ICH_SUBTYPES:
            pos_count = sum(int(d.get(sub, 0)) for d in labeled_slices)
            study_pos_slices[sub] = pos_count
            study_binary[sub] = 1 if pos_count > 0 else 0

    sidecar = {
        "dataset": "rsna_ich",
        "subject_id": patient_id,
        "study_instance_uid": study_uid,
        "series_instance_uid": series_uid,
        "modality": "CT",
        "body_part": "brain",
        "days_from_t0": 0.0,
        "num_slices": len(hu_slices),
        "shape_xyz": list(vol_xyz.shape),
        "voxel_spacing_mm": [px_spacing[1], px_spacing[0], dz],
        "has_labels": has_labels,
        "ich_labels": study_binary,
        "ich_positive_slice_counts": study_pos_slices,
        "slices": per_slice_labels,
    }
    meta_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")

    # The event goes back to the parent rather than into the timeline here. Series
    # of one patient are submitted to the pool independently, so the read-modify-
    # write this replaced could lose an event whenever two of them overlapped --
    # and it wrote `t0_iso: None` plus four of the schema's eight fields.
    rel_nii = str(nii_path.relative_to(subj_dir))
    event = {
        "modality": "im",
        "sub_modality": "ct",
        "body_part": "brain",
        "days_from_t0": 0.0,
        "rel_path": rel_nii,
        "is_static": False,
    }

    return patient_id, "ok", str(nii_path), event


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Also preprocess unlabeled DICOMs from stage_2_test/.",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=100,
        help="Maximum subjects to preprocess (default: 100; pass 0 for all).",
    )
    parser.add_argument(
        "--min-slices",
        type=int,
        default=8,
        help="Minimum axial slices required to assemble a 3D volume (default: 8).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    raw_dir = args.raw_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    scan_dirs = [raw_dir / "stage_2_train"]
    if args.include_test:
        scan_dirs.append(raw_dir / "stage_2_test")

    dcm_paths: list[Path] = []
    for d in scan_dirs:
        if d.is_dir():
            dcm_paths.extend(sorted(d.rglob("*.dcm")))
    if not dcm_paths:
        sys.exit(f"No .dcm files found under {[str(d) for d in scan_dirs]}. Run 1_download.py first.")

    print(f"[SCAN] Reading DICOM headers across {len(dcm_paths):,} file(s)...")
    series_groups: dict[tuple[str, str, str], list[SliceHeaderInfo]] = defaultdict(list)
    for i, p in enumerate(dcm_paths, start=1):
        info = _read_dicom_header(p)
        if info is not None:
            series_groups[(info.patient_id, info.study_uid, info.series_uid)].append(info)
        if i % 10000 == 0:
            print(f"  [SCAN] Parsed {i:,}/{len(dcm_paths):,} DICOM headers ({len(series_groups):,} series)...")

    all_labels = load_stage2_labels(raw_dir / "stage_2_train.csv")

    # Select up to --max-subjects distinct patients
    selected_tasks = []
    seen_subjects: set[str] = set()
    for (patient_id, study_uid, series_uid), slices in sorted(series_groups.items()):
        if args.max_subjects > 0 and patient_id not in seen_subjects and len(seen_subjects) >= args.max_subjects:
            continue
        seen_subjects.add(patient_id)
        local_labels = {s.sop_uid: all_labels[s.sop_uid] for s in slices if s.sop_uid in all_labels}
        selected_tasks.append(
            (patient_id, study_uid, series_uid, slices, local_labels, str(out_dir), args.min_slices, args.overwrite)
        )

    print(
        f"[PREPROCESS] Assembling {len(selected_tasks):,} CT series across "
        f"{len(seen_subjects):,} subject(s) with {args.workers} worker(s)..."
    )

    counts: dict[str, int] = defaultdict(int)
    events_by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if args.workers <= 1:
        for task in selected_tasks:
            sid, status, _, event = _process_series_task(task)
            counts[status] += 1
            if event is not None:
                events_by_subject[sid].append(event)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_process_series_task, t) for t in selected_tasks]
            for idx, fut in enumerate(as_completed(futs), start=1):
                sid, status, _, event = fut.result()
                counts[status] += 1
                if event is not None:
                    events_by_subject[sid].append(event)
                if idx % 200 == 0 or idx == len(futs):
                    print(f"  [PROGRESS] {idx:,}/{len(futs):,} series processed: {dict(counts)}")

    # `write_subject_timeline` resolves paths from DATA_ROOT, which is the canonical
    # `<repo>/datasets/<cohort>/2_preprocessed`. That matches --out-dir's default and
    # nothing else, so a custom one would leave the volumes in one tree and the
    # timelines in another without saying so.
    if events_by_subject and args.out_dir.resolve() != DEFAULT_OUT_DIR.resolve():
        raise SystemExit(
            f"[2_preprocess] --out-dir {args.out_dir} is not the canonical Tier-2 path "
            f"({DEFAULT_OUT_DIR}). Subject timelines are written to the canonical tree, "
            "so the volumes and their timelines would end up in different places. "
            "Re-run without --out-dir, or symlink the canonical path at the one you want."
        )

    # One record per subject, assembled in the parent: the worker processes run
    # concurrently over one patient's series, so anything they wrote themselves
    # raced. SubjectRecord also derives modalities_present and refuses a null t0.
    for sid, events in sorted(events_by_subject.items()):
        record = SubjectRecord(
            dataset="rsna_ich",
            subject_id=sid,
            t0_iso=STATIC_PLACEHOLDER_T0,
            t0_source="rsna_ich_synthetic_epoch",
            date_shift_note=(
                "RSNA-ICH publishes no acquisition dates; every study is anchored "
                "to a shared synthetic epoch at a zero day-offset."
            ),
        )
        for event in events:
            rel = str(event.pop("rel_path"))
            record.add_event(
                str(event.pop("modality")),
                rel,
                days_from_t0=float(event.pop("days_from_t0", 0.0)),
                **event,
            )
        record.write()

    print(
        f"[DONE] RSNA ICH preprocessing complete: {dict(counts)}; "
        f"{len(events_by_subject):,} subject timeline(s) written"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
