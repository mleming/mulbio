#!/usr/bin/env python3
"""
datasets/oasis/2_preprocess.py

Harmonizes raw OASIS neuroimaging archives from `datasets/oasis/1_raw/` into
standardized, canonical RAS+ 3D NIfTI-1 volumes at native spatial resolution:
    datasets/oasis/2_preprocessed/<subject_id>/im/<YYYY-MM-DD>_d+<NNNNN>_<series>.nii.gz
    datasets/oasis/2_preprocessed/<subject_id>/subject_timeline.json
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import nibabel as nib
import numpy as np

COHORT_DIR = Path(__file__).resolve().parent
RAW_DIR = COHORT_DIR / "1_raw"
PREPROC_DIR = COHORT_DIR / "2_preprocessed"

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
ANCHOR_EPOCH = date(2000, 1, 1)

SUBJECT_ID_RE = re.compile(r"(OAS[12]_\d{4}|OAS[34]\d{4,5})")
SESSION_ID_RE = re.compile(r"(OAS[12]_\d{4}_MR\d+|OAS[34]\d{4,5}_MR_d\d+)")
OASIS3_DAY_RE = re.compile(r"(?:_MR_d|ses-d|_d)(\d{3,5})\b")
OASIS_MR_VISIT_RE = re.compile(r"_MR(\d+)\b")
EXCLUDE_MASK_RE = re.compile(
    r"(?:^|[/._-])(fsl_seg|fseg|dseg|aseg|aparc|seg|label|probmask|brainmask)(?:$|[/._-])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RawScanCandidate:
    path: Path
    subject_id: str
    session_id: str
    raw_study_day: int
    series_tag: str
    modality_subtype: str


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required."
        )


def maybe_convert_dicom_dirs(raw_dir: Path) -> None:
    """Convert any DICOM-only OASIS-3 XNAT scan directories in `1_raw` if `dcm2niix` is installed."""
    dcm_dirs: set[Path] = set()
    for dcm_file in raw_dir.rglob("*.dcm"):
        parent = dcm_file.parent
        if not any(parent.glob("*.nii*")):
            dcm_dirs.add(parent)

    if not dcm_dirs:
        return
    if shutil.which("dcm2niix") is None:
        print(
            f"[2_preprocess] Found {len(dcm_dirs)} DICOM folder(s) without NIfTIs, "
            "but `dcm2niix` is not on PATH; skipping DICOM conversion."
        )
        return

    for ddir in sorted(dcm_dirs):
        print(f"[2_preprocess] Converting DICOM series via dcm2niix: {ddir}")
        subprocess.run(
            ["dcm2niix", "-z", "y", "-b", "y", "-f", "%p_%s", "-o", str(ddir), str(ddir)],
            check=False,
        )


def load_optional_mr_delays(raw_dir: Path) -> dict[str, int]:
    """Read exact `MR Delay` day offsets from OASIS longitudinal CSV tables when present."""
    delays: dict[str, int] = {}
    for csv_path in sorted(raw_dir.rglob("*.csv")):
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames or "MRI ID" not in reader.fieldnames or "MR Delay" not in reader.fieldnames:
                    continue
                for row in reader:
                    mri_id = (row.get("MRI ID") or "").strip()
                    delay_str = (row.get("MR Delay") or "").strip()
                    if mri_id and delay_str.lstrip("-").isdigit():
                        delays[mri_id] = max(0, int(delay_str))
        except OSError:
            continue
    return delays


def _strip_scan_ext(name: str) -> str:
    for ext in (".nifti.img", ".nifti.hdr", ".nii.gz", ".nii", ".img", ".hdr"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def _infer_modality_subtype(path_str: str) -> str:
    low = path_str.lower()
    if "flair" in low:
        return "FLAIR"
    if "t2star" in low or "t2_gre" in low or "swi" in low:
        return "T2star"
    if "t2w" in low or "_t2_" in low:
        return "T2w"
    if "t1w" in low or "mpr" in low:
        return "T1w"
    return "MRI"


def _sanitize_tag(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
    return cleaned or "scan"


def discover_raw_scans(
    raw_dir: Path,
    oasis1_variant: str = "raw",
    mr_delays: dict[str, int] | None = None,
) -> dict[str, list[RawScanCandidate]]:
    """Group anatomical OASIS scans by subject while pruning masks and Analyze duplicates."""
    mr_delays = mr_delays or {}
    found: list[Path] = []
    for ext in ("*.nii.gz", "*.nii", "*.img"):
        for p in raw_dir.rglob(ext):
            if p.name.startswith((".", "._", ".tmp_")):
                continue
            rel_str = str(p.relative_to(raw_dir))
            if EXCLUDE_MASK_RE.search(rel_str):
                continue
            if p.suffix.lower() == ".img":
                if not p.with_suffix(".hdr").is_file():
                    continue
                if p.with_suffix(".nii").is_file() or p.with_suffix(".nii.gz").is_file():
                    continue
            found.append(p)

    if not found:
        return {}

    by_session: dict[str, list[Path]] = {}
    for p in sorted(set(found)):
        joined = "/".join(p.parts)
        sm = SESSION_ID_RE.search(joined)
        if sm:
            sess_key = sm.group(1)
        else:
            subm = SUBJECT_ID_RE.search(joined)
            sess_key = subm.group(1) if subm else _strip_scan_ext(p.name)
        by_session.setdefault(sess_key, []).append(p)

    by_subject: dict[str, list[RawScanCandidate]] = {}
    for sess_id, paths in sorted(by_session.items()):
        raw_sub = [p for p in paths if "RAW" in p.parts]
        subj111_sub = [p for p in paths if "SUBJ_111" in p.parts]
        t88_sub = [p for p in paths if "T88_111" in p.parts and "masked" not in p.name.lower()]

        if oasis1_variant == "raw" and raw_sub:
            chosen = raw_sub
        elif oasis1_variant == "subj111" and subj111_sub:
            chosen = subj111_sub
        elif oasis1_variant == "t88" and t88_sub:
            chosen = t88_sub
        elif raw_sub:
            chosen = raw_sub
        elif subj111_sub:
            chosen = subj111_sub
        else:
            chosen = paths

        for idx, p in enumerate(chosen, start=1):
            joined = "/".join(p.parts)
            subm = SUBJECT_ID_RE.search(joined)
            subject_id = subm.group(1) if subm else sess_id.split("_")[0]

            day_match = OASIS3_DAY_RE.search(joined)
            mr_match = OASIS_MR_VISIT_RE.search(sess_id) or OASIS_MR_VISIT_RE.search(joined)
            if sess_id in mr_delays:
                study_day = mr_delays[sess_id]
            elif day_match:
                study_day = int(day_match.group(1))
            elif mr_match:
                study_day = max(0, (int(mr_match.group(1)) - 1) * 365)
            else:
                study_day = 0

            stem = _strip_scan_ext(p.name)
            short_stem = stem[len(subject_id) :].lstrip("_") if stem.startswith(subject_id) else stem
            parent_hint = p.parent.name if p.parent.name not in {"RAW", "anat", "im", sess_id} else ""
            raw_tag = f"{parent_hint}_{short_stem}" if parent_hint and parent_hint not in short_stem else short_stem
            if len(chosen) > 1 and raw_tag == sess_id:
                raw_tag = f"{raw_tag}_s{idx}"

            by_subject.setdefault(subject_id, []).append(
                RawScanCandidate(
                    path=p,
                    subject_id=subject_id,
                    session_id=sess_id,
                    raw_study_day=study_day,
                    series_tag=_sanitize_tag(raw_tag),
                    modality_subtype=_infer_modality_subtype(joined),
                )
            )

    return by_subject


def canonicalize_to_nifti(src_path: Path, dst_nii_gz: Path) -> tuple[list[int], list[float]]:
    """Convert Analyze/NIfTI scan to clean 3D RAS+ `.nii.gz` at native resolution."""
    img = nib.load(str(src_path))
    img_ras = nib.as_closest_canonical(img)

    arr = np.asarray(img_ras.get_fdata(dtype=np.float32), dtype=np.float32)
    # OASIS-1 Analyze .img volumes carry a trailing singleton 4th axis (256, 256, 128, 1)
    while arr.ndim > 3:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D anatomical volume in {src_path}, got shape {arr.shape}.")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    zooms_raw = img_ras.header.get_zooms()[:3]
    spacing = [float(z) if float(z) > 0 else 1.0 for z in zooms_raw]
    while len(spacing) < 3:
        spacing.append(1.0)

    affine = np.asarray(img_ras.affine, dtype=np.float32)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float32)

    out_img = nib.Nifti1Image(arr, affine)
    out_img.header.set_zooms(tuple(spacing[:3]))
    out_img.set_qform(affine, code=1)
    out_img.set_sform(affine, code=1)

    # Keep `.nii.gz` suffix on temp path so nibabel infers compressed NIfTI-1 format
    tmp_nii = dst_nii_gz.parent / f".tmp_{dst_nii_gz.name}"
    nib.save(out_img, str(tmp_nii))
    tmp_nii.replace(dst_nii_gz)

    return [int(x) for x in arr.shape], [round(s, 6) for s in spacing[:3]]


def inspect_existing_nifti(nii_path: Path) -> tuple[list[int], list[float]]:
    img = nib.load(str(nii_path))
    shape = [int(x) for x in img.shape[:3]]
    zooms = [round(float(z), 6) for z in img.header.get_zooms()[:3]]
    return shape, zooms


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess OASIS 1_raw scans into RAS+ 2_preprocessed NIfTIs.")
    parser.add_argument(
        "--oasis1-variant",
        choices=["raw", "subj111", "t88"],
        default="raw",
        help="OASIS-1/2 folder choice ('raw' preserves all 3-4 repeat MPRAGE views per session).",
    )
    parser.add_argument("--max-subjects", type=int, default=None, help="Limit subjects for fast smoke checks.")
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT, help="Disk free-space floor.")
    parser.add_argument("--overwrite", action="store_true", help="Re-create existing 2_preprocessed .nii.gz files.")
    args = parser.parse_args()

    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"{RAW_DIR} does not exist. Run datasets/oasis/1_download.py first.")

    maybe_convert_dicom_dirs(RAW_DIR)
    mr_delays = load_optional_mr_delays(RAW_DIR)
    by_subject = discover_raw_scans(RAW_DIR, oasis1_variant=args.oasis1_variant, mr_delays=mr_delays)
    if not by_subject:
        raise FileNotFoundError(f"No anatomical NIfTI or Analyze (.hdr/.img) scans found in {RAW_DIR}.")

    subject_ids = sorted(by_subject)
    if args.max_subjects is not None:
        subject_ids = subject_ids[: args.max_subjects]

    PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0

    for sid in subject_ids:
        cands = sorted(by_subject[sid], key=lambda c: (c.raw_study_day, c.series_tag, str(c.path)))
        t0_day = min(c.raw_study_day for c in cands)
        t0_iso = ANCHOR_EPOCH.isoformat()

        subj_dir = PREPROC_DIR / sid
        im_dir = subj_dir / "im"
        im_dir.mkdir(parents=True, exist_ok=True)

        seen_stems: set[str] = set()
        timeline_events: list[dict[str, object]] = []

        for cand in cands:
            ensure_local_space(PREPROC_DIR, args.min_free_gb)
            rel_day = max(0, cand.raw_study_day - t0_day)
            acq_iso = (ANCHOR_EPOCH + timedelta(days=rel_day)).isoformat()

            stem = f"{acq_iso}_d+{rel_day:05d}_{cand.series_tag}"
            if stem in seen_stems:
                rep = 2
                while f"{stem}_r{rep}" in seen_stems:
                    rep += 1
                stem = f"{stem}_r{rep}"
            seen_stems.add(stem)

            out_nii = im_dir / f"{stem}.nii.gz"
            if out_nii.is_file() and not args.overwrite:
                native_shape, spacing = inspect_existing_nifti(out_nii)
                skipped += 1
            else:
                native_shape, spacing = canonicalize_to_nifti(cand.path, out_nii)
                written += 1

            timeline_events.append(
                {
                    "modality": "im",
                    "rel_path": f"im/{out_nii.name}",
                    "acq_date_iso": acq_iso,
                    "days_from_t0": rel_day,
                    "series_description": cand.series_tag,
                    "modality_subtype": cand.modality_subtype,
                    "session_id": cand.session_id,
                    "native_shape": native_shape,
                    "voxel_spacing_mm": spacing,
                    "source_raw_rel_path": str(cand.path.relative_to(RAW_DIR)),
                }
            )

        timeline_payload = {
            "dataset": "oasis",
            "subject_id": sid,
            "t0_iso": t0_iso,
            "num_events": len(timeline_events),
            "events": timeline_events,
        }
        tmp_tl = subj_dir / ".tmp_subject_timeline.json"
        tmp_tl.write_text(json.dumps(timeline_payload, indent=2) + "\n", encoding="utf-8")
        tmp_tl.replace(subj_dir / "subject_timeline.json")
        print(f"[2_preprocess] {sid}: {len(timeline_events)} RAS+ volume(s) -> {im_dir}")

    print(
        f"[DONE] OASIS 2_preprocessed ready in {PREPROC_DIR} | "
        f"subjects={len(subject_ids)} | written={written}, skipped={skipped}"
    )


if __name__ == "__main__":
    main()