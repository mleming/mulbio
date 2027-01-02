#!/usr/bin/env python3
"""
datasets/abide/2_preprocess.py

Step 2 (`1_raw` -> `2_preprocessed`) for ABIDE brain neuroimaging:
  - Discovers raw ABIDE 3D/4D volumes (`.nii.gz`, `.nii`, and FreeSurfer `.mgz`) under
    `datasets/abide/1_raw/` along with `Phenotypic_V1_0b_preprocessed1.csv`.
  - Collapses 4D rs-fMRI volumes via temporal mean (if present) and canonicalizes
    orientation to RAS+ 3D NIfTI-1 (`.nii.gz`) at native spatial resolution.
  - Writes inspectable Tier-2 NIfTIs and per-subject timelines with static covariates
    (`asd_label`, `dx_group`, `age_years`, `sex`, `site_id`, `fiq`) under:
        datasets/abide/2_preprocessed/<subject_id>/im/brain/<YYYY-MM-DD>_d+00000_<series>.nii.gz
        datasets/abide/2_preprocessed/<subject_id>/subject_timeline.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from datetime import date
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
from nibabel.spatialimages import SpatialImage

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.imaging import CANONICAL_BODY_PARTS, normalize_body_part  # noqa: E402
from mulbio.data.utils import write_subject_timeline  # noqa: E402

COHORT_DIR = Path(__file__).resolve().parent
RAW_DIR = COHORT_DIR / "1_raw"
PREPROC_DIR = COHORT_DIR / "2_preprocessed"

ANCHOR_ISO = date(2000, 1, 1).isoformat()
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
EXCLUDE_MASK_RE = re.compile(
    r"(?:^|[/._-])(brainmask|func_mask|mask|seg|aparcaseg|aparc|aseg|wmparc|ribbon)(?:$|[/._-])",
    re.IGNORECASE,
)
DERIVATIVE_SUFFIX_RE = re.compile(
    r"_(brain|T1w|T1|anat_thickness|anat_t1|anat_mni|anat|func_preproc|func_mean|reorient)$",
    re.IGNORECASE,
)


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required."
        )


def _safe_float(raw: str | None, default: float = -1.0) -> float:
    if raw is None:
        return default
    s = raw.strip()
    if not s or s.lower() in {"nan", "na", "none", "-9999"}:
        return default
    try:
        val = float(s)
        return default if val <= -999.0 else val
    except ValueError:
        return default


def load_phenotypic_lookup(
    raw_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """
    Parse `Phenotypic_V1_0b_preprocessed1.csv` (or any ABIDE phenotypic CSV in `1_raw`),
    returning `(by_subject_id, sub_id_to_file_id)`.
    """
    by_sid: dict[str, dict[str, Any]] = {}
    sub_to_fid: dict[str, str] = {}

    csv_candidates = [
        raw_dir / "Phenotypic_V1_0b_preprocessed1.csv",
        *sorted(raw_dir.rglob("*Phenotypic*.csv")),
    ]
    pheno_csv = next((p for p in csv_candidates if p.is_file()), None)
    if pheno_csv is None:
        return by_sid, sub_to_fid

    with open(pheno_csv, encoding="utf-8", errors="ignore", newline="") as fh:
        for row in csv.DictReader(fh):
            fid = (row.get("FILE_ID") or "").strip()
            sub_id = (row.get("SUB_ID") or "").strip()
            key = fid if (fid and fid.lower() != "no_filename") else sub_id
            if not key:
                continue

            # ABIDE coding: DX_GROUP 1 = Autism (1.0), 2 = Control (0.0); SEX 1 = Male, 2 = Female
            dx_raw = (row.get("DX_GROUP") or "").strip()
            asd_label = 1.0 if dx_raw == "1" else (0.0 if dx_raw == "2" else -1.0)
            sex_raw = (row.get("SEX") or "").strip()
            sex_str = "M" if sex_raw == "1" else ("F" if sex_raw == "2" else "unknown")

            covs: dict[str, Any] = {
                "asd_label": asd_label,
                "dx_group": int(dx_raw) if dx_raw.isdigit() else -1,
                "age_years": round(_safe_float(row.get("AGE_AT_SCAN"), default=0.0), 4),
                "sex": sex_str,
                "site_id": (row.get("SITE_ID") or "UNKNOWN").strip(),
                "sub_id": sub_id or key,
            }
            fiq = _safe_float(row.get("FIQ"), default=-1.0)
            if fiq > 0:
                covs["fiq"] = round(fiq, 2)

            by_sid[key] = covs
            if sub_id:
                sub_to_fid[sub_id] = key
                sub_to_fid[sub_id.zfill(7)] = key

    return by_sid, sub_to_fid


def _strip_vol_ext(filename: str) -> str:
    low = filename.lower()
    for ext in (".nii.gz", ".nii", ".mgz", ".mgh"):
        if low.endswith(ext):
            return filename[: -len(ext)]
    return Path(filename).stem


def _infer_subtype(tag: str) -> str:
    low = tag.lower()
    if "func" in low or "bold" in low:
        return "BOLD_mean"
    if "thickness" in low:
        return "CorticalThickness"
    return "T1w"


def infer_subject_and_series(
    vol_path: Path,
    raw_dir: Path,
    known_fids: set[str],
    sub_to_fid: dict[str, str],
) -> tuple[str, str, str]:
    """Infer `(subject_id, series_tag, modality_subtype)` across FCP-INDI, FreeSurfer, BIDS, or LONI layouts."""
    stem = _strip_vol_ext(vol_path.name)
    rel_parts = vol_path.relative_to(raw_dir).parts

    # 1. Check directory components against known FILE_IDs (e.g. `.../CMU_a_0050642/mri/brain.mgz`)
    for part in reversed(rel_parts[:-1]):
        if part in known_fids:
            rem = stem[len(part) :].lstrip("_") if stem.startswith(part) else stem
            clean = re.sub(r"[^A-Za-z0-9._-]+", "_", rem).strip("_") or "T1w"
            return part, clean, _infer_subtype(clean)

    # 2. Prefix match filename against known FILE_IDs (e.g. `Pitt_0050003_brain.mgz`)
    for fid in sorted(known_fids, key=len, reverse=True):
        if stem == fid or stem.startswith(fid + "_"):
            rem = stem[len(fid) :].lstrip("_") or "T1w"
            clean = re.sub(r"[^A-Za-z0-9._-]+", "_", rem).strip("_") or "T1w"
            return fid, clean, _infer_subtype(clean)

    # 3. BIDS layout (`.../sub-0050003/anat/sub-0050003_T1w.nii.gz`)
    joined = "/".join(rel_parts)
    m_bids = re.search(r"sub-([A-Za-z0-9]+)", joined)
    if m_bids:
        raw_sub = m_bids.group(1)
        stripped_sub = raw_sub.lstrip("0") or raw_sub
        sid = (
            sub_to_fid.get(raw_sub) or sub_to_fid.get(stripped_sub) or f"sub-{raw_sub}"
        )
        rem = re.sub(r"^sub-[A-Za-z0-9]+_?", "", stem) or "T1w"
        clean = re.sub(r"[^A-Za-z0-9._-]+", "_", rem).strip("_") or "T1w"
        return sid, clean, _infer_subtype(clean)

    # 4. Fallback to parent folder or stripped derivative suffix
    if vol_path.parent != raw_dir and vol_path.parent.name not in {
        "volumes",
        "anat",
        "func",
        "mri",
    }:
        sid = vol_path.parent.name
        rem = stem[len(sid) :].lstrip("_") if stem.startswith(sid) else stem
    else:
        sid = DERIVATIVE_SUFFIX_RE.sub("", stem)
        rem = stem[len(sid) :].lstrip("_") or "T1w"

    clean_series = re.sub(r"[^A-Za-z0-9._-]+", "_", rem).strip("_") or "T1w"
    return sid, clean_series, _infer_subtype(clean_series)


def canonicalize_abide_volume(
    src_path: Path, dst_nii_gz: Path
) -> tuple[list[int], list[float]]:
    """Convert NIfTI or FreeSurfer MGZ volume to canonical RAS+ 3D NIfTI-1 `.nii.gz`."""
    img_ras = nib.as_closest_canonical(nib.load(str(src_path)))
    arr = np.asarray(img_ras.get_fdata(dtype=np.float32), dtype=np.float32)
    if arr.ndim == 4:
        arr = arr.mean(axis=-1)
    while arr.ndim > 3:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D/4D brain volume in {src_path}, got shape {arr.shape}."
        )
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    spacing = [
        float(z) if float(z) > 0 else 1.0 for z in img_ras.header.get_zooms()[:3]
    ]
    while len(spacing) < 3:
        spacing.append(1.0)
    affine = np.asarray(img_ras.affine, dtype=np.float32)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float32)

    out_img = nib.Nifti1Image(arr, affine)
    out_img.header.set_zooms(tuple(spacing[:3]))
    out_img.set_qform(affine, code=1)
    out_img.set_sform(affine, code=1)

    tmp_nii = dst_nii_gz.parent / f".tmp_{dst_nii_gz.name}"
    nib.save(out_img, str(tmp_nii))
    tmp_nii.replace(dst_nii_gz)
    return [int(x) for x in arr.shape], [round(s, 6) for s in spacing[:3]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess ABIDE 1_raw NIfTI/MGZ scans + phenotypic labels into 2_preprocessed/<sid>/im/brain/."
    )
    parser.add_argument("--body-part", default="brain", choices=CANONICAL_BODY_PARTS)
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Limit subjects for smoke checks.",
    )
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    body_part = normalize_body_part(args.body_part)
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(
            f"{RAW_DIR} not found. Run `python3 datasets/abide/1_download.py` first."
        )

    vol_root = RAW_DIR / "volumes"
    search_root = vol_root if vol_root.is_dir() else RAW_DIR
    raw_volumes = sorted(
        p
        for ext in ("*.nii.gz", "*.nii", "*.mgz")
        for p in search_root.rglob(ext)
        if p.is_file()
        and not p.name.startswith((".", "._", ".tmp_"))
        and not EXCLUDE_MASK_RE.search(p.relative_to(RAW_DIR).as_posix())
    )
    if not raw_volumes:
        raise FileNotFoundError(
            f"No ABIDE .nii.gz/.nii/.mgz volumes found under {RAW_DIR}. Run `1_download.py` first."
        )

    pheno_by_sid, sub_to_fid = load_phenotypic_lookup(RAW_DIR)
    known_fids = set(pheno_by_sid.keys())

    grouped: dict[str, list[tuple[Path, str, str]]] = {}
    for vol_p in raw_volumes:
        sid, series_tag, subtype = infer_subject_and_series(
            vol_p, RAW_DIR, known_fids, sub_to_fid
        )
        grouped.setdefault(sid, []).append((vol_p, series_tag, subtype))

    subject_ids = sorted(grouped)
    if args.max_subjects is not None:
        subject_ids = subject_ids[: args.max_subjects]

    PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0

    for sid in subject_ids:
        subj_dir = PREPROC_DIR / sid
        im_bp_dir = subj_dir / "im" / body_part
        im_bp_dir.mkdir(parents=True, exist_ok=True)

        covs = pheno_by_sid.get(
            sid,
            {
                "asd_label": -1.0,
                "dx_group": -1,
                "age_years": 0.0,
                "sex": "unknown",
                "site_id": "UNKNOWN",
            },
        )
        seen_stems: set[str] = set()
        events: list[dict[str, Any]] = []

        for src_p, series_tag, subtype in grouped[sid]:
            ensure_local_space(PREPROC_DIR, args.min_free_gb)
            stem = f"{ANCHOR_ISO}_d+00000_{series_tag}"
            if stem in seen_stems:
                rep = 2
                while f"{stem}_r{rep}" in seen_stems:
                    rep += 1
                stem = f"{stem}_r{rep}"
            seen_stems.add(stem)

            out_nii = im_bp_dir / f"{stem}.nii.gz"
            if out_nii.is_file() and not args.overwrite:
                # nib.load is typed as returning the base FileBasedImage; the NIfTI
                # it actually returns is a SpatialImage, which carries .shape/.header.
                img = cast(SpatialImage, nib.load(str(out_nii)))
                native_shape = [int(x) for x in img.shape[:3]]
                spacing = [round(float(z), 6) for z in img.header.get_zooms()[:3]]
                skipped += 1
            else:
                native_shape, spacing = canonicalize_abide_volume(src_p, out_nii)
                written += 1

            events.append(
                {
                    "modality": "im",
                    "body_part": body_part,
                    "rel_path": f"im/{body_part}/{out_nii.name}",
                    "acq_date_iso": ANCHOR_ISO,
                    "days_from_t0": 0,
                    "series_description": series_tag,
                    "modality_subtype": subtype,
                    "native_shape": native_shape,
                    "voxel_spacing_mm": spacing,
                    "source_raw_rel_path": src_p.relative_to(RAW_DIR).as_posix(),
                }
            )

        # Canonical fields through the shared writer: hand-rolling this payload is
        # how `t0_source`, `date_shift_note`, `modalities_present` and `censoring`
        # came to be missing here, and Tier-3 reads all of them.
        tl_path = write_subject_timeline(
            dataset="abide",
            tier="2_preprocessed",
            subject_id=sid,
            t0_iso=ANCHOR_ISO,
            t0_source="abide_synthetic_epoch",
            date_shift_note=(
                "ABIDE publishes no acquisition dates; every subject is anchored to a "
                "shared synthetic epoch and carries a zero day-offset."
            ),
            static_covariates=covs,
            censoring={},
            modalities_present=["im"],
        )
        # `events` is cohort-specific provenance the canonical schema has no slot
        # for, and `tensorize` reads it by `rel_path`, so it is added alongside.
        tl_doc = json.loads(tl_path.read_text(encoding="utf-8"))
        tl_doc["num_events"] = len(events)
        tl_doc["events"] = events
        tmp_tl = subj_dir / ".tmp_subject_timeline.json"
        tmp_tl.write_text(json.dumps(tl_doc, indent=2) + "\n", encoding="utf-8")
        tmp_tl.replace(tl_path)
        print(
            f"[2_preprocess] {sid} (asd={covs.get('asd_label')}, age={covs.get('age_years')}) -> "
            f"{len(events)} RAS+ volume(s) in {im_bp_dir}"
        )

    print(
        f"[DONE] ABIDE 2_preprocessed ready in {PREPROC_DIR} | "
        f"subjects={len(subject_ids)} | written={written}, skipped={skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
