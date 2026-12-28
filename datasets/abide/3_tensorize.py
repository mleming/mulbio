#!/usr/bin/env python3
"""
datasets/abide/3_tensorize.py

Step 3 (`2_preprocessed` -> `3_tensor`) for ABIDE brain neuroimaging:
  - Strictly compiles canonical RAS+ `.nii.gz` scans from
    `datasets/abide/2_preprocessed/<subject_id>/im/<body_part>/` into resampled,
    foreground-normalized PyTorch `.pt` tensors matching the ADNI/OASIS Tier-3 schema
    plus ABIDE phenotypic labels (`asd_label`, `age_years`, `site_id`):
        datasets/abide/3_tensor/<subject_id>/im/brain/<YYYY-MM-DD>_d+00000_<series>.pt
        datasets/abide/3_tensor/<subject_id>/subject_timeline.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.imaging import DEFAULT_IMAGING_BODY_PART, extract_im_body_part, normalize_body_part  # noqa: E402

COHORT_DIR = Path(__file__).resolve().parent
PREPROC_DIR = COHORT_DIR / "2_preprocessed"
TENSOR_DIR = COHORT_DIR / "3_tensor"

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
TIER2_NAME_RE = re.compile(
    r"^(?P<acq_iso>\d{4}-\d{2}-\d{2}(?:T\d{4})?)_d(?P<days>[+-]\d+)_(?P<series>.+)\.nii\.gz$"
)


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required.")


def _rescale_affine_for_cubic_grid(affine: np.ndarray, orig_shape: tuple[int, int, int], grid_size: int) -> np.ndarray:
    scales = np.array([s / float(grid_size) for s in orig_shape], dtype=np.float32)
    out_aff = affine.astype(np.float32).copy()
    rot_zoom = out_aff[:3, :3]
    out_aff[:3, 3] = out_aff[:3, 3] + rot_zoom @ (0.5 * (scales - 1.0))
    out_aff[:3, :3] = rot_zoom * scales[None, :]
    return out_aff


def parse_tier2_event(
    nii_path: Path,
    subj_dir: Path,
    timeline_events: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    rel_key = nii_path.relative_to(subj_dir).as_posix()
    bp = normalize_body_part(extract_im_body_part(rel_key, default=DEFAULT_IMAGING_BODY_PART))
    if rel_key in timeline_events:
        meta = dict(timeline_events[rel_key])
        meta.setdefault("body_part", bp)
        return bp, meta

    m = TIER2_NAME_RE.match(nii_path.name)
    if not m:
        raise ValueError(f"Tier-2 file {nii_path} does not match `<YYYY-MM-DD>_d+<NNNNN>_<series>.nii.gz`.")
    series = m.group("series")
    subtype = "BOLD_mean" if "func" in series.lower() else "T1w"
    return bp, {
        "body_part": bp,
        "acq_date_iso": m.group("acq_iso"),
        "days_from_t0": int(m.group("days")),
        "series_description": series,
        "modality_subtype": subtype,
    }


def compile_nifti_to_tensor(
    nii_path: Path,
    body_part: str,
    meta: dict[str, Any],
    static_covs: dict[str, Any],
    grid_size: int,
    out_dtype: torch.dtype,
) -> dict[str, Any]:
    img = nib.load(str(nii_path))
    arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D Tier-2 NIfTI in {nii_path}, got shape {arr.shape}.")

    orig_shape = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    rescaled_affine = _rescale_affine_for_cubic_grid(np.asarray(img.affine, dtype=np.float32), orig_shape, grid_size)

    vol = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    vol = F.interpolate(vol, size=(grid_size, grid_size, grid_size), mode="trilinear", align_corners=False).squeeze(0)

    fg_mask = vol.abs() > 1e-5
    if int(fg_mask.sum().item()) > 64:
        fg_vals = vol[fg_mask]
        vol = torch.where(fg_mask, (vol - fg_vals.mean()) / fg_vals.std().clamp(min=1e-6), torch.zeros_like(vol))
    else:
        vol = (vol - vol.mean()) / vol.std().clamp(min=1e-6)

    asd_val = float(static_covs.get("asd_label", -1.0))
    age_val = float(static_covs.get("age_years", 0.0))

    return {
        "volume": vol.to(dtype=out_dtype).contiguous(),
        "body_part": body_part,
        "affine": torch.from_numpy(rescaled_affine),
        "orig_shape": torch.tensor(orig_shape, dtype=torch.long),
        "voxel_spacing_mm": torch.tensor(zooms, dtype=torch.float32),
        "acq_date_iso": str(meta["acq_date_iso"]),
        "days_from_t0": torch.tensor(float(meta["days_from_t0"]), dtype=torch.float32),
        "series_description": str(meta["series_description"]),
        "modality_subtype": str(meta["modality_subtype"]),
        "asd_label": torch.tensor(asd_val, dtype=torch.float32),
        "age_years": torch.tensor(age_val, dtype=torch.float32),
        "site_id": str(static_covs.get("site_id", "UNKNOWN")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile ABIDE 2_preprocessed/<sid>/im/<body_part>/ NIfTIs into 3_tensor .pt files."
    )
    parser.add_argument("--body-part", default="all", help="Filter body_part (e.g. 'brain') or 'all'.")
    parser.add_argument(
        "--grid-size",
        type=int,
        default=128,
        help="Target cubic resolution (default: 128 to match ADNI/OASIS patch_size=16 -> 512 patches).",
    )
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if not PREPROC_DIR.is_dir():
        raise FileNotFoundError(f"{PREPROC_DIR} not found. Run `python3 datasets/abide/2_preprocess.py` first.")

    subject_dirs = sorted(
        d for d in PREPROC_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / "im").is_dir()
    )
    if not subject_dirs:
        raise FileNotFoundError(f"No `<sid>/im/` folders found in {PREPROC_DIR}. Run `2_preprocess.py` first.")
    if args.max_subjects is not None:
        subject_dirs = subject_dirs[: args.max_subjects]

    filter_bp = None if args.body_part == "all" else normalize_body_part(args.body_part)
    out_dtype = torch.float16 if args.dtype == "float16" else torch.float32
    TENSOR_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0

    for subj_dir in subject_dirs:
        sid = subj_dir.name
        nii_files = sorted(
            p for p in (subj_dir / "im").rglob("*.nii.gz")
            if p.is_file() and not p.name.startswith((".", ".tmp_"))
        )
        if not nii_files:
            continue

        tl_data: dict[str, Any] = {}
        timeline_events: dict[str, dict[str, Any]] = {}
        tl_src = subj_dir / "subject_timeline.json"
        if tl_src.is_file():
            tl_data = json.loads(tl_src.read_text(encoding="utf-8"))
            for ev in tl_data.get("events", []):
                if isinstance(ev, dict) and "rel_path" in ev:
                    timeline_events[str(ev["rel_path"])] = ev
        static_covs = tl_data.get("static_covariates", {}) if isinstance(tl_data.get("static_covariates"), dict) else {}

        tier3_events: list[dict[str, Any]] = []
        for nii_path in nii_files:
            ensure_local_space(TENSOR_DIR, args.min_free_gb)
            bp, meta = parse_tier2_event(nii_path, subj_dir, timeline_events)
            if filter_bp and bp != filter_bp:
                continue

            out_im_bp_dir = TENSOR_DIR / sid / "im" / bp
            out_im_bp_dir.mkdir(parents=True, exist_ok=True)
            stem = nii_path.name[: -len(".nii.gz")]
            out_pt = out_im_bp_dir / f"{stem}.pt"

            if out_pt.is_file() and not args.overwrite:
                skipped += 1
            else:
                payload = compile_nifti_to_tensor(
                    nii_path=nii_path,
                    body_part=bp,
                    meta=meta,
                    static_covs=static_covs,
                    grid_size=args.grid_size,
                    out_dtype=out_dtype,
                )
                tmp_pt = out_im_bp_dir / f".tmp_{stem}.pt"
                torch.save(payload, tmp_pt)
                tmp_pt.replace(out_pt)
                written += 1

            t3_ev = dict(meta)
            t3_ev["rel_path"] = f"im/{bp}/{out_pt.name}"
            tier3_events.append(t3_ev)

        if tier3_events:
            t3_subj_dir = TENSOR_DIR / sid
            t3_tl = {
                "dataset": "abide",
                "subject_id": sid,
                "t0_iso": tl_data.get("t0_iso", "2000-01-01"),
                "static_covariates": static_covs,
                "num_events": len(tier3_events),
                "events": tier3_events,
            }
            tmp_t3_tl = t3_subj_dir / ".tmp_subject_timeline.json"
            tmp_t3_tl.write_text(json.dumps(t3_tl, indent=2) + "\n", encoding="utf-8")
            tmp_t3_tl.replace(t3_subj_dir / "subject_timeline.json")
            print(f"[3_tensorize] {sid}: {len(tier3_events)} tensor(s) -> {t3_subj_dir / 'im'}")

    print(
        f"[DONE] ABIDE 3_tensor ready in {TENSOR_DIR} | "
        f"subjects={len(subject_dirs)} | written={written}, skipped={skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
