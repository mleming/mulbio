#!/usr/bin/env python3
"""
datasets/ixi/3_tensorize.py

Step 3 (`2_preprocessed` -> `3_tensor`) for IXI multi-contrast brain MRI:
  - Compiles canonical RAS+ `.nii.gz` scans from
    `datasets/ixi/2_preprocessed/<IXI###>/im/brain/` into resampled (`128^3`),
    foreground-normalized, `weights_only=True`-safe PyTorch `.pt` tensors:
        datasets/ixi/3_tensor/<IXI###>/im/brain/<YYYY-MM-DD>_d+00000_<series>.pt
        datasets/ixi/3_tensor/<IXI###>/subject_timeline.json
        datasets/ixi/3_tensor/manifest.parquet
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

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for _p in (SRC_DIR, REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mulbio.data.imaging import DEFAULT_IMAGING_BODY_PART, extract_im_body_part, normalize_body_part  # noqa: E402
from mulbio.data.utils import build_tensor_manifest  # noqa: E402
from mulbio.inputs import require_nibabel  # noqa: E402

COHORT_DIR = Path(__file__).resolve().parent
PREPROC_DIR = COHORT_DIR / "2_preprocessed"
TENSOR_DIR = COHORT_DIR / "3_tensor"

DATASET_NAME = "ixi"
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "20.0"))
TIER2_NAME_RE = re.compile(
    r"^(?P<acq_iso>\d{4}-\d{2}-\d{2}(?:T\d{4})?)_d(?P<days>[+-]\d+)_(?P<series>.+)\.nii\.gz$"
)
DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required."
        )


def _rescale_affine_for_grid(
    affine: np.ndarray,
    orig_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
) -> np.ndarray:
    scales = np.array([orig_shape[i] / float(target_shape[i]) for i in range(3)], dtype=np.float32)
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
    low = series.lower()
    subtype = "T2w" if "t2" in low else ("PD" if "_pd" in low else ("MRA" if "mra" in low else "T1w"))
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
    target_shape: tuple[int, int, int],
    out_dtype: torch.dtype,
    nib: Any,
) -> dict[str, Any]:
    img = nib.load(str(nii_path))
    arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D Tier-2 NIfTI in {nii_path}, got shape {arr.shape}.")

    orig_shape = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    rescaled_aff = _rescale_affine_for_grid(np.asarray(img.affine, dtype=np.float32), orig_shape, target_shape)

    vol = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    vol = F.interpolate(vol, size=target_shape, mode="trilinear", align_corners=False).squeeze(0)

    fg_mask = vol.abs() > 1e-5
    if int(fg_mask.sum().item()) > 64:
        fg_vals = vol[fg_mask]
        vol = torch.where(
            fg_mask,
            (vol - fg_vals.mean()) / fg_vals.std().clamp(min=1e-6),
            torch.zeros_like(vol),
        )
    else:
        vol = (vol - vol.mean()) / vol.std().clamp(min=1e-6)

    return {
        "volume": vol.to(dtype=out_dtype).contiguous(),
        "body_part": body_part,
        "affine": torch.from_numpy(rescaled_aff),
        "orig_shape": torch.tensor(orig_shape, dtype=torch.int32),
        "orig_zooms_mm": torch.tensor(zooms, dtype=torch.float32),
        "days_from_t0": torch.tensor(float(meta.get("days_from_t0", 0.0)), dtype=torch.float32),
        "acq_date_iso": str(meta.get("acq_date_iso", "2005-06-01")),
        "modality_subtype": str(meta.get("modality_subtype", "T1w")),
        "series_description": str(meta.get("series_description", "")),
        "age_years": torch.tensor(float(static_covs.get("age_years", 0.0)), dtype=torch.float32),
        "site_id": str(static_covs.get("site_id", "UNKNOWN")),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IXI Step 3 (2_preprocessed RAS+ NIfTIs -> 3_tensor .pt + manifest).")
    p.add_argument("--preproc-dir", type=Path, default=PREPROC_DIR)
    p.add_argument("--out-dir", type=Path, default=TENSOR_DIR)
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--max-subjects", type=int, default=0, help="0 = process all subjects.")
    p.add_argument("--grid-size", type=int, default=128, help="Cubic resample edge (default: 128).")
    p.add_argument("--target-shape", nargs=3, type=int, default=None, help="Optional D H W override.")
    p.add_argument("--dtype", choices=list(DTYPE_MAP), default="float16")
    p.add_argument("--body-part", type=str, default="all")
    p.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    p.add_argument("--skip-manifest", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    preproc_dir = args.preproc_dir.expanduser().resolve()
    tensor_dir = args.out_dir.expanduser().resolve()

    if not preproc_dir.is_dir():
        raise FileNotFoundError(f"IXI Tier-2 directory not found: {preproc_dir}. Run `2_preprocess.py` first.")

    subject_dirs = sorted(
        d for d in preproc_dir.iterdir() if d.is_dir() and not d.name.startswith(".") and (d / "im").is_dir()
    )
    if args.subjects:
        wanted = {s.strip().upper() for s in args.subjects}
        subject_dirs = [d for d in subject_dirs if d.name.upper() in wanted]
    if args.max_subjects and args.max_subjects > 0:
        subject_dirs = subject_dirs[: args.max_subjects]
    if not subject_dirs:
        raise FileNotFoundError(f"No IXI `<sid>/im/` directories found in {preproc_dir}.")

    target_shape = (
        (int(args.target_shape[0]), int(args.target_shape[1]), int(args.target_shape[2]))
        if args.target_shape
        else (int(args.grid_size), int(args.grid_size), int(args.grid_size))
    )
    filter_bp = None if args.body_part == "all" else normalize_body_part(args.body_part)
    out_dtype = DTYPE_MAP[args.dtype]

    if args.dry_run:
        print(
            f"[DRY-RUN] IXI 3_tensorize: {len(subject_dirs)} subject(s), "
            f"shape={target_shape}, dtype={args.dtype} -> {tensor_dir}"
        )
        return 0

    nib = require_nibabel("IXI Step 3 tensorization")
    tensor_dir.mkdir(parents=True, exist_ok=True)
    written = skipped = 0

    for subj_dir in subject_dirs:
        sid = subj_dir.name
        nii_files = sorted(
            p for p in (subj_dir / "im").rglob("*.nii.gz") if p.is_file() and not p.name.startswith((".", ".tmp_"))
        )
        if not nii_files:
            continue

        tl_data: dict[str, Any] = {}
        tl_events: dict[str, dict[str, Any]] = {}
        tl_src = subj_dir / "subject_timeline.json"
        if tl_src.is_file():
            tl_data = json.loads(tl_src.read_text(encoding="utf-8"))
            for ev in tl_data.get("events", []):
                if isinstance(ev, dict) and "rel_path" in ev:
                    tl_events[str(ev["rel_path"])] = ev
        static_covs = tl_data.get("static_covariates", {}) if isinstance(tl_data.get("static_covariates"), dict) else {}

        t3_events: list[dict[str, Any]] = []
        for nii_path in nii_files:
            ensure_local_space(tensor_dir, args.min_free_gb)
            bp, meta = parse_tier2_event(nii_path, subj_dir, tl_events)
            if filter_bp and bp != filter_bp:
                continue

            out_im_bp = tensor_dir / sid / "im" / bp
            out_im_bp.mkdir(parents=True, exist_ok=True)
            stem = nii_path.name[: -len(".nii.gz")]
            out_pt = out_im_bp / f"{stem}.pt"

            if out_pt.is_file() and not args.overwrite:
                skipped += 1
            else:
                payload = compile_nifti_to_tensor(
                    nii_path=nii_path,
                    body_part=bp,
                    meta=meta,
                    static_covs=static_covs,
                    target_shape=target_shape,
                    out_dtype=out_dtype,
                    nib=nib,
                )
                tmp_pt = out_im_bp / f".tmp_{stem}.pt"
                torch.save(payload, tmp_pt)
                tmp_pt.replace(out_pt)
                written += 1

            ev_copy = dict(meta)
            ev_copy["rel_path"] = f"im/{bp}/{out_pt.name}"
            t3_events.append(ev_copy)

        if t3_events:
            t3_subj = tensor_dir / sid
            t3_tl = {
                "dataset": DATASET_NAME,
                "subject_id": sid,
                "t0_iso": tl_data.get("t0_iso", "2005-06-01"),
                "t0_source": tl_data.get("t0_source", "ixi_study_date"),
                "date_shift_note": "",
                "modalities_present": ["im"],
                "static_covariates": static_covs,
                "censoring": {},
                "num_events": len(t3_events),
                "events": t3_events,
            }
            tmp_tl = t3_subj / ".tmp_subject_timeline.json"
            tmp_tl.write_text(json.dumps(t3_tl, indent=2) + "\n", encoding="utf-8")
            tmp_tl.replace(t3_subj / "subject_timeline.json")

    if not args.skip_manifest and tensor_dir == TENSOR_DIR and (written > 0 or skipped > 0):
        man_p = build_tensor_manifest(DATASET_NAME)
        print(f"[MANIFEST] Updated IXI tensor manifest: {man_p}")

    print(
        f"[DONE] IXI 3_tensor ready in {tensor_dir} | "
        f"subjects={len(subject_dirs)} | tensors written={written}, skipped={skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())