#!/usr/bin/env python3
"""
data/adni/3_tensorize.py

Step 3 (2_preprocessed -> 3_tensor):
Reads per-subject `.nii.gz` volumes from `data/adni/2_preprocessed/<subject_id>/im/`,
reorients to canonical RAS+, z-scores foreground voxels, resamples to a uniform
3D grid, and writes `.pt` files to `data/adni/3_tensor/<subject_id>/im/`.

Run from repo root:
    python3 -m data.adni.3_tensorize --max-subjects 10 --dry-run
    python3 -m data.adni.3_tensorize --target-shape 128 128 128 --dtype float16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from data.utils import (
    DiskSpaceError,
    ModalityName,
    get_subject_dir,
    get_tier_dir,
    iter_subject_modality_dirs,
    save_tensor_atomic,
)

DATASET_NAME = "adni"
MODALITY: ModalityName = "im"


def strip_nii_ext(filename: str) -> str:
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    if filename.endswith(".nii"):
        return filename[:-4]
    return Path(filename).stem


def nifti_to_tensor_dict(
    nii_path: Path,
    target_shape: tuple[int, int, int],
    out_dtype: torch.dtype,
) -> dict[str, object]:
    """Load a NIfTI volume, canonicalize to RAS+, normalize foreground, and resize."""
    img = nib.load(str(nii_path))
    canonical_img = nib.as_closest_canonical(img)
    raw_arr = np.asarray(canonical_img.dataobj, dtype=np.float32)

    if raw_arr.ndim == 4:
        raw_arr = raw_arr[..., 0]
    if raw_arr.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {raw_arr.shape} in {nii_path.name}")

    raw_arr = np.nan_to_num(raw_arr, nan=0.0, posinf=0.0, neginf=0.0)
    orig_shape = tuple(int(x) for x in raw_arr.shape)
    voxel_zooms = tuple(float(z) for z in canonical_img.header.get_zooms()[:3])

    fg_mask = raw_arr > 0
    if int(fg_mask.sum()) > 100:
        fg_vals = raw_arr[fg_mask]
        lo, hi = np.percentile(fg_vals, [0.5, 99.5])
        clipped = np.clip(raw_arr, lo, hi)
        mean = float(clipped[fg_mask].mean())
        std = float(clipped[fg_mask].std()) + 1e-6
        norm_arr = np.where(fg_mask, (clipped - mean) / std, 0.0).astype(np.float32)
    else:
        mean = float(raw_arr.mean())
        std = float(raw_arr.std()) + 1e-6
        norm_arr = ((raw_arr - mean) / std).astype(np.float32)

    vol_5d = torch.from_numpy(norm_arr).unsqueeze(0).unsqueeze(0)
    resized_4d = F.interpolate(
        vol_5d,
        size=target_shape,
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)

    sidecar_json = nii_path.with_name(strip_nii_ext(nii_path.name) + ".json")
    metadata: dict[str, object] = {}
    if sidecar_json.is_file():
        try:
            metadata = json.loads(sidecar_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}

    return {
        "volume": resized_4d.to(dtype=out_dtype).contiguous(),
        "affine": torch.from_numpy(np.asarray(canonical_img.affine, dtype=np.float32)),
        "orig_shape": torch.tensor(orig_shape, dtype=torch.int32),
        "voxel_spacing_mm": torch.tensor(voxel_zooms, dtype=torch.float32),
        "series_description": str(metadata.get("SeriesDescription", strip_nii_ext(nii_path.name))),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ADNI Step 3 (2_preprocessed/<sid>/im -> 3_tensor/<sid>/im): convert .nii.gz to .pt."
    )
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=1000)
    parser.add_argument(
        "--target-shape",
        type=int,
        nargs=3,
        default=(128, 128, 128),
        metavar=("D", "H", "W"),
        help="Resampled 3D volume dimensions (default: 128 128 128).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
        help="Output tensor precision (default: float16).",
    )
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    out_dtype = dtype_map[args.dtype]
    target_shape = (args.target_shape[0], args.target_shape[1], args.target_shape[2])

    preprocessed_root = get_tier_dir(args.dataset, "2_preprocessed")
    if not preprocessed_root.is_dir():
        sys.exit(f"Error: Preprocessed directory not found: {preprocessed_root}")

    allowed = set(args.subjects) if args.subjects else None
    subjects_done = 0
    tensors_written = 0

    try:
        for sid, subj_im_dir in iter_subject_modality_dirs(args.dataset, "2_preprocessed", MODALITY):
            if subjects_done >= args.max_subjects:
                break
            if allowed is not None and sid not in allowed:
                continue

            niftis = sorted(subj_im_dir.glob("*.nii.gz"))
            if not niftis:
                continue

            out_im_dir = get_subject_dir(args.dataset, "3_tensor", sid, MODALITY)
            wrote_for_subject = 0

            for nii_path in niftis:
                stem = strip_nii_ext(nii_path.name)
                pt_path = out_im_dir / f"{stem}.pt"
                if not args.overwrite and pt_path.is_file():
                    continue

                if args.dry_run:
                    print(f"  [DRY-RUN] {nii_path} -> {pt_path} ({target_shape}, {args.dtype})")
                    wrote_for_subject += 1
                    continue

                try:
                    payload = nifti_to_tensor_dict(
                        nii_path, target_shape=target_shape, out_dtype=out_dtype
                    )
                    save_tensor_atomic(payload, pt_path, min_free_gb=args.min_free_gb)
                    wrote_for_subject += 1
                except DiskSpaceError:
                    raise
                except Exception as err:
                    print(f"  [WARN] Failed on {nii_path}: {err}", file=sys.stderr)

            if wrote_for_subject > 0:
                subjects_done += 1
                tensors_written += wrote_for_subject
                if not args.dry_run:
                    print(f"  [TENSORIZED] {sid}: {wrote_for_subject} .pt scan(s) -> {out_im_dir}")
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    action = "Would write" if args.dry_run else "Wrote"
    out_root = get_tier_dir(args.dataset, "3_tensor")
    print(
        f"\n[SUMMARY] {action} {tensors_written} .pt volume(s) across {subjects_done} subject(s) "
        f"in {out_root}/<subject_id>/{MODALITY}/."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
