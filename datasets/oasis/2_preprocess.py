"""
Loads raw OASIS 3D NIfTI/Analyze MRI scans from data/raw/oasis/data/, resamples each
brain volume onto a standardized 3D cubic grid (default 64x64x64), z-score normalizes
foreground intensity, extracts 3D patches, and saves per-subject tensors to:
    data/preprocessed/im/oasis/<subject_id>/patches.pt

Usage:
    python data/raw/oasis/data/preprocess.py --grid-size 64 --patch-size 8
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from mulbio.data.imaging import extract_3d_patches

MODALITY = "im"
RAW_DATA_DIR = Path(__file__).resolve().parent
DATASET_NAME = RAW_DATA_DIR.parent.name                         # oasis
DATA_ROOT = RAW_DATA_DIR.parents[2]
PREPROCESSED_ROOT = DATA_ROOT / "preprocessed" / MODALITY / DATASET_NAME

MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))
OASIS_ID_RE = re.compile(r"(OAS\d+_\d+|OAS3\d+)")


def infer_subject_id(nifti_path: Path) -> str:
    for part in reversed(nifti_path.parts):
        m = OASIS_ID_RE.search(part)
        if m:
            return m.group(1)
    return nifti_path.stem.split(".")[0]


def preprocess_volume(nifti_path: Path, grid_size: int, patch_size: int) -> dict[str, torch.Tensor]:
    img = nib.load(str(nifti_path))
    arr = np.asarray(img.get_fdata(), dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]

    vol = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    vol = F.interpolate(vol, size=(grid_size, grid_size, grid_size), mode="trilinear", align_corners=False)

    # Z-score normalize brain foreground
    std = vol.std().clamp(min=1e-6)
    vol = (vol - vol.mean()) / std
    patches = extract_3d_patches(vol, patch_size=patch_size).squeeze(0)  # (num_patches, P^3)
    return {"patches": patches, "volume_shape": torch.tensor([grid_size, grid_size, grid_size])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess OASIS 3D MRI scans into ViT/JEPA 3D patch tensors.")
    parser.add_argument("--grid-size", type=int, default=64, help="Isotropic resampled grid size.")
    parser.add_argument("--patch-size", type=int, default=8, help="Cubic 3D patch size.")
    args = parser.parse_args()

    PREPROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    scans = sorted([*RAW_DATA_DIR.rglob("*.nii.gz"), *RAW_DATA_DIR.rglob("*.nii"), *RAW_DATA_DIR.rglob("*.img")])
    if not scans:
        raise FileNotFoundError(f"No NIfTI/Analyze scans found in {RAW_DATA_DIR}. Run download.py first.")

    processed = 0
    for scan_path in scans:
        if shutil.disk_usage(PREPROCESSED_ROOT).free / (1024**3) < MIN_LOCAL_FREE_GB:
            raise RuntimeError("Disk space guardrail triggered during OASIS preprocessing.")
        sid = infer_subject_id(scan_path)
        out_dir = PREPROCESSED_ROOT / sid
        out_file = out_dir / "patches.pt"
        if out_file.is_file():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = preprocess_volume(scan_path, grid_size=args.grid_size, patch_size=args.patch_size)
        payload["source_scan"] = scan_path.name
        tmp = out_dir / "patches.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(out_file)
        processed += 1
        print(f"[OASIS] {sid} -> {out_file} ({tuple(payload['patches'].shape)})")

    print(f"[DONE] Preprocessed {processed} OASIS subjects under {PREPROCESSED_ROOT}")


if __name__ == "__main__":
    main()
