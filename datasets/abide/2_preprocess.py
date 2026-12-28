"""
Converts downloaded ABIDE 3D NIfTI brain volumes (+ phenotypic DX_GROUP labels) from
data/raw/abide/data/ into standardized 3D patch tensors stored at:
    data/preprocessed/im/brain/abide/<subject_id>/patches.pt

Usage:
    python data/raw/abide/data/preprocess.py --grid-size 64 --patch-size 8
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from mulbio.data.imaging import extract_3d_patches

MODALITY = "im"
RAW_DATA_DIR = Path(__file__).resolve().parent
DATASET_NAME = RAW_DATA_DIR.parent.name                         # abide
DATA_ROOT = RAW_DATA_DIR.parents[2]
PREPROCESSED_ROOT = DATA_ROOT / "preprocessed" / MODALITY / "brain" / DATASET_NAME

MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))


def load_pheno_labels() -> dict[str, dict[str, float]]:
    pheno_csv = RAW_DATA_DIR / "Phenotypic_V1_0b_preprocessed1.csv"
    meta: dict[str, dict[str, float]] = {}
    if not pheno_csv.is_file():
        return meta
    with pheno_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            fid = row.get("FILE_ID", "").strip()
            if not fid or fid == "no_filename":
                continue
            # DX_GROUP: 1 = Autism, 2 = Control -> binary 1.0 vs 0.0
            dx_raw = row.get("DX_GROUP", "2").strip()
            age_raw = row.get("AGE_AT_SCAN", "0").strip()
            meta[fid] = {
                "asd_label": 1.0 if dx_raw == "1" else 0.0,
                "age_years": float(age_raw) if age_raw not in ("", "nan", "NA") else 0.0,
            }
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ABIDE NIfTI volumes into per-subject 3D patch tensors.")
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=8)
    args = parser.parse_args()

    PREPROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    vol_root = RAW_DATA_DIR / "volumes"
    niftis = sorted(vol_root.rglob("*.nii.gz")) if vol_root.is_dir() else sorted(RAW_DATA_DIR.rglob("*.nii.gz"))
    if not niftis:
        raise FileNotFoundError(f"No ABIDE .nii.gz volumes found under {RAW_DATA_DIR}. Run download.py first.")

    pheno = load_pheno_labels()
    written = 0

    for nii_path in niftis:
        if shutil.disk_usage(PREPROCESSED_ROOT).free / (1024**3) < MIN_LOCAL_FREE_GB:
            raise RuntimeError("Disk guardrail triggered during ABIDE preprocessing.")

        sid = nii_path.parent.name if nii_path.parent != RAW_DATA_DIR else nii_path.name.split("_anat")[0]
        out_dir = PREPROCESSED_ROOT / sid
        out_pt = out_dir / "patches.pt"
        if out_pt.is_file():
            continue

        img = nib.load(str(nii_path))
        arr = np.asarray(img.get_fdata(), dtype=np.float32)
        if arr.ndim == 4:
            arr = arr.mean(axis=-1)

        vol = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        vol = F.interpolate(vol, size=(args.grid_size, args.grid_size, args.grid_size), mode="trilinear", align_corners=False)
        vol = (vol - vol.mean()) / vol.std().clamp(min=1e-6)
        patches = extract_3d_patches(vol, patch_size=args.patch_size).squeeze(0)

        out_dir.mkdir(parents=True, exist_ok=True)
        info = pheno.get(sid, {"asd_label": -1.0, "age_years": 0.0})
        payload = {
            "subject_id": sid,
            "patches": patches,
            "asd_label": torch.tensor(info["asd_label"], dtype=torch.float32),
            "age_years": torch.tensor(info["age_years"], dtype=torch.float32),
        }
        tmp = out_dir / "patches.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(out_pt)
        written += 1
        print(f"[ABIDE] {sid} -> {out_pt} ({tuple(patches.shape)})")

    print(f"[DONE] Preprocessed {written} ABIDE subjects under {PREPROCESSED_ROOT}")


if __name__ == "__main__":
    main()
