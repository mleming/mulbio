#!/usr/bin/env python3
"""Stage 3 ETL: Tensorize preprocessed RSNA ICH 3D head CT NIfTI volumes into `.pt` files.

Reads `2_preprocessed/<subject_id>/im/brain/*.nii.gz` and companion `.json` sidecars,
applies CT Hounsfield windowing (`brain` 1-channel default or `multi` 3-channel
brain/subdural/bone), resamples to a uniform 3D grid (default `128x128x128`), and writes
`weights_only=True`-safe `.pt` payloads under `3_tensor/<subject_id>/im/brain/`.

Usage:
    python3 datasets/rsna_ich/3_tensorize.py --max-subjects 50
    python3 datasets/rsna_ich/3_tensorize.py --max-subjects 0 --window-mode brain --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

DATASET_DIR = Path(__file__).resolve().parent
DEFAULT_PRE_DIR = DATASET_DIR / "2_preprocessed"
DEFAULT_TENSOR_DIR = DATASET_DIR / "3_tensor"

ICH_SUBTYPES: tuple[str, ...] = (
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
)

# Standard neuroradiology CT windows: (window_level, window_width) in HU
CT_WINDOWS: dict[str, tuple[float, float]] = {
    "brain": (40.0, 80.0),
    "subdural": (80.0, 200.0),
    "bone": (600.0, 2800.0),
}


def apply_ct_window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    """Linearly map Hounsfield Units in [level - width/2, level + width/2] to [0, 1]."""
    lo = level - width / 2.0
    hi = level + width / 2.0
    clipped = np.clip(hu, lo, hi)
    return ((clipped - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def _tensorize_subject(
    task: tuple[str, str, tuple[int, int, int], str, str, bool],
) -> tuple[str, str, list[dict[str, object]]]:
    subj_dir_str, tensor_root_str, target_shape, window_mode, dtype_str, overwrite = task
    subj_dir = Path(subj_dir_str)
    subj_id = subj_dir.name
    im_in_dir = subj_dir / "im" / "brain"
    nii_files = sorted(im_in_dir.glob("*.nii.gz")) if im_in_dir.is_dir() else []
    if not nii_files:
        return subj_id, "no_volumes", []

    out_subj_dir = Path(tensor_root_str) / subj_id
    out_im_dir = out_subj_dir / "im" / "brain"
    out_im_dir.mkdir(parents=True, exist_ok=True)

    torch_dtype = torch.float16 if dtype_str == "float16" else torch.float32
    events: list[dict[str, object]] = []
    index_rows: list[dict[str, object]] = []

    for nii_path in nii_files:
        stem = nii_path.name[:-7]  # strip .nii.gz
        pt_path = out_im_dir / f"{stem}.pt"
        sidecar_path = nii_path.with_name(f"{stem}.json")
        meta = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.is_file() else {}
        rel_pt = str(pt_path.relative_to(out_subj_dir))

        if not (pt_path.is_file() and not overwrite):
            img = cast(nib.Nifti1Image, nib.load(str(nii_path)))
            hu = np.asarray(img.get_fdata(), dtype=np.float32)

            if window_mode == "multi":
                chans = [
                    apply_ct_window(hu, *CT_WINDOWS["brain"]),
                    apply_ct_window(hu, *CT_WINDOWS["subdural"]),
                    apply_ct_window(hu, *CT_WINDOWS["bone"]),
                ]
                vol_np = np.stack(chans, axis=0)  # [3, X, Y, Z]
            else:
                # Default 1-channel brain window for standard ImagingJEPA [1, D, H, W] compatibility
                vol_np = apply_ct_window(hu, *CT_WINDOWS["brain"])[None, ...]  # [1, X, Y, Z]

            # Convert to [1, C, D, H, W] for trilinear resampling
            vol_t = torch.from_numpy(vol_np).unsqueeze(0)
            vol_t = F.interpolate(vol_t, size=target_shape, mode="trilinear", align_corners=False)
            vol_t = vol_t.squeeze(0).to(dtype=torch_dtype).contiguous()

            has_labels = bool(meta.get("has_labels", False))
            raw_lbls = meta.get("ich_labels") or {}
            lbl_vec = torch.tensor(
                [float(raw_lbls.get(sub, 0.0)) for sub in ICH_SUBTYPES],
                dtype=torch.float32,
            )

            payload = {
                "volume": vol_t,
                "modality": "im",
                "sub_modality": "ct",
                "body_part": "brain",
                "window_mode": window_mode,
                "days_from_t0": float(meta.get("days_from_t0", 0.0)),
                "has_labels": has_labels,
                "ich_labels": lbl_vec,
                "ich_label_names": list(ICH_SUBTYPES),
                "study_instance_uid": str(meta.get("study_instance_uid", "")),
            }
            torch.save(payload, pt_path)

        events.append(
            {
                "modality": "im",
                "sub_modality": "ct",
                "body_part": "brain",
                "days_from_t0": float(meta.get("days_from_t0", 0.0)),
                "rel_path": rel_pt,
                "is_static": False,
            }
        )
        index_rows.append(
            {
                "dataset": "rsna_ich",
                "subject_id": subj_id,
                "modality": "im",
                "sub_modality": "ct",
                "body_part": "brain",
                "days_from_t0": float(meta.get("days_from_t0", 0.0)),
                "rel_path": f"{subj_id}/{rel_pt}",
                "is_static": False,
            }
        )

    timeline = {
        "subject_id": subj_id,
        "dataset": "rsna_ich",
        "t0_iso": None,
        "events": events,
    }
    (out_subj_dir / "subject_timeline.json").write_text(
        json.dumps(timeline, indent=2) + "\n", encoding="utf-8"
    )
    return subj_id, "ok", index_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-dir", type=Path, default=DEFAULT_PRE_DIR)
    parser.add_argument("--tensor-dir", type=Path, default=DEFAULT_TENSOR_DIR)
    parser.add_argument(
        "--target-shape",
        type=int,
        nargs=3,
        default=[128, 128, 128],
        metavar=("D", "H", "W"),
        help="Output 3D tensor spatial grid (default: 128 128 128).",
    )
    parser.add_argument(
        "--window-mode",
        choices=("brain", "multi"),
        default="brain",
        help="`brain` -> [1, D, H, W] (default, ImagingJEPA-compatible); `multi` -> [3, D, H, W] (brain/subdural/bone).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "float32"),
        default="float16",
        help="Storage dtype for saved volume tensors (default: float16).",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=0,
        help="Maximum subjects to tensorize (0 = all).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    pre_dir = args.pre_dir.expanduser().resolve()
    tensor_dir = args.tensor_dir.expanduser().resolve()
    tensor_dir.mkdir(parents=True, exist_ok=True)

    subj_dirs = sorted(p for p in pre_dir.iterdir() if p.is_dir()) if pre_dir.is_dir() else []
    if args.max_subjects > 0:
        subj_dirs = subj_dirs[: args.max_subjects]
    if not subj_dirs:
        sys.exit(f"No preprocessed subject directories found in {pre_dir}. Run 2_preprocess.py first.")

    target_shape = (int(args.target_shape[0]), int(args.target_shape[1]), int(args.target_shape[2]))
    tasks = [
        (str(sd), str(tensor_dir), target_shape, args.window_mode, args.dtype, args.overwrite)
        for sd in subj_dirs
    ]

    print(
        f"[TENSORIZE] Processing {len(tasks):,} subject(s) -> shape={target_shape}, "
        f"window_mode={args.window_mode}, dtype={args.dtype}..."
    )

    counts: dict[str, int] = defaultdict(int)
    all_rows: list[dict[str, object]] = []
    if args.workers <= 1:
        for t in tasks:
            _, status, rows = _tensorize_subject(t)
            counts[status] += 1
            all_rows.extend(rows)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_tensorize_subject, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), start=1):
                _, status, rows = fut.result()
                counts[status] += 1
                all_rows.extend(rows)
                if idx % 200 == 0 or idx == len(futs):
                    print(f"  [PROGRESS] {idx:,}/{len(futs):,} subjects tensorized: {dict(counts)}")

    if all_rows:
        index_path = tensor_dir / "tensor_index.csv"
        fieldnames = [
            "dataset",
            "subject_id",
            "modality",
            "sub_modality",
            "body_part",
            "days_from_t0",
            "rel_path",
            "is_static",
        ]
        with index_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"[OK] Wrote {index_path} ({len(all_rows):,} tensor record(s)).")

    print(f"[DONE] RSNA ICH tensorization complete: {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
