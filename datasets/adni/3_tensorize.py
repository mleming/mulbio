#!/usr/bin/env python3
"""
datasets/adni/3_tensorize.py

Step 3 (2_preprocessed -> 3_tensor) strictly for `adni`:
Automatically tensorizes all preprocessed ADNI modalities (`im` + `gen`) and
refreshes `datasets/adni/3_tensor/manifest.parquet` in a single run.

Run from repo root:
    python3 -m datasets.adni.3_tensorize --dry-run
    python3 -m datasets.adni.3_tensorize --target-shape 128 128 128 --dtype float16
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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mulbio.data.genomics_utils import run_genomics_tensorize
from mulbio.data.ehr_tab_utils import run_adni_ehr_tab_tensorize
from mulbio.data.utils import (
    DiskSpaceError,
    ModalityName,
    TEMPORAL_PREFIX_RE,
    build_tensor_manifest,
    compute_days_from_t0,
    current_rss_mb,
    format_temporal_filename,
    get_subject_dir,
    get_tier_dir,
    iter_subject_modality_dirs,
    read_subject_timeline,
    resolve_subject_limit,
    save_tensor_atomic,
    sync_tier3_timeline,
)

DATASET_NAME = "adni"
IM_MODALITY: ModalityName = "im"


def strip_nii_ext(filename: str) -> str:
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    if filename.endswith(".nii"):
        return filename[:-4]
    return Path(filename).stem


def resolve_volume_timing(
    nii_path: Path,
    metadata: dict[str, object],
    tier2_t0_iso: str | None,
) -> tuple[str, str, float, str]:
    stem = strip_nii_ext(nii_path.name)
    acq_iso = metadata.get("mulbio_acq_date_iso")
    t0_iso = tier2_t0_iso or metadata.get("mulbio_t0_iso")

    m_pref = TEMPORAL_PREFIX_RE.match(nii_path.name)
    if not isinstance(acq_iso, str) or not acq_iso:
        if m_pref:
            raw_date = m_pref.group("date")
            acq_iso = (
                f"{raw_date[:10]}T{raw_date[11:13]}:{raw_date[13:15]}:00"
                if ("T" in raw_date and len(raw_date) == 15)
                else raw_date
            )
        else:
            raise ValueError(
                f"{nii_path} lacks both a YYYY-MM-DD_d+NNNNN filename prefix and mulbio_acq_date_iso metadata. "
                "Re-run `python3 -m datasets.adni.2_preprocess --overwrite`."
            )

    if not isinstance(t0_iso, str) or not t0_iso:
        t0_iso = acq_iso

    days_val = compute_days_from_t0(acq_iso, t0_iso)

    if m_pref and metadata.get("mulbio_t0_iso") == t0_iso:
        pt_filename = f"{stem}.pt"
    else:
        desc = m_pref.group("desc") if m_pref else stem
        if desc.endswith(".nii"):
            desc = desc[:-4]
        include_hm = "T" in acq_iso and not acq_iso.endswith("T00:00:00")
        pt_filename = format_temporal_filename(
            acq_iso=acq_iso,
            t0_iso=str(t0_iso),
            descriptor=desc,
            ext=".pt",
            include_time_hm=include_hm,
        )

    return acq_iso, str(t0_iso), days_val, pt_filename


def nifti_to_tensor_dict(
    nii_path: Path,
    target_shape: tuple[int, int, int],
    out_dtype: torch.dtype,
    tier2_t0_iso: str | None,
) -> tuple[dict[str, object], str, str]:
    sidecar_json = nii_path.with_name(strip_nii_ext(nii_path.name) + ".json")
    metadata: dict[str, object] = {}
    if sidecar_json.is_file():
        try:
            metadata = json.loads(sidecar_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metadata = {}

    acq_iso, t0_iso, days_from_t0, pt_filename = resolve_volume_timing(
        nii_path=nii_path,
        metadata=metadata,
        tier2_t0_iso=tier2_t0_iso,
    )

    img = nib.load(str(nii_path))
    canonical_img = nib.as_closest_canonical(img)
    raw_arr = np.asarray(canonical_img.dataobj, dtype=np.float32)
    affine_arr = np.asarray(canonical_img.affine, dtype=np.float32).copy()
    voxel_zooms = tuple(float(z) for z in canonical_img.header.get_zooms()[:3])
    canonical_img.uncache()
    img.uncache()

    if raw_arr.ndim == 4:
        raw_arr = raw_arr[..., 0]
    if raw_arr.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {raw_arr.shape} in {nii_path.name}")

    raw_arr = np.nan_to_num(raw_arr, nan=0.0, posinf=0.0, neginf=0.0)
    orig_shape = tuple(int(x) for x in raw_arr.shape)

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

    payload: dict[str, object] = {
        "volume": resized_4d.to(dtype=out_dtype).contiguous(),
        "affine": torch.from_numpy(affine_arr),
        "orig_shape": torch.tensor(orig_shape, dtype=torch.int32),
        "voxel_spacing_mm": torch.tensor(voxel_zooms, dtype=torch.float32),
        "acq_date_iso": acq_iso,
        "days_from_t0": torch.tensor(days_from_t0, dtype=torch.float32),
        "series_description": str(metadata.get("SeriesDescription", strip_nii_ext(nii_path.name))),
        "modality_subtype": str(metadata.get("Modality", "MR")),
    }
    return payload, pt_filename, t0_iso


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ADNI Step 3 (2_preprocessed -> 3_tensor): tensorizes all ADNI imaging & genetics."
    )
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL).")
    parser.add_argument(
        "--target-shape",
        type=int,
        nargs=3,
        default=(128, 128, 128),
        metavar=("D", "H", "W"),
    )
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rebuild-grammar", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    parser.add_argument("--skip-manifest", action="store_true")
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

    preprocessed_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    if not preprocessed_root.is_dir():
        sys.exit(f"Error: ADNI Tier-2 directory not found: {preprocessed_root}")

    allowed = set(args.subjects) if args.subjects else None
    limit = resolve_subject_limit(args.max_subjects)
    im_subjects_done = 0
    im_tensors_written = 0
    gen_tensors_written = 0

    try:
        # 1. Imaging (`im`)
        for sid, subj_im_dir in iter_subject_modality_dirs(DATASET_NAME, "2_preprocessed", IM_MODALITY):
            if limit is not None and im_subjects_done >= limit:
                break
            if allowed is not None and sid not in allowed:
                continue

            niftis = sorted(subj_im_dir.glob("*.nii.gz"))
            if not niftis:
                continue

            t2_tl = read_subject_timeline(DATASET_NAME, "2_preprocessed", sid)
            t2_src = str((t2_tl or {}).get("t0_source") or "")
            tier2_t0_iso = (
                str(t2_tl["t0_iso"])
                if (t2_tl and t2_tl.get("t0_iso") and t2_src != "static_germline_cohort")
                else None
            )

            out_im_dir = get_subject_dir(DATASET_NAME, "3_tensor", sid, IM_MODALITY)
            wrote_for_subject = 0
            resolved_t0_iso: str | None = tier2_t0_iso

            for nii_path in niftis:
                expected_pt = out_im_dir / f"{strip_nii_ext(nii_path.name)}.pt"
                if not args.overwrite and expected_pt.is_file() and TEMPORAL_PREFIX_RE.match(expected_pt.name):
                    continue

                if args.dry_run:
                    print(f"  [DRY-RUN:IM] {nii_path} -> {expected_pt} ({target_shape}, {args.dtype})")
                    wrote_for_subject += 1
                    continue

                try:
                    payload, pt_filename, t0_iso = nifti_to_tensor_dict(
                        nii_path=nii_path,
                        target_shape=target_shape,
                        out_dtype=out_dtype,
                        tier2_t0_iso=tier2_t0_iso,
                    )
                    resolved_t0_iso = t0_iso
                    save_tensor_atomic(payload, out_im_dir / pt_filename, min_free_gb=args.min_free_gb)
                    wrote_for_subject += 1
                except DiskSpaceError:
                    raise
                except Exception as err:
                    print(f"  [WARN] Failed on {nii_path}: {err}", file=sys.stderr)

            if wrote_for_subject > 0:
                im_subjects_done += 1
                im_tensors_written += wrote_for_subject
                if not args.dry_run and resolved_t0_iso:
                    sync_tier3_timeline(DATASET_NAME, sid, IM_MODALITY, fallback_t0_iso=resolved_t0_iso)
                    print(
                        f"  [IM-TENSORIZED] {sid}: {wrote_for_subject} dated .pt scan(s) -> {out_im_dir} "
                        f"(RSS={current_rss_mb():.0f} MB)"
                    )

        # 2. Genomics (`gen`, automatically included whenever Tier-2 `static_variants.npz` exist)
        gen_tensors_written = run_genomics_tensorize(
            dataset=DATASET_NAME,
            subjects=args.subjects,
            max_subjects=args.max_subjects,
            seed=args.seed,
            rebuild_grammar=args.rebuild_grammar,
            min_free_gb=args.min_free_gb,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        # 3. Tabular EHR (`ehr_tab`, automatically included whenever Tier-2 `visits.npz` exist)
        ehr_tensors_written = run_adni_ehr_tab_tensorize(
            subjects=args.subjects,
            max_subjects=args.max_subjects,
            seed=args.seed,
            out_dtype=out_dtype,
            min_free_gb=args.min_free_gb,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    total_written = im_tensors_written + gen_tensors_written
    if not args.dry_run and not args.skip_manifest and total_written > 0:
        manifest_path = build_tensor_manifest(DATASET_NAME)
        print(f"[MANIFEST] Updated ADNI tensor manifest: {manifest_path}")

    action = "Would write" if args.dry_run else "Wrote"
    out_root = get_tier_dir(DATASET_NAME, "3_tensor")
    print(
        f"\n[SUMMARY] {action} {im_tensors_written:,} `im` volume(s) and {gen_tensors_written:,} `gen` tensor(s) "
        f"in {out_root}/<subject_id>/ (final RSS={current_rss_mb():.0f} MB)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
