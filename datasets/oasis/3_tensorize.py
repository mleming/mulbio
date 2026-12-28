#!/usr/bin/env python3
"""
datasets/oasis/3_tensorize.py

Converts OASIS 3D MRI scans (NIfTI .nii/.nii.gz and Analyze .hdr/.img) from
`datasets/oasis/2_preprocessed` (if populated) or directly from `datasets/oasis/1_raw`
into Tier-3 longitudinal `.pt` tensors matching the MulBio ADNI imaging schema:
    datasets/oasis/3_tensor/<subject_id>/im/<YYYY-MM-DD>_d+<NNNNN>_<series_desc>.pt
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import date, timedelta
import os
from pathlib import Path
import re
import shutil

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

COHORT_DIR = Path(__file__).resolve().parent
RAW_DIR = COHORT_DIR / "1_raw"
PREPROC_DIR = COHORT_DIR / "2_preprocessed"
TENSOR_DIR = COHORT_DIR / "3_tensor"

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
class ScanCandidate:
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


def load_optional_mr_delays(raw_dir: Path) -> dict[str, int]:
    """Load exact `MR Delay` days from any OASIS longitudinal CSV in `1_raw` if present."""
    delays: dict[str, int] = {}
    if not raw_dir.is_dir():
        return delays
    for csv_path in sorted(raw_dir.glob("*.csv")):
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


def _strip_nii_ext(name: str) -> str:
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


def discover_oasis_scans(
    source_dir: Path,
    oasis1_variant: str = "raw",
    mr_delays: dict[str, int] | None = None,
) -> dict[str, list[ScanCandidate]]:
    """Collect valid anatomical MRI volumes grouped by subject, filtering masks & duplicates."""
    mr_delays = mr_delays or {}
    all_files: list[Path] = []
    for ext in ("*.nii.gz", "*.nii", "*.img"):
        for p in source_dir.rglob(ext):
            if p.name.startswith((".", "._", ".tmp_")):
                continue
            rel_str = str(p.relative_to(source_dir))
            if EXCLUDE_MASK_RE.search(rel_str):
                continue
            # If both .nii/.nii.gz and .img exist for the exact same stem, skip Analyze .img
            if p.suffix.lower() == ".img":
                if p.with_suffix(".nii").is_file() or p.with_suffix(".nii.gz").is_file():
                    continue
            all_files.append(p)

    if not all_files:
        return {}

    # Group by session first so OASIS-1/2 RAW vs PROCESSED folders are not mixed together
    by_session: dict[str, list[Path]] = {}
    for p in sorted(set(all_files)):
        joined = "/".join(p.parts)
        sm = SESSION_ID_RE.search(joined)
        if sm:
            sess_key = sm.group(1)
        else:
            subm = SUBJECT_ID_RE.search(joined)
            sess_key = subm.group(1) if subm else _strip_nii_ext(p.name)
        by_session.setdefault(sess_key, []).append(p)

    by_subject: dict[str, list[ScanCandidate]] = {}
    for sess_id, paths in sorted(by_session.items()):
        # Filter OASIS-1 / OASIS-2 session subdirectories if both RAW and PROCESSED exist
        raw_sub = [p for p in paths if "RAW" in p.parts]
        subj111_sub = [p for p in paths if "SUBJ_111" in p.parts]
        t88_sub = [p for p in paths if "T88_111" in p.parts and "masked" not in p.name.lower()]

        if oasis1_variant == "raw" and raw_sub:
            chosen_paths = raw_sub
        elif oasis1_variant == "subj111" and subj111_sub:
            chosen_paths = subj111_sub
        elif oasis1_variant == "t88" and t88_sub:
            chosen_paths = t88_sub
        elif raw_sub:
            chosen_paths = raw_sub
        elif subj111_sub:
            chosen_paths = subj111_sub
        else:
            chosen_paths = paths

        for idx, p in enumerate(chosen_paths, start=1):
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

            stem = _strip_nii_ext(p.name)
            # Strip redundant leading subject prefix from series tag to keep filenames concise
            short_stem = stem[len(subject_id) :].lstrip("_") if stem.startswith(subject_id) else stem
            parent_hint = p.parent.name if p.parent.name not in {"RAW", "anat", "im", sess_id} else ""
            raw_tag = f"{parent_hint}_{short_stem}" if parent_hint and parent_hint not in short_stem else short_stem
            if len(chosen_paths) > 1 and raw_tag == sess_id:
                raw_tag = f"{raw_tag}_s{idx}"

            by_subject.setdefault(subject_id, []).append(
                ScanCandidate(
                    path=p,
                    subject_id=subject_id,
                    session_id=sess_id,
                    raw_study_day=study_day,
                    series_tag=_sanitize_tag(raw_tag),
                    modality_subtype=_infer_modality_subtype(joined),
                )
            )

    return by_subject


def tensorize_volume(
    cand: ScanCandidate,
    days_from_t0: int,
    acq_date_iso: str,
    grid_size: int,
    out_dtype: torch.dtype,
) -> dict[str, object]:
    """Load, canonicalize to RAS+, trilinear-resample, foreground z-score, and pack Tier-3 dict."""
    img = nib.load(str(cand.path))
    img_ras = nib.as_closest_canonical(img)

    orig_shape = tuple(int(x) for x in img_ras.shape[:3])
    zooms_raw = img_ras.header.get_zooms()[:3]
    voxel_spacing = tuple(float(z) for z in zooms_raw) + (1.0,) * max(0, 3 - len(zooms_raw))
    affine = np.asarray(img_ras.affine, dtype=np.float32)
    if affine.shape != (4, 4):
        affine = np.eye(4, dtype=np.float32)

    arr = np.asarray(img_ras.get_fdata(dtype=np.float32), dtype=np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D MRI volume in {cand.path}, got shape {arr.shape}.")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    vol = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    vol = F.interpolate(
        vol,
        size=(grid_size, grid_size, grid_size),
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)  # (1, G, G, G)

    # Z-score normalize over non-zero brain foreground so FOV air ratio doesn't shift tissue scale
    fg_mask = vol.abs() > 1e-5
    if int(fg_mask.sum().item()) > 64:
        fg_vals = vol[fg_mask]
        mean = fg_vals.mean()
        std = fg_vals.std().clamp(min=1e-6)
        vol = torch.where(fg_mask, (vol - mean) / std, torch.zeros_like(vol))
    else:
        std = vol.std().clamp(min=1e-6)
        vol = (vol - vol.mean()) / std

    return {
        "volume": vol.to(dtype=out_dtype).contiguous(),
        "affine": torch.from_numpy(affine.copy()).to(torch.float32),
        "orig_shape": torch.tensor(orig_shape, dtype=torch.long),
        "voxel_spacing_mm": torch.tensor(voxel_spacing[:3], dtype=torch.float32),
        "acq_date_iso": acq_date_iso,
        "days_from_t0": torch.tensor(float(days_from_t0), dtype=torch.float32),
        "series_description": cand.series_tag,
        "modality_subtype": cand.modality_subtype,
    }


def resolve_input_dir(source_mode: str) -> Path:
    if source_mode == "2_preprocessed":
        return PREPROC_DIR
    if source_mode == "1_raw":
        return RAW_DIR
    if PREPROC_DIR.is_dir() and (any(PREPROC_DIR.rglob("*.nii*")) or any(PREPROC_DIR.rglob("*.img"))):
        return PREPROC_DIR
    return RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Tensorize OASIS MRI scans into datasets/oasis/3_tensor.")
    parser.add_argument(
        "--source",
        choices=["auto", "1_raw", "2_preprocessed"],
        default="auto",
        help="Input tier directory (default: auto uses 2_preprocessed if populated, else 1_raw).",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=128,
        help="Isotropic cubic output resolution (default: 128 to match ADNI patch_size=16 -> 512 patches).",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16"],
        default="float32",
        help="Storage dtype for resampled 3D `volume` tensor (default: float32).",
    )
    parser.add_argument(
        "--oasis1-variant",
        choices=["raw", "subj111", "t88"],
        default="raw",
        help="Preferred scan folder for OASIS-1/2 archives ('raw' keeps 3-4 repeat MPRAGE views per visit).",
    )
    parser.add_argument("--max-subjects", type=int, default=None, help="Cap subjects for fast debug runs.")
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT, help="Disk free-space floor.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing .pt shards.")
    args = parser.parse_args()

    in_dir = resolve_input_dir(args.source)
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input directory {in_dir} not found. Run datasets/oasis/1_download.py first.")

    mr_delays = load_optional_mr_delays(RAW_DIR)
    by_subject = discover_oasis_scans(in_dir, oasis1_variant=args.oasis1_variant, mr_delays=mr_delays)
    if not by_subject:
        raise FileNotFoundError(f"No valid NIfTI or Analyze MRI volumes found under {in_dir}.")

    subject_ids = sorted(by_subject)
    if args.max_subjects is not None:
        subject_ids = subject_ids[: args.max_subjects]

    out_dtype = torch.float16 if args.dtype == "float16" else torch.float32
    TENSOR_DIR.mkdir(parents=True, exist_ok=True)

    written_scans = 0
    skipped_scans = 0
    multi_view_visits = 0
    total_visits = 0

    for sid in subject_ids:
        cands = sorted(by_subject[sid], key=lambda c: (c.raw_study_day, c.series_tag, str(c.path)))
        t0_day = min(c.raw_study_day for c in cands)
        out_im_dir = TENSOR_DIR / sid / "im"
        out_im_dir.mkdir(parents=True, exist_ok=True)

        visit_counts: dict[int, int] = {}
        seen_names: set[str] = set()

        for cand in cands:
            ensure_local_space(TENSOR_DIR, args.min_free_gb)
            rel_day = max(0, cand.raw_study_day - t0_day)
            visit_counts[rel_day] = visit_counts.get(rel_day, 0) + 1
            acq_iso = (ANCHOR_EPOCH + timedelta(days=rel_day)).isoformat()

            stem_name = f"{acq_iso}_d+{rel_day:05d}_{cand.series_tag}"
            if stem_name in seen_names:
                suffix_n = 2
                while f"{stem_name}_r{suffix_n}" in seen_names:
                    suffix_n += 1
                stem_name = f"{stem_name}_r{suffix_n}"
            seen_names.add(stem_name)

            out_pt = out_im_dir / f"{stem_name}.pt"
            if out_pt.is_file() and not args.overwrite:
                skipped_scans += 1
                continue

            payload = tensorize_volume(
                cand=cand,
                days_from_t0=rel_day,
                acq_date_iso=acq_iso,
                grid_size=args.grid_size,
                out_dtype=out_dtype,
            )
            tmp_pt = out_im_dir / f".tmp_{stem_name}.pt"
            torch.save(payload, tmp_pt)
            tmp_pt.replace(out_pt)
            written_scans += 1

        total_visits += len(visit_counts)
        multi_view_visits += sum(1 for count in visit_counts.values() if count >= 2)
        print(f"[3_tensorize] {sid}: {len(cands)} scan(s) across {len(visit_counts)} visit(s) -> {out_im_dir}")

    q_frac = (multi_view_visits / total_visits) if total_visits else 0.0
    print(
        f"[DONE] OASIS 3_tensor ready in {TENSOR_DIR} | subjects={len(subject_ids)} | "
        f"written={written_scans}, skipped={skipped_scans} | good-view visits={multi_view_visits}/{total_visits} (q={q_frac:.3f})"
    )


if __name__ == "__main__":
    main()