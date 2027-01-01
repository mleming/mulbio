"""
mulbio/data/tensorize.py

Unified Tier-2 (`2_preprocessed/`) -> Tier-3 (`3_tensor/`) tensorization engine
shared across all MulBio cohorts.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import shutil
import struct
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from mulbio._env import install_hint
from mulbio.data.ehr_tab_vocab import (
    DEFAULT_EHR_TAB_VOCAB_SIZE,
    EHR_TAB_VOCAB_SIZE_KEY,
    resolve_ehr_feature_token_ids,
)
from mulbio.data.genomics_utils import run_genomics_tensorize
from mulbio.data.imaging import (
    DEFAULT_IMAGING_BODY_PART,
    extract_im_body_part,
    normalize_body_part,
)
from mulbio.data.utils import (
    BYTE_TOKENIZER_ID,
    SPAN_PREFIX_RE,
    TEMPORAL_PREFIX_RE,
    VALID_MODALITIES,
    DiskSpaceError,
    build_tensor_manifest,
    compute_days_from_t0,
    deterministic_train_subset,
    ensure_free_space,
    format_temporal_filename,
    get_tier_dir,
    parse_iso_timestamp,
    resolve_subject_limit,
    save_tensor_atomic,
    sync_tier3_timeline,
)
from mulbio.inputs import require_nibabel

__all__ = [
    "age_at_note",
    "AGE_TOP_CODE_YEARS",
    "build_tensorize_parser",
    "build_text_tokenizer",
    "CHEXPERT_PATHOLOGIES",
    "compile_nifti_to_tensor",
    "cxr_jpg_to_tensor_dict",
    "CXR_VIEW_TO_ID",
    "DTYPE_MAP",
    "encounter_csv_to_tensor_dict",
    "fit_leakage_free_tab_scaler",
    "format_age_prefix",
    "load_tab_feature_spec",
    "NOTE_CATEGORY_TO_ID",
    "note_json_to_tensor_dict",
    "require_tier2_temporal_name",
    "rescale_affine_for_grid",
    "run_cohort_tensorize",
    "run_tensorize_cli",
]

DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "20.0"))
AGE_TOP_CODE_YEARS: float = 90.0
DAYS_PER_YEAR: float = 365.25

NOTE_CATEGORY_TO_ID: dict[str, int] = {"discharge": 0, "radiology": 1, "ecg": 2}
CXR_VIEW_TO_ID: dict[str, int] = {"PA": 0, "AP": 1, "LATERAL": 2, "LL": 2, "UNK": 3}
CHEXPERT_PATHOLOGIES: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)

TIER2_NIFTI_NAME_RE = re.compile(
    r"^(?P<acq_iso>\d{4}-\d{2}-\d{2}(?:T\d{4})?)_d(?P<days>[+-]\d+)_(?P<series>.+)\.nii(?:\.gz)?$"
)

_NIFTI_DTYPE_MAP: dict[int, Any] = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


def _tier_root(dataset: str, tier: str, override: Path | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser().resolve()
    return get_tier_dir(dataset, tier)  # type: ignore[arg-type]


def _read_timeline_file(subj_dir: Path) -> dict[str, Any]:
    p = subj_dir / "subject_timeline.json"
    if not p.is_file():
        return {}
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _sync_subject_timeline_paths(
    dataset: str,
    sid: str,
    tier2_root: Path,
    tier3_root: Path,
    active_modalities: set[str],
    tier3_events: list[dict[str, Any]] | None = None,
    extra_covariates: Mapping[str, Any] | None = None,
    fallback_t0_iso: str | None = None,
) -> str:
    default_t2 = get_tier_dir(dataset, "2_preprocessed")
    default_t3 = get_tier_dir(dataset, "3_tensor")

    if (
        tier2_root.resolve() == default_t2.resolve()
        and tier3_root.resolve() == default_t3.resolve()
    ):
        resolved_t0 = fallback_t0_iso or "2000-01-01"
        for mod in sorted(active_modalities):
            resolved_t0 = sync_tier3_timeline(
                dataset=dataset,
                subject_id=sid,
                modality=mod,
                fallback_t0_iso=fallback_t0_iso,
                extra_covariates=dict(extra_covariates) if extra_covariates else None,
            )
        if tier3_events:
            tl_p = tier3_root / sid / "subject_timeline.json"
            if tl_p.is_file():
                data = json.loads(tl_p.read_text(encoding="utf-8"))
                data["num_events"] = len(tier3_events)
                data["events"] = tier3_events
                tmp = tl_p.parent / ".tmp_subject_timeline.json"
                tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                tmp.replace(tl_p)
        return resolved_t0

    t2_tl = _read_timeline_file(tier2_root / sid)
    t3_subj = tier3_root / sid
    t3_subj.mkdir(parents=True, exist_ok=True)
    t3_tl = _read_timeline_file(t3_subj)

    t0_candidates = [
        s
        for s in (t2_tl.get("t0_iso"), t3_tl.get("t0_iso"), fallback_t0_iso)
        if isinstance(s, str) and s
    ]
    resolved_t0 = (
        min(t0_candidates, key=lambda s: parse_iso_timestamp(s))
        if t0_candidates
        else "2000-01-01"
    )
    mods = (
        set(t2_tl.get("modalities_present") or t2_tl.get("modalities") or [])
        | set(t3_tl.get("modalities_present") or t3_tl.get("modalities") or [])
        | active_modalities
    )
    merged_covs = {
        **(t3_tl.get("static_covariates") or {}),
        **(t2_tl.get("static_covariates") or {}),
        **(dict(extra_covariates) if extra_covariates else {}),
    }
    merged_cen = {**(t3_tl.get("censoring") or {}), **(t2_tl.get("censoring") or {})}
    payload: dict[str, Any] = {
        "dataset": dataset,
        "subject_id": sid,
        "t0_iso": resolved_t0,
        "t0_source": str(
            t2_tl.get("t0_source") or t3_tl.get("t0_source") or "tier2_timeline"
        ),
        "date_shift_note": str(
            t2_tl.get("date_shift_note") or t3_tl.get("date_shift_note") or ""
        ),
        "modalities_present": sorted(mods),
        "static_covariates": merged_covs,
        "censoring": merged_cen,
    }
    if tier3_events is not None:
        payload["num_events"] = len(tier3_events)
        payload["events"] = tier3_events
    tmp = t3_subj / ".tmp_subject_timeline.json"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(t3_subj / "subject_timeline.json")
    return resolved_t0


def strip_nii_ext(filename: str) -> str:
    if filename.lower().endswith(".nii.gz"):
        return filename[:-7]
    if filename.lower().endswith(".nii"):
        return filename[:-4]
    return Path(filename).stem


def rescale_affine_for_grid(
    affine: np.ndarray,
    orig_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
) -> np.ndarray:
    scales = np.array(
        [orig_shape[i] / float(target_shape[i]) for i in range(3)], dtype=np.float32
    )
    out_aff = affine.astype(np.float32).copy()
    rot_zoom = out_aff[:3, :3]
    out_aff[:3, 3] = out_aff[:3, 3] + rot_zoom @ (0.5 * (scales - 1.0))
    out_aff[:3, :3] = rot_zoom * scales[None, :]
    return out_aff


def _infer_mri_subtype(series: str) -> str:
    low = series.lower()
    if "flair" in low:
        return "FLAIR"
    if "func" in low or "bold" in low:
        return "BOLD_mean"
    if "mra" in low:
        return "MRA"
    if "dti" in low or "dwi" in low:
        return "DTI"
    if "pd" in low.split("_") or low.endswith("_pd") or "-pd" in low:
        return "PD"
    if "t2" in low:
        return "T2w"
    return "T1w"


def require_tier2_temporal_name(path: Path, modality: str) -> None:
    """Refuse a Tier-2 file whose name does not place it in time.

    A Tier-2 filename is not decoration: `YYYY-MM-DD[THHMM]_d±NNNNN_<desc>` carries
    the acquisition date and the offset from t0, and that is what lets a re-run
    recognise an existing Tier-3 tensor as the same event rather than a stale one.
    A file outside the convention silently loses that, so it is rebuilt on every
    run and nothing ever says why.

    NIfTI volumes are checked separately by `_resolve_nifti_event_meta`, which
    also accepts a `subject_timeline.json` event or a `mulbio_acq_date_iso`
    sidecar -- a volume can carry its timestamp in three places. The files here
    carry it only in the name.

    `static_*` is exempt: a germline variant set or a per-subject aggregate has
    no acquisition time to encode. So is a span name, which covers a window
    rather than an instant.
    """
    name = path.name
    if (
        TEMPORAL_PREFIX_RE.match(name)
        or SPAN_PREFIX_RE.match(name)
        or name.startswith("static_")
    ):
        return
    raise ValueError(
        f"Tier-2 {modality} file {path} is not named to the convention. Expected "
        "`YYYY-MM-DD[THHMM]_d\u00b1NNNNN_<descriptor>`, a `YYYY-MM-DD_to_YYYY-MM-DD_<descriptor>` "
        "span, or a `static_` prefix. `2_preprocess.py` builds these with "
        "`mulbio.data.utils.format_temporal_filename`; a name outside the convention "
        "cannot be matched to an existing Tier-3 tensor, so it would be rebuilt on "
        "every run."
    )


def _resolve_nifti_event_meta(
    nii_path: Path,
    subj_dir: Path,
    timeline_lookup: Mapping[str, Mapping[str, Any]],
    tier2_t0_iso: str | None,
) -> tuple[str, dict[str, Any], str]:
    rel_key = nii_path.relative_to(subj_dir).as_posix()
    bp = normalize_body_part(
        extract_im_body_part(rel_key, default=DEFAULT_IMAGING_BODY_PART)
    )

    sidecar_json = nii_path.with_name(strip_nii_ext(nii_path.name) + ".json")
    sidecar: dict[str, Any] = {}
    if sidecar_json.is_file():
        try:
            sidecar = json.loads(sidecar_json.read_text(encoding="utf-8"))
        except Exception:
            sidecar = {}

    if rel_key in timeline_lookup:
        meta = dict(timeline_lookup[rel_key])
        meta.setdefault("body_part", bp)
        return bp, meta, f"{strip_nii_ext(nii_path.name)}.pt"

    m = TIER2_NIFTI_NAME_RE.match(nii_path.name)
    if m:
        raw_d = m.group("acq_iso")
        acq_iso = (
            f"{raw_d[:10]}T{raw_d[11:13]}:{raw_d[13:15]}:00"
            if ("T" in raw_d and len(raw_d) == 15)
            else raw_d
        )
        t0_eff = tier2_t0_iso or str(sidecar.get("mulbio_t0_iso") or "")
        days_val = (
            compute_days_from_t0(acq_iso, t0_eff)
            if t0_eff
            else float(int(m.group("days")))
        )
        series = m.group("series")
        subtype = str(sidecar.get("Modality") or _infer_mri_subtype(series))
        return (
            bp,
            {
                "body_part": bp,
                "acq_date_iso": acq_iso,
                "days_from_t0": days_val,
                "series_description": str(sidecar.get("SeriesDescription") or series),
                "modality_subtype": subtype,
            },
            f"{strip_nii_ext(nii_path.name)}.pt",
        )

    acq_side = str(sidecar.get("mulbio_acq_date_iso") or "")
    if acq_side:
        t0_eff = tier2_t0_iso or str(sidecar.get("mulbio_t0_iso") or acq_side)
        days_val = compute_days_from_t0(acq_side, t0_eff)
        stem = strip_nii_ext(nii_path.name)
        pt_name = format_temporal_filename(
            acq_iso=acq_side,
            t0_iso=t0_eff,
            descriptor=stem,
            ext=".pt",
            include_time_hm=("T" in acq_side and not acq_side.endswith("T00:00:00")),
        )
        return (
            bp,
            {
                "body_part": bp,
                "acq_date_iso": acq_side,
                "days_from_t0": days_val,
                "series_description": str(sidecar.get("SeriesDescription") or stem),
                "modality_subtype": str(
                    sidecar.get("Modality") or _infer_mri_subtype(stem)
                ),
            },
            pt_name,
        )

    raise ValueError(
        f"Tier-2 volume {nii_path} lacks both a `<YYYY-MM-DD>_d+<NNNNN>_<series>.nii.gz` prefix "
        "and `mulbio_acq_date_iso` sidecar metadata."
    )


def _reorient_axis_aligned_ras(
    arr: np.ndarray, affine: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rz = affine[:3, :3].astype(np.float64)
    norms = np.linalg.norm(rz, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    dir_cos = rz / norms[None, :]

    perm = [-1, -1, -1]
    used_in: set[int] = set()
    for world_ax in np.argsort(-np.max(np.abs(dir_cos), axis=1)):
        best_in = max(
            (j for j in range(3) if j not in used_in),
            key=lambda j: abs(dir_cos[world_ax, j]),
        )
        perm[int(world_ax)] = best_in
        used_in.add(best_in)

    inv_t = np.zeros((4, 4), dtype=np.float64)
    inv_t[3, 3] = 1.0
    out_arr = np.transpose(arr, axes=tuple(perm))

    flips = [False, False, False]
    for out_ax, in_ax in enumerate(perm):
        if dir_cos[out_ax, in_ax] < 0:
            flips[out_ax] = True
            inv_t[in_ax, out_ax] = -1.0
            inv_t[in_ax, 3] = float(arr.shape[in_ax] - 1)
        else:
            inv_t[in_ax, out_ax] = 1.0

    for ax, do_flip in enumerate(flips):
        if do_flip:
            out_arr = np.flip(out_arr, axis=ax)

    new_affine = (affine.astype(np.float64) @ inv_t).astype(np.float32)
    return np.ascontiguousarray(out_arr, dtype=np.float32), new_affine


def _load_nifti1_pure(
    nii_path: Path,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    raw_bytes = (
        gzip.decompress(nii_path.read_bytes())
        if nii_path.name.lower().endswith(".gz")
        else nii_path.read_bytes()
    )
    if len(raw_bytes) < 352:
        raise ValueError(f"NIfTI-1 file shorter than 352 bytes: {nii_path}")
    endian: Literal["<", ">"] = (
        "<" if struct.unpack_from("<i", raw_bytes, 0)[0] == 348 else ">"
    )
    if struct.unpack_from(f"{endian}i", raw_bytes, 0)[0] != 348:
        require_nibabel(f"Non-NIfTI-1 volume {nii_path.name}")

    dims = struct.unpack_from(f"{endian}8h", raw_bytes, 40)
    ndim = max(1, int(dims[0]))
    shape_f = tuple(max(1, int(d)) for d in dims[1 : 1 + ndim])
    datatype, _ = struct.unpack_from(f"{endian}hh", raw_bytes, 70)
    pixdim = struct.unpack_from(f"{endian}8f", raw_bytes, 76)
    vox_offset, scl_slope, scl_inter = struct.unpack_from(
        f"{endian}fff", raw_bytes, 108
    )
    qform_code, sform_code = struct.unpack_from(f"{endian}hh", raw_bytes, 252)

    if datatype not in _NIFTI_DTYPE_MAP:
        require_nibabel(f"NIfTI datatype {datatype} in {nii_path.name}")
    dt = np.dtype(_NIFTI_DTYPE_MAP[datatype]).newbyteorder(endian)
    count = int(math.prod(shape_f))
    off = max(352, int(vox_offset))
    arr = (
        np.frombuffer(raw_bytes, dtype=dt, count=count, offset=off)
        .reshape(shape_f, order="F")
        .astype(np.float32)
    )
    if scl_slope != 0.0 and math.isfinite(scl_slope):
        arr = arr * float(scl_slope) + (
            float(scl_inter) if math.isfinite(scl_inter) else 0.0
        )
    if arr.ndim == 4:
        arr = arr[..., 0]
    while arr.ndim > 3:
        arr = arr[..., 0]

    spacing = [
        abs(float(pixdim[i])) if abs(float(pixdim[i])) > 0 else 1.0 for i in range(1, 4)
    ]
    if sform_code > 0:
        sx = struct.unpack_from(f"{endian}4f", raw_bytes, 280)
        sy = struct.unpack_from(f"{endian}4f", raw_bytes, 296)
        sz = struct.unpack_from(f"{endian}4f", raw_bytes, 312)
        affine = np.array([sx, sy, sz, [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    elif qform_code > 0:
        qb, qc, qd, qx, qy, qz = struct.unpack_from(f"{endian}6f", raw_bytes, 256)
        qa = math.sqrt(max(0.0, 1.0 - (qb * qb + qc * qc + qd * qd)))
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        r_mat = np.array(
            [
                [
                    qa * qa + qb * qb - qc * qc - qd * qd,
                    2 * (qb * qc - qa * qd),
                    2 * (qb * qd + qa * qc),
                ],
                [
                    2 * (qb * qc + qa * qd),
                    qa * qa + qc * qc - qb * qb - qd * qd,
                    2 * (qc * qd - qa * qb),
                ],
                [
                    2 * (qb * qd - qa * qc),
                    2 * (qc * qd + qa * qb),
                    qa * qa + qd * qd - qc * qc - qb * qb,
                ],
            ],
            dtype=np.float32,
        )
        scales = np.array([spacing[0], spacing[1], spacing[2] * qfac], dtype=np.float32)
        affine = np.eye(4, dtype=np.float32)
        affine[:3, :3] = r_mat * scales[None, :]
        affine[:3, 3] = [qx, qy, qz]
    else:
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float32)

    arr_ras, aff_ras = _reorient_axis_aligned_ras(arr, affine)
    sp_ras = tuple(float(np.linalg.norm(aff_ras[:3, j])) or 1.0 for j in range(3))
    return arr_ras, aff_ras, (sp_ras[0], sp_ras[1], sp_ras[2])


def _try_nibabel() -> Any | None:
    try:
        import nibabel as nib  # type: ignore[import-not-found]

        return nib
    except ImportError:
        return None


def compile_nifti_to_tensor(
    nii_path: Path,
    body_part: str,
    meta: Mapping[str, Any],
    static_covs: Mapping[str, Any],
    target_shape: tuple[int, int, int],
    out_dtype: torch.dtype,
    nib_mod: Any | None = None,
) -> dict[str, Any]:
    nib = nib_mod if nib_mod is not None else _try_nibabel()
    if nib is not None:
        img = nib.as_closest_canonical(nib.load(str(nii_path)))
        arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
        affine = np.asarray(img.affine, dtype=np.float32).copy()
        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        img.uncache()
    else:
        arr, affine, zooms = _load_nifti1_pure(nii_path)

    if arr.ndim == 4:
        arr = arr[..., 0]
    while arr.ndim > 3:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D Tier-2 NIfTI in {nii_path}, got shape {arr.shape}."
        )

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    orig_shape = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    rescaled_aff = rescale_affine_for_grid(affine, orig_shape, target_shape)

    vol = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    vol = F.interpolate(
        vol, size=target_shape, mode="trilinear", align_corners=False
    ).squeeze(0)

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

    payload: dict[str, Any] = {
        "volume": vol.to(dtype=out_dtype).contiguous(),
        "body_part": body_part,
        "affine": torch.from_numpy(rescaled_aff),
        "orig_shape": torch.tensor(orig_shape, dtype=torch.int32),
        "voxel_spacing_mm": torch.tensor(zooms, dtype=torch.float32),
        "acq_date_iso": str(meta.get("acq_date_iso", "")),
        "days_from_t0": torch.tensor(
            float(meta.get("days_from_t0", 0.0)), dtype=torch.float32
        ),
        "series_description": str(
            meta.get("series_description", strip_nii_ext(nii_path.name))
        ),
        "modality_subtype": str(meta.get("modality_subtype", "T1w")),
    }

    if isinstance(static_covs.get("age_years"), (int, float)):
        payload["age_years"] = torch.tensor(
            float(static_covs["age_years"]), dtype=torch.float32
        )
    if isinstance(static_covs.get("asd_label"), (int, float)):
        payload["asd_label"] = torch.tensor(
            float(static_covs["asd_label"]), dtype=torch.float32
        )
    if static_covs.get("site_id"):
        payload["site_id"] = str(static_covs["site_id"])
    if meta.get("openneuro_dataset") or static_covs.get("openneuro_dataset"):
        payload["openneuro_dataset"] = str(
            meta.get("openneuro_dataset") or static_covs.get("openneuro_dataset")
        )

    return payload


def cxr_jpg_to_tensor_dict(
    jpg_path: Path,
    target_hw: tuple[int, int],
    out_dtype: torch.dtype,
    tier2_t0_iso: str | None,
    body_part: str = "chest",
) -> dict[str, Any]:
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"2D radiograph tensorization needs Pillow (`PIL`).\n{install_hint('Pillow')}"
        ) from exc

    sidecar_path = jpg_path.with_suffix(".json")
    meta: dict[str, Any] = (
        json.loads(sidecar_path.read_text(encoding="utf-8"))
        if sidecar_path.is_file()
        else {}
    )
    acq_iso = str(meta.get("mulbio_acq_date_iso") or "")
    if not acq_iso:
        m = TEMPORAL_PREFIX_RE.match(jpg_path.name)
        if not m:
            raise ValueError(f"Missing acquisition timestamp for radiograph {jpg_path}")
        raw_d = m.group("date")
        acq_iso = (
            f"{raw_d[:10]}T{raw_d[11:13]}:{raw_d[13:15]}:00" if "T" in raw_d else raw_d
        )

    t0_iso = tier2_t0_iso or str(meta.get("mulbio_t0_iso") or acq_iso)
    days_val = compute_days_from_t0(acq_iso, t0_iso)

    with Image.open(jpg_path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)

    orig_shape = (1, int(arr.shape[0]), int(arr.shape[1]))
    fg = arr > 5.0
    if int(fg.sum()) > 100:
        lo, hi = np.percentile(arr[fg], [0.5, 99.5])
        clipped = np.clip(arr, lo, hi)
        norm = (clipped - float(clipped[fg].mean())) / (float(clipped[fg].std()) + 1e-6)
    else:
        norm = (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)

    img_4d = torch.from_numpy(norm.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    resized_4d = F.interpolate(
        img_4d, size=target_hw, mode="bilinear", align_corners=False
    )

    view_str = str(meta.get("view_position", "UNK")).upper()
    payload: dict[str, Any] = {
        "volume": resized_4d.to(dtype=out_dtype).contiguous(),
        "body_part": body_part,
        "orig_shape": torch.tensor(orig_shape, dtype=torch.int32),
        "view_position_id": torch.tensor(
            CXR_VIEW_TO_ID.get(view_str, 3), dtype=torch.long
        ),
        "days_from_t0": torch.tensor(days_val, dtype=torch.float32),
        "acq_date_iso": acq_iso,
        "view_position": view_str,
        "modality_subtype": "CXR",
    }

    chex_dict = meta.get("chexpert_labels")
    if isinstance(chex_dict, dict):
        chex_vals = torch.zeros((len(CHEXPERT_PATHOLOGIES),), dtype=torch.float32)
        chex_mask = torch.zeros((len(CHEXPERT_PATHOLOGIES),), dtype=torch.bool)
        for idx, col in enumerate(CHEXPERT_PATHOLOGIES):
            if col in chex_dict and chex_dict[col] is not None:
                chex_vals[idx] = float(chex_dict[col])
                chex_mask[idx] = True
        payload["chexpert_labels"] = chex_vals
        payload["chexpert_mask"] = chex_mask

    return payload


def build_text_tokenizer(
    tokenizer_name: str,
    max_length: int,
) -> tuple[Callable[[str], tuple[torch.Tensor, torch.Tensor]], str]:
    if tokenizer_name.lower() != "byte":
        try:
            from transformers import AutoTokenizer  # type: ignore[import-not-found]

            tok = AutoTokenizer.from_pretrained(tokenizer_name)

            def _hf_encode(text: str) -> tuple[torch.Tensor, torch.Tensor]:
                enc = tok(
                    text,
                    truncation=True,
                    max_length=max_length,
                    return_attention_mask=True,
                    add_special_tokens=True,
                )
                return (
                    torch.tensor(enc["input_ids"], dtype=torch.long),
                    torch.tensor(enc["attention_mask"], dtype=torch.bool),
                )

            return _hf_encode, tokenizer_name
        except ImportError as err:
            # Do NOT silently fall back. Byte ids and wordpiece ids are both
            # `long [L]`, the trunk's embedding table is sized for the larger of
            # the two, and nothing downstream compares them - so a quiet fallback
            # produces a cohort whose notes are tokenized two incompatible ways
            # with no error at any point. `--tokenizer byte` is how you ask for
            # bytes deliberately.
            raise RuntimeError(
                f"Tokenizer {tokenizer_name!r} needs `transformers`, which is not installed "
                f"({err}).\n"
                f"{install_hint('mulbio[text]')}\n"
                "Or pass `--tokenizer byte` to use the UTF-8 byte tokenizer deliberately. "
                "Do not mix the two within a cohort: the id spaces are unrelated."
            ) from err
        except Exception as err:
            raise RuntimeError(
                f"Could not load tokenizer {tokenizer_name!r}: {err}\n"
                "Pass `--tokenizer byte` to use the UTF-8 byte tokenizer deliberately."
            ) from err

    def _byte_encode(text: str) -> tuple[torch.Tensor, torch.Tensor]:
        raw_bytes = text.encode("utf-8", errors="ignore")[: max(1, max_length - 2)]
        ids = torch.tensor([1] + [b + 4 for b in raw_bytes] + [2], dtype=torch.long)
        return ids, torch.ones_like(ids, dtype=torch.bool)

    return _byte_encode, BYTE_TOKENIZER_ID


def format_age_prefix(age_years: float | None) -> str:
    """A short age preamble to prepend to a note before tokenization.

    Clinical notes routinely open with the patient's age ("72 y/o M presenting
    with..."), so a pretrained clinical encoder has seen age-in-text extensively.
    Writing it in that idiom lets the trunk reuse that representation rather than
    having to learn a new convention, which is the advantage of putting age in the
    text over adding another numeric channel.

    Returns "" when age is unknown, so a missing value produces no prefix rather
    than a fabricated one.
    """
    if age_years is None or not (0.0 <= age_years < 130.0):
        return ""
    if age_years >= AGE_TOP_CODE_YEARS:
        # Bucketed rather than exact: the underlying value is censored.
        return f"[age {int(AGE_TOP_CODE_YEARS)}+ y] "
    # Floor, not round: age is years completed, and rounding 89.9 up to 90 would
    # also collide with the top-code bucket's own label.
    return f"[age {int(age_years)} y] "


def age_at_note(baseline_age_years: float | None, days_from_t0: float) -> float | None:
    """The subject's age when a note was written, from their baseline age at t0."""
    if baseline_age_years is None:
        return None
    return float(baseline_age_years) + float(days_from_t0) / DAYS_PER_YEAR


def note_json_to_tensor_dict(
    json_path: Path,
    encode_fn: Callable[[str], tuple[torch.Tensor, torch.Tensor]],
    tokenizer_id: str,
    tier2_t0_iso: str | None,
    baseline_age_years: float | None = None,
    age_prefix: bool = True,
) -> dict[str, Any]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    text = str(raw.get("text", "")).strip()
    acq_iso = str(raw["charttime_iso"])
    t0_iso = tier2_t0_iso or str(raw.get("t0_iso") or acq_iso)
    days_val = compute_days_from_t0(acq_iso, t0_iso)

    note_age = age_at_note(baseline_age_years, days_val) if age_prefix else None
    prefix = format_age_prefix(note_age) if age_prefix else ""
    input_ids, attention_mask = encode_fn(prefix + text)

    cat_str = str(raw.get("note_category", "discharge")).lower()
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "age_prefix": prefix or "",
        "age_prefix_enabled": bool(age_prefix),
        "age_years_at_note": (
            torch.tensor(float(note_age), dtype=torch.float32)
            if note_age is not None
            else torch.tensor(float("nan"))
        ),
        "note_category_id": torch.tensor(
            NOTE_CATEGORY_TO_ID.get(cat_str, 0), dtype=torch.long
        ),
        "days_from_t0": torch.tensor(days_val, dtype=torch.float32),
        "acq_date_iso": acq_iso,
        "note_category": cat_str,
        "tokenizer": tokenizer_id,
    }


def fit_leakage_free_tab_scaler(
    tier2_root: Path,
    train_sids: set[str],
    n_static_total: int,
    n_static_cont: int,
    n_dyn_total: int,
    n_dyn_cont: int,
) -> dict[str, np.ndarray]:
    st_sum = np.zeros(n_static_total, dtype=np.float64)
    st_sq = np.zeros(n_static_total, dtype=np.float64)
    st_cnt = np.zeros(n_static_total, dtype=np.int64)

    dy_sum = np.zeros(n_dyn_total, dtype=np.float64)
    dy_sq = np.zeros(n_dyn_total, dtype=np.float64)
    dy_cnt = np.zeros(n_dyn_total, dtype=np.int64)

    for sid in sorted(train_sids):
        ehr_dir = tier2_root / sid / "ehr_tab"
        st_file = ehr_dir / "static.npz"
        vi_file = ehr_dir / "visits.npz"
        if n_static_total > 0 and st_file.is_file():
            with np.load(st_file) as st_npz:
                sv = st_npz["values"].astype(np.float64)
                sm = st_npz["obs_mask"].astype(bool) & np.isfinite(sv)
                st_sum[sm] += sv[sm]
                st_sq[sm] += sv[sm] ** 2
                st_cnt[sm] += 1
        if vi_file.is_file():
            with np.load(vi_file) as vi_npz:
                vv = vi_npz["values"].astype(np.float64)
                vm = (vi_npz["obs_mask"] > 0) & np.isfinite(vv)
                vv_clean = np.where(vm, vv, 0.0)
                dy_sum += vv_clean.sum(axis=0)
                dy_sq += (vv_clean**2).sum(axis=0)
                dy_cnt += vm.sum(axis=0)

    st_mean = np.zeros(n_static_total, dtype=np.float32)
    st_std = np.ones(n_static_total, dtype=np.float32)
    for j in range(n_static_cont):
        if st_cnt[j] > 0:
            mean_j = st_sum[j] / st_cnt[j]
            var_j = max(0.0, (st_sq[j] / st_cnt[j]) - (mean_j**2))
            st_mean[j] = float(mean_j)
            st_std[j] = float(max(math.sqrt(var_j), 1e-3)) if var_j > 1e-6 else 1.0

    dy_mean = np.zeros(n_dyn_total, dtype=np.float32)
    dy_std = np.ones(n_dyn_total, dtype=np.float32)
    for j in range(n_dyn_cont):
        if dy_cnt[j] > 0:
            mean_j = dy_sum[j] / dy_cnt[j]
            var_j = max(0.0, (dy_sq[j] / dy_cnt[j]) - (mean_j**2))
            dy_mean[j] = float(mean_j)
            dy_std[j] = float(max(math.sqrt(var_j), 1e-3)) if var_j > 1e-6 else 1.0

    return {
        "static_mean": st_mean,
        "static_std": st_std,
        "dynamic_mean": dy_mean,
        "dynamic_std": dy_std,
        "dynamic_obs_count": dy_cnt,
    }


def _standardize_tab_matrix(
    raw_vals: np.ndarray,
    obs_mask: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    z_clip: float,
    n_cont: int,
) -> np.ndarray:
    clean = np.where(obs_mask & np.isfinite(raw_vals), raw_vals, 0.0).astype(np.float32)
    out = np.zeros_like(clean, dtype=np.float32)
    if clean.ndim == 1:
        z_cont = (clean[:n_cont] - mean[:n_cont]) / std[:n_cont]
        out[:n_cont] = np.where(
            obs_mask[:n_cont], np.clip(z_cont, -z_clip, z_clip), 0.0
        )
        out[n_cont:] = np.where(obs_mask[n_cont:], clean[n_cont:], 0.0)
    else:
        z_cont = (clean[:, :n_cont] - mean[None, :n_cont]) / std[None, :n_cont]
        out[:, :n_cont] = np.where(
            obs_mask[:, :n_cont], np.clip(z_cont, -z_clip, z_clip), 0.0
        )
        out[:, n_cont:] = np.where(obs_mask[:, n_cont:], clean[:, n_cont:], 0.0)
    return out


def _format_icu_prefix(acq_iso: str, days_val: float) -> str:
    date_part = acq_iso[:10]
    hhmm = acq_iso[11:13] + acq_iso[14:16] if len(acq_iso) >= 16 else "0000"
    day_int = int(round(days_val))
    sign = "+" if day_int >= 0 else "-"
    return f"{date_part}T{hhmm}_d{sign}{abs(day_int):05d}"


def load_tab_feature_spec(
    tier2_root: Path,
) -> tuple[dict[str, int], torch.Tensor, torch.Tensor]:
    spec_path = tier2_root / "ehr_tab_feature_spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing {spec_path}; run `2_preprocess.py` first.")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    features = spec.get("features", [])
    if not features:
        raise ValueError(f"{spec_path} contains 0 features.")

    feat_to_idx: dict[str, int] = {}
    means: list[float] = []
    stds: list[float] = []
    for idx, item in enumerate(features):
        feat_to_idx[str(item["feature_key"])] = idx
        means.append(float(item.get("mean", 0.0)))
        std_val = float(item.get("std", 1.0))
        stds.append(std_val if std_val > 1e-6 else 1.0)

    return (
        feat_to_idx,
        torch.tensor(means, dtype=torch.float32),
        torch.tensor(stds, dtype=torch.float32),
    )


def encounter_csv_to_tensor_dict(
    csv_path: Path,
    feat_to_idx: Mapping[str, int],
    feat_means: torch.Tensor,
    feat_stds: torch.Tensor,
    bin_hours: float,
    max_time_bins: int,
    out_dtype: torch.dtype,
    tier2_t0_iso: str | None,
    feature_names: Sequence[str] | None = None,
    feature_token_ids: torch.Tensor | None = None,
) -> dict[str, Any] | None:
    num_features = len(feat_to_idx)
    bin_days = max(1e-4, bin_hours / 24.0)

    parsed_rows: list[tuple[str, float, int, float]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fkey = (row.get("feature_key") or "").strip()
            if fkey not in feat_to_idx:
                continue
            try:
                val = float(row["valuenum"])
                ts_iso = row["charttime_iso"].strip()
                d_val = (
                    compute_days_from_t0(ts_iso, tier2_t0_iso)
                    if tier2_t0_iso
                    else float(row.get("days_from_t0") or 0.0)
                )
            except (KeyError, ValueError):
                continue
            parsed_rows.append((ts_iso, d_val, feat_to_idx[fkey], val))

    if not parsed_rows:
        return None

    parsed_rows.sort(key=lambda r: r[1])
    acq_iso = parsed_rows[0][0]
    enc_start_day = parsed_rows[0][1]

    bins_accum: dict[int, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    bin_timestamps: dict[int, list[float]] = defaultdict(list)
    for _, d_val, f_idx, val in parsed_rows:
        # Floor with a tolerance, not bare `//`. Day offsets come from parsed ISO
        # timestamps, so an exact bin boundary lands a few ulp below it: at
        # `bin_hours=1.0`, `0.08333333333333326 // 0.041666666666666664` is 1, not
        # 2. That silently averaged readings an hour apart into one bin and left
        # the bin after it empty, which showed up as nothing worse than a slightly
        # shorter series. 1e-6 of a bin is 3.6 ms at hourly resolution -- far below
        # any real charting interval, and well above double-precision drift.
        b_id = int(math.floor(max(0.0, d_val - enc_start_day) / bin_days + 1e-6))
        bins_accum[b_id][f_idx].append(val)
        bin_timestamps[b_id].append(d_val)

    occupied_bins = sorted(bins_accum.keys())[-max_time_bins:]
    t_steps = len(occupied_bins)

    values = torch.zeros((t_steps, num_features), dtype=torch.float32)
    obs_mask = torch.zeros((t_steps, num_features), dtype=torch.bool)
    step_days = torch.zeros((t_steps,), dtype=torch.float32)

    for step_i, b_id in enumerate(occupied_bins):
        step_days[step_i] = sum(bin_timestamps[b_id]) / len(bin_timestamps[b_id])
        for f_idx, vals in bins_accum[b_id].items():
            mean_obs = sum(vals) / len(vals)
            z_val = (mean_obs - float(feat_means[f_idx])) / float(feat_stds[f_idx])
            values[step_i, f_idx] = max(-10.0, min(10.0, z_val))
            obs_mask[step_i, f_idx] = True

    out_dict: dict[str, Any] = {
        "values": values.to(dtype=out_dtype).contiguous(),
        "obs_mask": obs_mask.contiguous(),
        "step_days_from_t0": step_days,
        "days_from_t0": torch.tensor(enc_start_day, dtype=torch.float32),
        "acq_date_iso": acq_iso,
    }
    if feature_names is not None:
        out_dict["feature_names"] = tuple(feature_names)
    if feature_token_ids is not None:
        out_dict["feature_token_ids"] = feature_token_ids.clone()
        out_dict[EHR_TAB_VOCAB_SIZE_KEY] = DEFAULT_EHR_TAB_VOCAB_SIZE
    return out_dict


def _compile_icu_npz_ehr_tab(
    *,
    dataset: str,
    tier2_root: Path,
    tier3_root: Path,
    target_sids: list[str],
    all_npz_sids: list[str],
    seed: int,
    shard_mode: str,
    z_clip: float,
    out_dtype: torch.dtype,
    rebuild_scaler: bool,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> tuple[int, int]:
    schema = json.loads(
        (tier2_root / "ehr_tab_schema.json").read_text(encoding="utf-8")
    )
    static_feat_names = tuple(str(x) for x in schema["static_feature_names"])
    dyn_feat_names = tuple(str(x) for x in schema["dynamic_feature_names"])
    static_token_ids = resolve_ehr_feature_token_ids(static_feat_names, dataset=dataset)
    dyn_token_ids = resolve_ehr_feature_token_ids(dyn_feat_names, dataset=dataset)
    n_static_cont = int(schema["static_continuous_count"])
    n_dyn_cont = int(schema["dynamic_continuous_count"])
    bin_hours = float(schema.get("bin_hours", 1.0))

    if dry_run:
        print(
            f"[DRY-RUN:{dataset}:ehr_tab] Would fit leakage-free scaler across {len(all_npz_sids):,} subjects "
            f"and compile {len(target_sids):,} subject(s) -> {tier3_root}/<sid>/ehr_tab/ (mode={shard_mode})."
        )
        return len(target_sids), len(target_sids)

    tier3_root.mkdir(parents=True, exist_ok=True)
    scaler_pt_path = tier3_root / "ehr_tab_scaler.pt"

    if scaler_pt_path.is_file() and not rebuild_scaler:
        sc = torch.load(scaler_pt_path, map_location="cpu", weights_only=True)
        st_mean, st_std = sc["static_mean"].numpy(), sc["static_std"].numpy()
        dy_mean, dy_std = sc["dynamic_mean"].numpy(), sc["dynamic_std"].numpy()
    else:
        train_sids = deterministic_train_subset(
            all_npz_sids, dataset, seed=seed, train_ratio=0.8, tier_root=tier3_root
        )
        stats = fit_leakage_free_tab_scaler(
            tier2_root=tier2_root,
            train_sids=train_sids,
            n_static_total=len(static_feat_names),
            n_static_cont=n_static_cont,
            n_dyn_total=len(dyn_feat_names),
            n_dyn_cont=n_dyn_cont,
        )
        st_mean, st_std = stats["static_mean"], stats["static_std"]
        dy_mean, dy_std = stats["dynamic_mean"], stats["dynamic_std"]
        save_tensor_atomic(
            {
                "dataset": dataset,
                "seed": int(seed),
                "num_train_subjects": len(train_sids),
                "bin_hours": bin_hours,
                "static_feature_names": static_feat_names,
                "dynamic_feature_names": dyn_feat_names,
                "static_mean": torch.from_numpy(st_mean.copy()),
                "static_std": torch.from_numpy(st_std.copy()),
                "dynamic_mean": torch.from_numpy(dy_mean.copy()),
                "dynamic_std": torch.from_numpy(dy_std.copy()),
            },
            scaler_pt_path,
            min_free_gb=min_free_gb,
        )

    written_subjects = written_shards = 0
    for sid in target_sids:
        in_dir = tier2_root / sid / "ehr_tab"
        if (
            not (in_dir / "visits.npz").is_file()
            or not (in_dir / "static.npz").is_file()
        ):
            continue
        out_dir = tier3_root / sid / "ehr_tab"

        if not overwrite and out_dir.is_dir():
            has_dyn = any(
                p.is_file() and not p.name.startswith((".", "static_"))
                for p in out_dir.glob("*.pt")
            )
            if has_dyn and (out_dir / "static_ehr_tab.pt").is_file():
                continue

        if overwrite and out_dir.is_dir():
            for old_pt in out_dir.glob("*.pt"):
                old_pt.unlink(missing_ok=True)

        with np.load(in_dir / "static.npz") as st_npz:
            st_vals_raw = st_npz["values"]
            st_mask = st_npz["obs_mask"].astype(bool)
        with np.load(in_dir / "visits.npz") as vi_npz:
            vi_vals_raw = vi_npz["values"]
            vi_mask = vi_npz["obs_mask"].astype(bool)
            vi_cnt = vi_npz["obs_count"].astype(np.int32)
            vi_days = vi_npz["days_from_t0"].astype(np.float32)
            vi_stays = vi_npz["stay_ids"].astype(np.int64)
            vi_dates = [str(x) for x in vi_npz["acq_dates_iso"].tolist()]

        if vi_vals_raw.shape[0] == 0:
            continue

        st_z = _standardize_tab_matrix(
            st_vals_raw, st_mask, st_mean, st_std, z_clip, n_static_cont
        )
        vi_z = _standardize_tab_matrix(
            vi_vals_raw, vi_mask, dy_mean, dy_std, z_clip, n_dyn_cont
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        save_tensor_atomic(
            {
                "is_static": True,
                "values": torch.from_numpy(st_z).to(dtype=out_dtype),
                "obs_mask": torch.from_numpy(st_mask.copy()),
                "feature_names": static_feat_names,
                "feature_token_ids": static_token_ids.clone(),
                EHR_TAB_VOCAB_SIZE_KEY: DEFAULT_EHR_TAB_VOCAB_SIZE,
            },
            out_dir / "static_ehr_tab.pt",
            min_free_gb=min_free_gb,
        )

        if shard_mode == "bin":
            for b_i in range(vi_z.shape[0]):
                d_val = float(vi_days[b_i])
                acq_iso = vi_dates[b_i]
                stay_id = int(vi_stays[b_i])
                prefix = _format_icu_prefix(acq_iso, d_val)
                save_tensor_atomic(
                    {
                        "values": torch.from_numpy(vi_z[b_i].copy()).to(
                            dtype=out_dtype
                        ),
                        "obs_mask": torch.from_numpy(vi_mask[b_i].copy()),
                        "obs_count": torch.from_numpy(vi_cnt[b_i].copy()),
                        "days_from_t0": torch.tensor(d_val, dtype=torch.float32),
                        "acq_date_iso": acq_iso,
                        "stay_id": str(stay_id),
                        "bin_hours": bin_hours,
                        "feature_names": dyn_feat_names,
                        "feature_token_ids": dyn_token_ids.clone(),
                        EHR_TAB_VOCAB_SIZE_KEY: DEFAULT_EHR_TAB_VOCAB_SIZE,
                    },
                    out_dir / f"{prefix}_stay{stay_id}_b{b_i:04d}.pt",
                    min_free_gb=min_free_gb,
                )
                written_shards += 1
        else:
            for s_ord, stay_id in enumerate(dict.fromkeys(vi_stays.tolist())):
                idx_mask = vi_stays == stay_id
                stay_days = vi_days[idx_mask]
                stay_dates = [
                    d for d, m in zip(vi_dates, idx_mask.tolist(), strict=True) if m
                ]
                d0 = float(stay_days[0])
                acq0 = stay_dates[0]
                prefix = _format_icu_prefix(acq0, d0)
                save_tensor_atomic(
                    {
                        "values": torch.from_numpy(vi_z[idx_mask].copy()).to(
                            dtype=out_dtype
                        ),
                        "obs_mask": torch.from_numpy(vi_mask[idx_mask].copy()),
                        "obs_count": torch.from_numpy(vi_cnt[idx_mask].copy()),
                        "days_from_t0": torch.tensor(d0, dtype=torch.float32),
                        "bin_days_from_t0": torch.from_numpy(stay_days.copy()),
                        "acq_date_iso": acq0,
                        "acq_dates_iso": tuple(stay_dates),
                        "stay_id": str(int(stay_id)),
                        "bin_hours": bin_hours,
                        "feature_names": dyn_feat_names,
                        "feature_token_ids": dyn_token_ids.clone(),
                        EHR_TAB_VOCAB_SIZE_KEY: DEFAULT_EHR_TAB_VOCAB_SIZE,
                    },
                    out_dir / f"{prefix}_stay{int(stay_id)}_s{s_ord:02d}.pt",
                    min_free_gb=min_free_gb,
                )
                written_shards += 1

        _sync_subject_timeline_paths(
            dataset=dataset,
            sid=sid,
            tier2_root=tier2_root,
            tier3_root=tier3_root,
            active_modalities={"ehr_tab"},
            extra_covariates={
                "num_ehr_bins": int(vi_z.shape[0]),
                "shard_mode": shard_mode,
            },
        )
        written_subjects += 1

    return written_subjects, written_shards


def _compile_visits_only_npz_ehr_tab(
    *,
    dataset: str,
    tier2_root: Path,
    tier3_root: Path,
    target_sids: list[str],
    all_visit_sids: list[str],
    seed: int,
    z_clip: float,
    out_dtype: torch.dtype,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> int:
    if dry_run:
        print(
            f"[DRY-RUN:{dataset}:ehr_tab] Would z-score (train-only) and write {len(target_sids):,} "
            f"`visits.pt` tensor(s) under {tier3_root}/<sid>/ehr_tab/"
        )
        return len(target_sids)

    feat_schema_path = tier2_root / "ehr_tab_features.json"
    feature_names: list[str] = (
        list(
            json.loads(feat_schema_path.read_text(encoding="utf-8")).get(
                "feature_names", []
            )
        )
        if feat_schema_path.is_file()
        else []
    )
    sample_npz = tier2_root / all_visit_sids[0] / "ehr_tab" / "visits.npz"
    with np.load(sample_npz) as s_data:
        n_feat = int(s_data["values"].shape[1])

    train_sids = deterministic_train_subset(
        all_visit_sids, dataset, seed=seed, train_ratio=0.8, tier_root=tier3_root
    )
    stats = fit_leakage_free_tab_scaler(
        tier2_root=tier2_root,
        train_sids=train_sids,
        n_static_total=0,
        n_static_cont=0,
        n_dyn_total=n_feat,
        n_dyn_cont=n_feat,
    )
    mean, std = stats["dynamic_mean"], stats["dynamic_std"]

    tier3_root.mkdir(parents=True, exist_ok=True)
    save_tensor_atomic(
        {
            "mean": torch.from_numpy(mean.copy()),
            "std": torch.from_numpy(std.copy()),
            "obs_count": torch.from_numpy(
                stats["dynamic_obs_count"].astype(np.float64)
            ),
            "feature_names": feature_names,
        },
        tier3_root / "ehr_tab_train_stats.pt",
        min_free_gb=min_free_gb,
    )

    written = 0
    for sid in target_sids:
        npz_p = tier2_root / sid / "ehr_tab" / "visits.npz"
        if not npz_p.is_file():
            continue
        out_dir = tier3_root / sid / "ehr_tab"
        pt_path = out_dir / "visits.pt"
        if not overwrite and pt_path.is_file():
            continue

        with np.load(npz_p) as data:
            dates_iso = [str(x) for x in data["dates_iso"].tolist()]
            vals = data["values"].astype(np.float32)
            mask = data["obs_mask"] > 0
            t0_arr = data["t0_iso"].tolist() if "t0_iso" in data else [""]

        tl = _read_timeline_file(tier2_root / sid)
        t0_iso = str(
            tl.get("t0_iso")
            or (t0_arr[0] if t0_arr else "")
            or (dates_iso[0] if dates_iso else "")
        )
        z_vals = _standardize_tab_matrix(vals, mask, mean, std, z_clip, n_feat)
        days = np.array(
            [
                (
                    0.0
                    if d.startswith("1900-01-01") or not t0_iso
                    else compute_days_from_t0(d, t0_iso)
                )
                for d in dates_iso
            ],
            dtype=np.float32,
        )
        save_tensor_atomic(
            {
                "values": torch.from_numpy(z_vals).to(dtype=out_dtype).contiguous(),
                "obs_mask": torch.from_numpy(mask.astype(np.float32))
                .to(dtype=out_dtype)
                .contiguous(),
                "days_from_t0": torch.from_numpy(days),
                "acq_dates_iso": dates_iso,
                "feature_names": feature_names,
                "feature_token_ids": resolve_ehr_feature_token_ids(
                    feature_names, dataset=dataset
                ),
                EHR_TAB_VOCAB_SIZE_KEY: DEFAULT_EHR_TAB_VOCAB_SIZE,
            },
            pt_path,
            min_free_gb=min_free_gb,
        )
        _sync_subject_timeline_paths(
            dataset=dataset,
            sid=sid,
            tier2_root=tier2_root,
            tier3_root=tier3_root,
            active_modalities={"ehr_tab"},
            fallback_t0_iso=t0_iso or None,
        )
        written += 1

    return written


def _resolve_reference_grammar(spec: str) -> Path:
    cand = Path(spec).expanduser()
    if cand.is_file():
        return cand.resolve()
    if cand.is_dir() and (cand / "gen_haplotype_grammar.json").is_file():
        return (cand / "gen_haplotype_grammar.json").resolve()
    cohort_grammar = (
        get_tier_dir(spec.strip(), "2_preprocessed") / "gen_haplotype_grammar.json"
    )
    if cohort_grammar.is_file():
        return cohort_grammar.resolve()
    raise FileNotFoundError(
        f"Could not locate `gen_haplotype_grammar.json` from --grammar-from={spec!r} "
        f"(checked path and datasets/{spec}/2_preprocessed/gen_haplotype_grammar.json)."
    )


@dataclass(frozen=True)
class _CohortPlan:
    """Everything `run_cohort_tensorize` resolves before any tensor is written.

    Pulled out of the run function so the selection rules -- which subjects, which
    modalities, which body part, which dtypes -- can be read, and tested, without
    the four hundred lines of writing that follow them.
    """

    tier2_root: Path
    tier3_root: Path
    out_dt: torch.dtype
    eff_tab_dt: torch.dtype
    vol_shape: tuple[int, int, int]
    filter_bp: str | None
    req_mods: set[str]
    all_subj_dirs: list[Path]
    prefixes: tuple[str, ...]
    target_dirs: list[Path]
    target_sids: list[str]


def _resolve_cohort_plan(
    *,
    dataset: str,
    preproc_dir: Path | None,
    out_dir: Path | None,
    modalities: Sequence[str] | None,
    subjects: Sequence[str] | None,
    subject_prefixes: Sequence[str] | None,
    max_subjects: int | None,
    dtype: str,
    tab_dtype: str | None,
    grid_size: int,
    target_shape: tuple[int, int, int] | None,
    body_part: str,
) -> _CohortPlan:
    """Resolve roots, dtypes and the subject selection for one cohort run."""
    tier2_root = _tier_root(dataset, "2_preprocessed", preproc_dir)
    tier3_root = _tier_root(dataset, "3_tensor", out_dir)
    if not tier2_root.is_dir():
        raise FileNotFoundError(
            f"Tier-2 directory not found for {dataset!r}: {tier2_root}. Run `2_preprocess.py` first."
        )

    out_dt = DTYPE_MAP[dtype]
    eff_tab_dt = DTYPE_MAP[tab_dtype] if tab_dtype else out_dt
    vol_shape = (
        (int(target_shape[0]), int(target_shape[1]), int(target_shape[2]))
        if target_shape is not None
        else (int(grid_size), int(grid_size), int(grid_size))
    )
    filter_bp = None if body_part == "all" else normalize_body_part(body_part)
    req_mods = set(modalities) if modalities else set(VALID_MODALITIES)

    all_subj_dirs = sorted(
        d for d in tier2_root.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    prefixes = tuple(
        f"{p.strip().lower().rstrip('_')}_"
        for p in (subject_prefixes or ())
        if p.strip()
    )
    if prefixes:
        all_subj_dirs = [
            d for d in all_subj_dirs if d.name.lower().startswith(prefixes)
        ]

    allowed_exact = (
        {str(s).strip() for s in subjects if str(s).strip()} if subjects else None
    )
    allowed_upper = {s.upper() for s in allowed_exact} if allowed_exact else None
    if allowed_exact is not None:
        filtered_dirs = [
            d
            for d in all_subj_dirs
            if (d.name in allowed_exact or d.name.upper() in (allowed_upper or set()))
        ]
    else:
        filtered_dirs = all_subj_dirs

    limit = resolve_subject_limit(max_subjects)
    target_dirs = filtered_dirs[:limit] if limit is not None else filtered_dirs
    target_sids = [d.name for d in target_dirs]

    return _CohortPlan(
        tier2_root=tier2_root,
        tier3_root=tier3_root,
        out_dt=out_dt,
        eff_tab_dt=eff_tab_dt,
        vol_shape=vol_shape,
        filter_bp=filter_bp,
        req_mods=req_mods,
        all_subj_dirs=all_subj_dirs,
        prefixes=prefixes,
        target_dirs=target_dirs,
        target_sids=target_sids,
    )

def _tensorize_subject_niftis(
    *,
    niftis: Sequence[Path],
    subj_dir: Path,
    im_dir: Path,
    sid: str,
    tier3_root: Path,
    tl_lookup: Mapping[str, dict[str, Any]],
    t2_t0: str | None,
    static_covs: Mapping[str, Any],
    filter_bp: str | None,
    vol_shape: tuple[int, int, int],
    out_dt: torch.dtype,
    nib_mod: Any | None,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> tuple[int, list[dict[str, Any]], bool, Any | None]:
    """Write one subject's 3D volumes.

    Returns `(written, tier3_events, touched, nib_mod)`. `nib_mod` is threaded
    through rather than imported per subject: `_try_nibabel` is the slow part and
    a cohort run calls this once per subject.

    `touched` is not `written > 0`: a subject whose tensors already exist is
    untouched by this run but still needs its Tier-3 timeline kept in step.
    """
    written = 0
    t3_events: list[dict[str, Any]] = []
    subj_touched = False
    for nii_path in niftis:
        bp, meta, pt_name = _resolve_nifti_event_meta(
            nii_path, subj_dir, tl_lookup, t2_t0
        )
        if filter_bp and bp != filter_bp:
            continue
        is_flat_im = nii_path.parent == im_dir
        out_im_target = (
            (tier3_root / sid / "im")
            if is_flat_im
            else (tier3_root / sid / "im" / bp)
        )
        out_pt = out_im_target / pt_name

        if out_pt.is_file() and not overwrite:
            subj_touched = True
        elif dry_run:
            written += 1
            subj_touched = True
        else:
            if nib_mod is None:
                nib_mod = _try_nibabel()
            ensure_free_space(
                tier3_root, extra_bytes=8 * (1024**2), min_free_gb=min_free_gb
            )
            payload = compile_nifti_to_tensor(
                nii_path=nii_path,
                body_part=bp,
                meta=meta,
                static_covs=static_covs,
                target_shape=vol_shape,
                out_dtype=out_dt,
                nib_mod=nib_mod,
            )
            save_tensor_atomic(payload, out_pt, min_free_gb=min_free_gb)
            written += 1
            subj_touched = True

        ev_copy = dict(meta)
        ev_copy["rel_path"] = out_pt.relative_to(tier3_root / sid).as_posix()
        t3_events.append(ev_copy)
    return written, t3_events, subj_touched, nib_mod


def _tensorize_subject_radiographs(
    *,
    radiographs: Sequence[Path],
    subj_dir: Path,
    im_dir: Path,
    sid: str,
    tier3_root: Path,
    t2_t0: str | None,
    filter_bp: str | None,
    cxr_size: tuple[int, int],
    out_dt: torch.dtype,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> tuple[int, bool]:
    """Write one subject's 2D radiographs. Returns `(written, touched)`."""
    written = 0
    subj_touched = False
    for jpg_path in radiographs:
        require_tier2_temporal_name(jpg_path, "im")
        rel_j = jpg_path.relative_to(subj_dir).as_posix()
        bp = normalize_body_part(
            extract_im_body_part(rel_j, default="chest")
            if jpg_path.parent != im_dir
            else "chest"
        )
        if filter_bp and bp != filter_bp:
            continue
        out_pt = tier3_root / sid / "im" / bp / f"{jpg_path.stem}.pt"
        if out_pt.is_file() and not overwrite:
            subj_touched = True
            continue
        if dry_run:
            written += 1
            subj_touched = True
        else:
            im_payload = cxr_jpg_to_tensor_dict(
                jpg_path, cxr_size, out_dt, t2_t0, body_part=bp
            )
            save_tensor_atomic(im_payload, out_pt, min_free_gb=min_free_gb)
            written += 1
            subj_touched = True
    return written, subj_touched


def _tensorize_imaging(
    *,
    dataset: str,
    tier2_root: Path,
    tier3_root: Path,
    target_dirs: Sequence[Path],
    filter_bp: str | None,
    vol_shape: tuple[int, int, int],
    out_dt: torch.dtype,
    cxr_size: tuple[int, int],
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> int:
    """Write Tier-3 imaging tensors for each selected subject.

    Handles both imaging readers: 3D NIfTI volumes, which keep the Tier-2 flat or
    per-body-part layout they were found in, and 2D radiographs, which are always
    filed under their body part. Returns the number of tensors written.
    """
    written = 0
    nib_mod: Any | None = None
    for subj_dir in target_dirs:
        im_dir = subj_dir / "im"
        if not im_dir.is_dir():
            continue
        sid = subj_dir.name
        tl_data = _read_timeline_file(subj_dir)
        t2_src = str(tl_data.get("t0_source") or "")
        t2_t0 = (
            str(tl_data["t0_iso"])
            if (tl_data.get("t0_iso") and t2_src != "static_germline_cohort")
            else None
        )
        static_covs = (
            tl_data.get("static_covariates", {})
            if isinstance(tl_data.get("static_covariates"), dict)
            else {}
        )
        tl_lookup: dict[str, dict[str, Any]] = {}
        for ev in tl_data.get("events", []):
            if isinstance(ev, dict) and "rel_path" in ev:
                tl_lookup[str(ev["rel_path"])] = ev

        niftis = sorted(
            p
            for p in im_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith((".", ".tmp_"))
            and p.name.lower().endswith((".nii.gz", ".nii"))
        )
        radiographs = sorted(
            p
            for p in im_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith((".", ".tmp_"))
            and p.name.lower().endswith((".jpg", ".jpeg", ".png"))
        )

        n_written, t3_events, nii_touched, nib_mod = _tensorize_subject_niftis(
            niftis=niftis,
            subj_dir=subj_dir,
            im_dir=im_dir,
            sid=sid,
            tier3_root=tier3_root,
            tl_lookup=tl_lookup,
            t2_t0=t2_t0,
            static_covs=static_covs,
            filter_bp=filter_bp,
            vol_shape=vol_shape,
            out_dt=out_dt,
            nib_mod=nib_mod,
            min_free_gb=min_free_gb,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        c_written, cxr_touched = _tensorize_subject_radiographs(
            radiographs=radiographs,
            subj_dir=subj_dir,
            im_dir=im_dir,
            sid=sid,
            tier3_root=tier3_root,
            t2_t0=t2_t0,
            filter_bp=filter_bp,
            cxr_size=cxr_size,
            out_dt=out_dt,
            min_free_gb=min_free_gb,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        written += n_written + c_written
        subj_touched = nii_touched or cxr_touched

        if subj_touched and not dry_run:
            fallback_t0 = (
                str(t3_events[0]["acq_date_iso"])
                if (not t2_t0 and t3_events)
                else t2_t0
            )
            _sync_subject_timeline_paths(
                dataset=dataset,
                sid=sid,
                tier2_root=tier2_root,
                tier3_root=tier3_root,
                active_modalities={"im"},
                tier3_events=t3_events or None,
                fallback_t0_iso=fallback_t0,
            )
    return written

def _tensorize_ehr_tab(
    *,
    dataset: str,
    tier2_root: Path,
    tier3_root: Path,
    target_dirs: Sequence[Path],
    target_sids: list[str],
    all_subj_dirs: Sequence[Path],
    seed: int,
    shard_mode: str,
    bin_hours: float,
    max_time_bins: int,
    z_clip: float,
    eff_tab_dt: torch.dtype,
    rebuild_scaler: bool,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> int:
    """Dispatch to whichever tabular arm this cohort's Tier-2 layout calls for.

    Three mutually exclusive arms, chosen by which schema file sits at the Tier-2
    root: ICU-style `visits.npz` + `static.npz` behind `ehr_tab_schema.json`,
    per-encounter CSVs behind `ehr_tab_feature_spec.json`, and visits-only
    `visits.npz` when neither is present. They normalise differently, so the
    choice is not cosmetic. Returns the number of tensors written.
    """
    written = 0
    if (tier2_root / "ehr_tab_schema.json").is_file():
        all_icu_sids = [
            d.name
            for d in all_subj_dirs
            if (d / "ehr_tab" / "visits.npz").is_file()
            and (d / "ehr_tab" / "static.npz").is_file()
        ]
        if all_icu_sids:
            _, n_shards = _compile_icu_npz_ehr_tab(
                dataset=dataset,
                tier2_root=tier2_root,
                tier3_root=tier3_root,
                target_sids=target_sids,
                all_npz_sids=all_icu_sids,
                seed=seed,
                shard_mode=shard_mode,
                z_clip=z_clip,
                out_dtype=eff_tab_dt,
                rebuild_scaler=rebuild_scaler,
                min_free_gb=min_free_gb,
                overwrite=overwrite,
                dry_run=dry_run,
            )
            written += n_shards

    elif (tier2_root / "ehr_tab_feature_spec.json").is_file():
        feat_to_idx, feat_means, feat_stds = load_tab_feature_spec(tier2_root)
        _spec_raw = json.loads((tier2_root / "ehr_tab_feature_spec.json").read_text(encoding="utf-8"))
        mimic_feat_names = tuple(str(it["feature_key"]) for it in _spec_raw.get("features", []))
        _mimic_labels = {str(it["feature_key"]): str(it.get("label", "")) for it in _spec_raw.get("features", [])}
        mimic_feat_token_ids = resolve_ehr_feature_token_ids(
            mimic_feat_names, dataset=dataset, labels=_mimic_labels
        )
        for subj_dir in target_dirs:
            t2_tab_dir = subj_dir / "ehr_tab"
            if not t2_tab_dir.is_dir():
                continue
            sid = subj_dir.name
            tl_data = _read_timeline_file(subj_dir)
            t2_t0 = str(tl_data["t0_iso"]) if tl_data.get("t0_iso") else None
            out_tab_dir = tier3_root / sid / "ehr_tab"
            wrote_subj = False
            for c_path in sorted(t2_tab_dir.glob("*.csv")):
                if c_path.name.startswith((".", ".tmp_")):
                    continue
                require_tier2_temporal_name(c_path, "ehr_tab")
                pt_path = out_tab_dir / f"{c_path.stem}.pt"
                if (
                    not overwrite
                    and pt_path.is_file()
                    and TEMPORAL_PREFIX_RE.match(pt_path.name)
                ):
                    continue
                if dry_run:
                    written += 1
                    wrote_subj = True
                else:
                    tab_payload = encounter_csv_to_tensor_dict(
                        c_path,
                        feat_to_idx,
                        feat_means,
                        feat_stds,
                        bin_hours,
                        max_time_bins,
                        eff_tab_dt,
                        t2_t0,
                        feature_names=mimic_feat_names,
                        feature_token_ids=mimic_feat_token_ids,
                    )
                    if tab_payload is not None:
                        save_tensor_atomic(
                            tab_payload, pt_path, min_free_gb=min_free_gb
                        )
                        written += 1
                        wrote_subj = True
            if wrote_subj and not dry_run:
                _sync_subject_timeline_paths(
                    dataset=dataset,
                    sid=sid,
                    tier2_root=tier2_root,
                    tier3_root=tier3_root,
                    active_modalities={"ehr_tab"},
                    fallback_t0_iso=t2_t0,
                )
    else:
        all_visit_sids = [
            d.name
            for d in all_subj_dirs
            if (d / "ehr_tab" / "visits.npz").is_file()
        ]
        if all_visit_sids:
            written += _compile_visits_only_npz_ehr_tab(
                dataset=dataset,
                tier2_root=tier2_root,
                tier3_root=tier3_root,
                target_sids=target_sids,
                all_visit_sids=all_visit_sids,
                seed=seed,
                z_clip=z_clip,
                out_dtype=eff_tab_dt,
                min_free_gb=min_free_gb,
                overwrite=overwrite,
                dry_run=dry_run,
            )
    return written

def _tensorize_ehr_txt(
    *,
    dataset: str,
    tier2_root: Path,
    tier3_root: Path,
    target_dirs: Sequence[Path],
    tokenizer: str,
    max_seq_len: int,
    age_prefix: bool,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> int:
    """Tokenize each subject's Tier-2 notes into Tier-3 tensors.

    The tokenizer is built once for the whole cohort rather than per subject: it
    is the expensive part, and mixing two tokenizers within a cohort produces
    notes whose id spaces are unrelated. Returns the number of tensors written.
    """
    written = 0
    txt_dirs = [
        d
        for d in target_dirs
        if (d / "ehr_txt").is_dir() and any((d / "ehr_txt").glob("*.json"))
    ]
    if txt_dirs:
        encode_fn: Callable[[str], tuple[torch.Tensor, torch.Tensor]] | None = None
        tokenizer_id = ""
        if not dry_run:
            encode_fn, tokenizer_id = build_text_tokenizer(tokenizer, max_seq_len)

        for subj_dir in txt_dirs:
            sid = subj_dir.name
            tl_data = _read_timeline_file(subj_dir)
            t2_t0 = str(tl_data["t0_iso"]) if tl_data.get("t0_iso") else None
            covs = tl_data.get("static_covariates") or {}
            raw_age = (
                covs.get("anchor_age")
                if covs.get("anchor_age") is not None
                else covs.get("age_years")
            )
            try:
                baseline_age = float(raw_age) if raw_age is not None else None
            except (TypeError, ValueError):
                baseline_age = None

            out_txt_dir = tier3_root / sid / "ehr_txt"
            wrote_txt = False
            for j_path in sorted((subj_dir / "ehr_txt").glob("*.json")):
                if j_path.name.startswith((".", ".tmp_")):
                    continue
                require_tier2_temporal_name(j_path, "ehr_txt")
                pt_path = out_txt_dir / f"{j_path.stem}.pt"
                if (
                    not overwrite
                    and pt_path.is_file()
                    and TEMPORAL_PREFIX_RE.match(pt_path.name)
                ):
                    continue
                if dry_run:
                    written += 1
                    wrote_txt = True
                else:
                    assert encode_fn is not None
                    note_payload = note_json_to_tensor_dict(
                        j_path,
                        encode_fn,
                        tokenizer_id,
                        t2_t0,
                        baseline_age_years=baseline_age,
                        age_prefix=age_prefix,
                    )
                    save_tensor_atomic(
                        note_payload, pt_path, min_free_gb=min_free_gb
                    )
                    written += 1
                    wrote_txt = True

            if wrote_txt and not dry_run:
                _sync_subject_timeline_paths(
                    dataset=dataset,
                    sid=sid,
                    tier2_root=tier2_root,
                    tier3_root=tier3_root,
                    active_modalities={"ehr_txt"},
                    fallback_t0_iso=t2_t0,
                )
    return written

def _ensure_variant_annotations(
    *,
    dataset: str,
    tier2_root: Path,
    annotate_cadd: Path | str | None,
    annotate_spec: Path | None,
    genome_build: str | None,
    overwrite: bool,
    dry_run: bool,
) -> None:
    """Build `ntv3_deltas.pt` from annotation tables, if sources were given.

    This runs here rather than in `2_preprocess.py` because the annotation tables
    are not part of a cohort's download -- they are fetched separately and may not
    exist when preprocessing runs.

    Without the file the trunk embeds every rare variant as
    `rare_set_token + ntv3_proj(0)`, and `ntv3_proj` opens with a LayerNorm, so
    that is the layer's own bias: one constant shared by every rare variant in the
    cohort. The run is still valid, so this only warns -- but it warns, because
    the previous behaviour was to proceed in silence.
    """
    out_path = tier2_root / "ntv3_deltas.pt"
    if annotate_cadd is None and annotate_spec is None:
        if not out_path.is_file():
            print(
                f"[ANNOTATE:{dataset}] no {out_path.name}: every rare variant will "
                "share one embedding, because the ID-free stream has no functional "
                "vector to carry. Pass --annotate-cadd / --annotate-spec, or run "
                "scripts/annotate_variants.py."
            )
        return

    if out_path.is_file() and not overwrite:
        print(f"[ANNOTATE:{dataset}] {out_path} exists; pass --overwrite to rebuild.")
        return

    catalog = tier2_root / "unique_variants.tsv.gz"
    if not catalog.is_file():
        raise FileNotFoundError(
            f"--annotate-* was given but there is no variant catalog at {catalog}. "
            "Run the genomics preprocess for this cohort first."
        )
    if not genome_build:
        raise ValueError(
            "--annotate-* requires --genome-build. Annotation tables are build-"
            "specific, and a mismatch produces plausible, wrong scores rather than "
            "an error."
        )
    if dry_run:
        print(f"[DRY-RUN:{dataset}] would annotate {catalog} -> {out_path}")
        return

    from mulbio.data.variant_annotation import (
        annotate_catalog,
        build_variant_feature_lookup,
        check_hit_rates,
        ensure_cadd_table,
        load_source_specs,
        load_variant_catalog,
        standardize_features,
        write_sidecar,
    )

    sources = []
    if annotate_cadd is not None:
        sources.append(
            ensure_cadd_table(
                annotate_cadd,
                genome_build=genome_build,
                catalog_path=catalog,
            )
        )
    if annotate_spec is not None:
        sources.extend(load_source_specs(annotate_spec))

    cat = load_variant_catalog(catalog)
    result = annotate_catalog(cat, sources)
    problems = check_hit_rates(result)
    if problems:
        raise RuntimeError(
            "refusing to write variant annotations: "
            + "; ".join(problems)
            + ". Writing a near-empty table would look exactly like a cohort with "
            "no annotations."
        )
    features, stats = standardize_features(result.features, result.feature_names)
    lookup = build_variant_feature_lookup(cat, features)
    tmp = out_path.parent / f".tmp_{out_path.name}"
    torch.save(lookup, tmp)
    tmp.replace(out_path)
    write_sidecar(
        out_path.with_suffix(".json"),
        dataset=dataset,
        build=genome_build,
        result=result,
        stats=stats,
        sources=sources,
        written=len(lookup),
    )
    print(
        f"[ANNOTATE:{dataset}] wrote {len(lookup):,} variant vectors "
        f"({len(result.feature_names)} dims) -> {out_path}"
    )


def _tensorize_gen(
    *,
    dataset: str,
    tier2_root: Path,
    tier3_root: Path,
    target_dirs: Sequence[Path],
    target_sids: list[str],
    subjects: Sequence[str] | None,
    prefixes: tuple[str, ...],
    max_subjects: int | None,
    seed: int,
    window_bp: int,
    min_common_count: int,
    max_merges_per_window: int,
    ntv3_dim: int,
    genomic_window_size: int,
    log_every_subjects: int,
    grammar_from: str | None,
    rebuild_grammar: bool,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> int:
    """Fit or adopt the Set-BPE grammar, then encode each subject's variants.

    Unlike the other three, this delegates to `run_genomics_tensorize`, which
    resolves its own cohort paths; what happens here is grammar selection and the
    Tier-3 timeline sync afterwards. Returns the number of tensors written.
    """
    written = 0
    has_gen = any(
        (d / "gen" / "static_variants.npz").is_file() for d in target_dirs
    )
    if has_gen:
        eff_rebuild_grammar = bool(rebuild_grammar)
        if grammar_from:
            ref_grammar = _resolve_reference_grammar(grammar_from)
            dst_grammar = tier2_root / "gen_haplotype_grammar.json"
            if not dry_run and ref_grammar != dst_grammar.resolve():
                shutil.copy2(ref_grammar, dst_grammar)
                print(
                    f"[GRAMMAR:{dataset}] Copied shared haplotype grammar: {ref_grammar} -> {dst_grammar}"
                )
            eff_rebuild_grammar = False

        gen_subjects = (
            list(subjects) if subjects else (target_sids if prefixes else None)
        )
        gen_written = run_genomics_tensorize(
            dataset=dataset,
            subjects=gen_subjects,
            max_subjects=(
                0 if (gen_subjects is not None) else int(max_subjects or 0)
            ),
            seed=seed,
            window_bp=window_bp,
            min_common_count=min_common_count,
            max_merges_per_window=max_merges_per_window,
            ntv3_dim=ntv3_dim,
            genomic_window_size=genomic_window_size,
            log_every_subjects=log_every_subjects,
            rebuild_grammar=eff_rebuild_grammar,
            min_free_gb=min_free_gb,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        written += gen_written
        if not dry_run and tier3_root.is_dir():
            for s_dir in sorted(tier3_root.iterdir()):
                if (
                    s_dir.is_dir()
                    and not s_dir.name.startswith(".")
                    and (s_dir / "gen").is_dir()
                ):
                    _sync_subject_timeline_paths(
                        dataset=dataset,
                        sid=s_dir.name,
                        tier2_root=tier2_root,
                        tier3_root=tier3_root,
                        active_modalities={"gen"},
                    )
    return written

def _finalize_cohort_run(
    *,
    dataset: str,
    tier3_root: Path,
    counts: dict[str, int],
    skip_manifest: bool,
    dry_run: bool,
) -> None:
    """Rebuild the Tier-3 manifest where one is due, then report the run.

    The manifest is only rebuilt when Tier-3 is the cohort's default location: a
    run redirected elsewhere with `out_dir` must not overwrite the real cohort's
    index with a partial one.
    """
    default_t3 = get_tier_dir(dataset, "3_tensor")
    if (
        not dry_run
        and not skip_manifest
        and tier3_root.resolve() == default_t3.resolve()
        and tier3_root.is_dir()
        and (sum(counts.values()) > 0 or any(tier3_root.rglob("*.pt")))
    ):
        man_path = build_tensor_manifest(dataset)
        print(f"[MANIFEST:{dataset}] Updated Tier-3 tensor manifest: {man_path}")

    action = "Would write" if dry_run else "Wrote"
    active_summary = (
        ", ".join(f"{k}={v:,}" for k, v in counts.items() if v > 0)
        or "0 new shards (up-to-date)"
    )
    print(
        f"[DONE:{dataset}] {action} Tier-3 tensors in {tier3_root} | {active_summary}"
    )

def run_cohort_tensorize(
    *,
    dataset: str,
    preproc_dir: Path | None = None,
    out_dir: Path | None = None,
    modalities: Sequence[str] | None = None,
    subjects: Sequence[str] | None = None,
    subject_prefixes: Sequence[str] | None = None,
    max_subjects: int | None = 0,
    seed: int = 42,
    dtype: str = "float16",
    tab_dtype: str | None = None,
    grid_size: int = 128,
    target_shape: tuple[int, int, int] | None = None,
    body_part: str = "all",
    cxr_size: tuple[int, int] = (512, 512),
    shard_mode: str = "bin",
    bin_hours: float = 1.0,
    max_time_bins: int = 128,
    z_clip: float = 10.0,
    rebuild_scaler: bool = False,
    tokenizer: str = "emilyalsentzer/Bio_ClinicalBERT",
    max_seq_len: int = 512,
    age_prefix: bool = True,
    window_bp: int = 50_000,
    min_common_count: int = 3,
    max_merges_per_window: int = 32,
    ntv3_dim: int = 64,
    genomic_window_size: int = 1024,
    log_every_subjects: int = 100,
    grammar_from: str | None = None,
    rebuild_grammar: bool = False,
    min_free_gb: float = MIN_LOCAL_FREE_GB_DEFAULT,
    skip_manifest: bool = False,
    annotate_cadd: Path | str | None = None,
    annotate_spec: Path | None = None,
    genome_build: str | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, int]:
    plan = _resolve_cohort_plan(
        dataset=dataset,
        preproc_dir=preproc_dir,
        out_dir=out_dir,
        modalities=modalities,
        subjects=subjects,
        subject_prefixes=subject_prefixes,
        max_subjects=max_subjects,
        dtype=dtype,
        tab_dtype=tab_dtype,
        grid_size=grid_size,
        target_shape=target_shape,
        body_part=body_part,
    )

    counts: dict[str, int] = {"im": 0, "ehr_tab": 0, "ehr_txt": 0, "gen": 0}

    if "im" in plan.req_mods:
        counts["im"] += _tensorize_imaging(
            dataset=dataset,
            tier2_root=plan.tier2_root,
            tier3_root=plan.tier3_root,
            target_dirs=plan.target_dirs,
            filter_bp=plan.filter_bp,
            vol_shape=plan.vol_shape,
            out_dt=plan.out_dt,
            cxr_size=cxr_size,
            min_free_gb=min_free_gb,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    if "ehr_tab" in plan.req_mods:
        counts["ehr_tab"] += _tensorize_ehr_tab(
            dataset=dataset,
            tier2_root=plan.tier2_root,
            tier3_root=plan.tier3_root,
            target_dirs=plan.target_dirs,
            target_sids=plan.target_sids,
            all_subj_dirs=plan.all_subj_dirs,
            seed=seed,
            shard_mode=shard_mode,
            bin_hours=bin_hours,
            max_time_bins=max_time_bins,
            z_clip=z_clip,
            eff_tab_dt=plan.eff_tab_dt,
            rebuild_scaler=rebuild_scaler,
            min_free_gb=min_free_gb,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    if "ehr_txt" in plan.req_mods:
        counts["ehr_txt"] += _tensorize_ehr_txt(
            dataset=dataset,
            tier2_root=plan.tier2_root,
            tier3_root=plan.tier3_root,
            target_dirs=plan.target_dirs,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            age_prefix=age_prefix,
            min_free_gb=min_free_gb,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    if "gen" in plan.req_mods:
        _ensure_variant_annotations(
            dataset=dataset,
            tier2_root=plan.tier2_root,
            annotate_cadd=annotate_cadd,
            annotate_spec=annotate_spec,
            genome_build=genome_build,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        counts["gen"] += _tensorize_gen(
            dataset=dataset,
            tier2_root=plan.tier2_root,
            tier3_root=plan.tier3_root,
            target_dirs=plan.target_dirs,
            target_sids=plan.target_sids,
            subjects=subjects,
            prefixes=plan.prefixes,
            max_subjects=max_subjects,
            seed=seed,
            window_bp=window_bp,
            min_common_count=min_common_count,
            max_merges_per_window=max_merges_per_window,
            ntv3_dim=ntv3_dim,
            genomic_window_size=genomic_window_size,
            log_every_subjects=log_every_subjects,
            grammar_from=grammar_from,
            rebuild_grammar=rebuild_grammar,
            min_free_gb=min_free_gb,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    _finalize_cohort_run(
        dataset=dataset,
        tier3_root=plan.tier3_root,
        counts=counts,
        skip_manifest=skip_manifest,
        dry_run=dry_run,
    )
    return counts


def build_tensorize_parser(
    default_dataset: str | None = None,
    *,
    default_dtype: str = "float16",
    default_tab_dtype: str | None = None,
    default_grid_size: int = 128,
    default_bin_hours: float = 1.0,
    default_shard_mode: str = "bin",
    default_min_free_gb: float = MIN_LOCAL_FREE_GB_DEFAULT,
    description: str | None = None,
) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=description
        or f"MulBio unified Step 3 (2_preprocessed -> 3_tensor) for {default_dataset or 'cohort'}."
    )
    p.add_argument(
        "--dataset",
        type=str,
        default=default_dataset,
        required=(default_dataset is None),
    )
    p.add_argument("--preproc-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--modalities", nargs="+", choices=sorted(VALID_MODALITIES), default=None
    )
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--datasets", dest="subject_prefixes", nargs="+", default=None)
    p.add_argument("--max-subjects", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=list(DTYPE_MAP), default=default_dtype)
    p.add_argument("--tab-dtype", choices=list(DTYPE_MAP), default=default_tab_dtype)
    p.add_argument("--grid-size", type=int, default=default_grid_size)
    p.add_argument(
        "--target-shape", type=int, nargs=3, default=None, metavar=("D", "H", "W")
    )
    p.add_argument("--body-part", type=str, default="all")
    p.add_argument(
        "--cxr-size", type=int, nargs=2, default=(512, 512), metavar=("H", "W")
    )
    p.add_argument("--shard-mode", choices=("bin", "stay"), default=default_shard_mode)
    p.add_argument("--bin-hours", type=float, default=default_bin_hours)
    p.add_argument("--max-time-bins", type=int, default=128)
    p.add_argument("--z-clip", type=float, default=10.0)
    p.add_argument("--rebuild-scaler", action="store_true")
    p.add_argument("--tokenizer", type=str, default="emilyalsentzer/Bio_ClinicalBERT")
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--no-age-prefix", dest="age_prefix", action="store_false")
    p.set_defaults(age_prefix=True)
    p.add_argument("--window-bp", type=int, default=50_000)
    p.add_argument("--min-common-count", type=int, default=3)
    p.add_argument("--max-merges-per-window", type=int, default=32)
    p.add_argument("--ntv3-dim", type=int, default=64)
    p.add_argument("--genomic-window-size", type=int, default=1024)
    p.add_argument("--log-every-subjects", type=int, default=100)
    p.add_argument(
        "--annotate-cadd",
        type=str,
        default="hf",
        help=(
            "CADD source: 'hf' (default; mulbio/cadd-grch38-v1.7 on Hugging Face), "
            "a local whole_genome_SNVs.tsv.gz path, 'auto', 'auto:subset', or 'none' to disable. "
            "Builds ntv3_deltas.pt before tensorizing `gen`, so rare variants carry a functional "
            "vector rather than sharing one constant embedding."
        ),
    )
    p.add_argument(
        "--annotate-spec",
        type=Path,
        default=None,
        help="JSON file describing further annotation sources (see annotate_variants.py).",
    )
    p.add_argument(
        "--genome-build",
        type=str,
        default="GRCh38",
        help="Genome build the cohort was called against (default: GRCh38).",
    )
    p.add_argument("--grammar-from", type=str, default=None)
    p.add_argument("--rebuild-grammar", action="store_true")
    p.add_argument("--min-free-gb", type=float, default=default_min_free_gb)
    p.add_argument("--skip-manifest", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def run_tensorize_cli(
    default_dataset: str | None = None,
    argv: list[str] | None = None,
    **parser_defaults: Any,
) -> int:
    parser = build_tensorize_parser(default_dataset=default_dataset, **parser_defaults)
    args = parser.parse_args(argv)
    try:
        run_cohort_tensorize(
            dataset=str(args.dataset),
            preproc_dir=args.preproc_dir,
            out_dir=args.out_dir,
            modalities=args.modalities,
            subjects=args.subjects,
            subject_prefixes=args.subject_prefixes,
            max_subjects=args.max_subjects,
            seed=args.seed,
            dtype=args.dtype,
            tab_dtype=args.tab_dtype,
            grid_size=args.grid_size,
            target_shape=tuple(args.target_shape) if args.target_shape else None,  # type: ignore[arg-type]
            body_part=args.body_part,
            cxr_size=(int(args.cxr_size[0]), int(args.cxr_size[1])),
            shard_mode=args.shard_mode,
            bin_hours=args.bin_hours,
            max_time_bins=args.max_time_bins,
            z_clip=args.z_clip,
            rebuild_scaler=args.rebuild_scaler,
            tokenizer=args.tokenizer,
            max_seq_len=args.max_seq_len,
            age_prefix=args.age_prefix,
            window_bp=args.window_bp,
            min_common_count=args.min_common_count,
            max_merges_per_window=args.max_merges_per_window,
            ntv3_dim=args.ntv3_dim,
            genomic_window_size=args.genomic_window_size,
            log_every_subjects=args.log_every_subjects,
            annotate_cadd=(
                None
                if args.annotate_cadd is None
                or str(args.annotate_cadd).strip().lower() in {"", "none", "off", "false"}
                else args.annotate_cadd
            ),
            annotate_spec=args.annotate_spec,
            genome_build=args.genome_build,
            grammar_from=args.grammar_from,
            rebuild_grammar=args.rebuild_grammar,
            min_free_gb=args.min_free_gb,
            skip_manifest=args.skip_manifest,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(run_tensorize_cli())
