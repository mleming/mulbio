#!/usr/bin/env python3
"""
datasets/openneuro/2_preprocess.py

Step 2 (`1_raw` -> `2_preprocessed`) for OpenNeuro BIDS studies.

Designed for unattended zero-argument execution (`python3 datasets/openneuro/2_preprocess.py`
or via `scripts/submit_job.py`):
  - Automatically discovers all downloaded `dsXXXXXX/` BIDS studies under `datasets/openneuro/1_raw/`.
  - Defaults to 3D structural brain MRI (`datatypes=["anat"]`, `body_part="brain"`,
    `strict_3d_only=True`, standard structural suffixes `T1w`, `T2w`, `FLAIR`, `PDw`,
    `UNIT1`, `MP2RAGE`, `T2starw`, `inplaneT1`, `inplaneT2`, excluding phase-only maps).
  - Namespaces subjects as `<ds_id>_<sub-label>` (e.g. `ds007116_sub-01`), parses
    `participants.tsv` + longitudinal `*_sessions.tsv` / `*_scans.tsv` timestamps, and
    reorients volumes to canonical RAS+ 3D NIfTI-1 under:
        datasets/openneuro/2_preprocessed/<ds_id>_<sub-XX>/im/brain/<YYYY-MM-DD[THHMM]>_d+<NNNNN>_<series>.nii.gz
        datasets/openneuro/2_preprocessed/<ds_id>_<sub-XX>/subject_timeline.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
from nibabel.spatialimages import SpatialImage

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.imaging import (  # noqa: E402
    CANONICAL_BODY_PARTS,
    DEFAULT_IMAGING_BODY_PART,
    normalize_body_part,
)  # noqa: E402
from mulbio.data.utils import write_subject_timeline  # noqa: E402

COHORT_DIR = Path(__file__).resolve().parent
RAW_DIR = COHORT_DIR / "1_raw"
PREPROC_DIR = COHORT_DIR / "2_preprocessed"

ANCHOR_DT = datetime(2000, 1, 1, 0, 0, 0)
MIN_LOCAL_FREE_GB_DEFAULT = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))

DEFAULT_STRUCTURAL_SUFFIXES: tuple[str, ...] = (
    "T1w",
    "T2w",
    "FLAIR",
    "PDw",
    "UNIT1",
    "MP2RAGE",
    "T2starw",
    "inplaneT1",
    "inplaneT2",
)

ACCESSION_RE = re.compile(r"^ds\d{6}$")
BIDS_SUB_RE = re.compile(r"^(sub-[A-Za-z0-9]+)$")
BIDS_SES_RE = re.compile(r"^(ses-[A-Za-z0-9]+)$")
EXCLUDE_DERIV_MASK_RE = re.compile(
    r"(?:^|[/._-])(mask|brainmask|dseg|probseg|aseg|aparcaseg|aparc|seg|label|defacemask|part-phase|phasediff)(?:$|[/._-])",
    re.IGNORECASE,
)
EXCLUDED_SUBTREES = {"derivatives", "sourcedata", "stimuli", "code", ".datalad", ".git"}


@dataclass(frozen=True)
class BidsScanCandidate:
    nii_path: Path
    ds_id: str
    sub_label: str
    subject_id: str
    ses_label: str | None
    datatype: str
    modality_subtype: str
    series_tag: str
    body_part: str
    acq_dt: datetime | None
    inferred_rel_days: float | None
    sidecar_meta: dict[str, Any]


def ensure_local_space(target_dir: Path, min_free_gb: float) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target_dir).free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"[DISK GUARDRAIL] {free_gb:.2f} GB free in {target_dir} < {min_free_gb:.1f} GB required."
        )


def _is_na(val: str | None) -> bool:
    if val is None:
        return True
    return val.strip().lower() in {"", "n/a", "na", "nan", "none", "null"}


def _parse_bids_datetime(raw: str | None) -> datetime | None:
    if _is_na(raw):
        return None
    s = (raw or "").strip().replace(" ", "T")
    if s.endswith("Z"):
        s = s[:-1]
    if len(s) > 10:
        s = re.sub(r"[+-]\d{2}:?\d{2}$", "", s)
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d",
        "%Y%m%d",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _parse_ses_offset_days(
    ses_label: str | None,
) -> tuple[datetime | None, float | None]:
    if not ses_label:
        return None, 0.0
    tok = ses_label[4:] if ses_label.lower().startswith("ses-") else ses_label
    low = tok.lower()

    if low in {"baseline", "bl", "pre", "preop", "t0", "v0", "0", "00"}:
        return None, 0.0

    if re.fullmatch(r"(?:19|20|21)\d{6}", tok):
        dt = _parse_bids_datetime(tok)
        if dt is not None:
            return dt, None

    m_day = re.fullmatch(r"(?:d|day)(\d+(?:\.\d+)?)", low)
    if m_day:
        return None, float(m_day.group(1))
    m_wk = re.fullmatch(r"(?:w|wk|week)(\d+(?:\.\d+)?)", low)
    if m_wk:
        return None, float(m_wk.group(1)) * 7.0
    m_mo = re.fullmatch(
        r"(?:m|mo|month)(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)(?:m|mo|month|months)", low
    )
    if m_mo:
        num = float(m_mo.group(1) or m_mo.group(2))
        return None, round(num * 30.4375, 3)
    m_yr = re.fullmatch(
        r"(?:y|yr|year)(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)(?:y|yr|yrs|year|years)", low
    )
    if m_yr:
        num = float(m_yr.group(1) or m_yr.group(2))
        return None, round(num * 365.25, 3)

    return None, None


def load_tsv_rows(tsv_path: Path) -> list[dict[str, str]]:
    if not tsv_path.is_file():
        return []
    with open(tsv_path, encoding="utf-8", errors="ignore", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_participants_map(ds_root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in load_tsv_rows(ds_root / "participants.tsv"):
        pid = (row.get("participant_id") or "").strip()
        if not pid:
            continue
        if not pid.startswith("sub-"):
            pid = f"sub-{pid}"

        covs: dict[str, Any] = {"bids_participant_id": pid}
        for k, raw_v in row.items():
            if not k or k == "participant_id" or _is_na(raw_v):
                continue
            v = raw_v.strip()
            kl = k.strip().lower()
            if kl == "age":
                try:
                    covs["age_years"] = round(float(v), 4)
                    continue
                except ValueError:
                    pass
            if kl in {"sex", "gender"}:
                up = v.upper()
                covs["sex"] = (
                    "M"
                    if up in {"M", "MALE", "1"}
                    else ("F" if up in {"F", "FEMALE", "2"} else v)
                )
                continue
            try:
                num_v = float(v)
                covs[k.strip()] = (
                    int(num_v)
                    if num_v.is_integer() and "." not in v
                    else round(num_v, 6)
                )
            except ValueError:
                covs[k.strip()] = v
        out[pid] = covs
    return out


def load_subject_sessions_info(
    sub_dir: Path,
    baseline_age: float | None,
) -> tuple[dict[str, datetime], dict[str, float]]:
    ses_dts: dict[str, datetime] = {}
    ses_days: dict[str, float] = {}
    ses_ages: dict[str, float] = {}

    tsv_candidates = sorted(sub_dir.glob("*_sessions.tsv"))
    if not tsv_candidates:
        return ses_dts, ses_days

    for row in load_tsv_rows(tsv_candidates[0]):
        sid = (row.get("session_id") or "").strip()
        if not sid:
            continue
        if not sid.startswith("ses-"):
            sid = f"ses-{sid}"
        dt = _parse_bids_datetime(row.get("acq_time"))
        if dt is not None:
            ses_dts[sid] = dt
        for age_col in ("age", "age_at_session", "age_years"):
            if not _is_na(row.get(age_col)):
                try:
                    ses_ages[sid] = float(row[age_col])
                    break
                except ValueError:
                    pass

    if ses_ages:
        min_age = (
            baseline_age
            if (baseline_age is not None and baseline_age > 0)
            else min(ses_ages.values())
        )
        for sid, age_val in ses_ages.items():
            if sid not in ses_dts:
                ses_days[sid] = max(0.0, round((age_val - min_age) * 365.25, 3))

    return ses_dts, ses_days


def load_scans_acq_times(folder: Path) -> dict[str, datetime]:
    out: dict[str, datetime] = {}
    for scans_tsv in sorted(folder.glob("*_scans.tsv")):
        for row in load_tsv_rows(scans_tsv):
            rel_fn = (row.get("filename") or "").strip().lstrip("./")
            dt = _parse_bids_datetime(row.get("acq_time"))
            if rel_fn and dt is not None:
                out[rel_fn] = dt
                out[Path(rel_fn).name] = dt
    return out


def _strip_nii_ext(name: str) -> str:
    if name.lower().endswith(".nii.gz"):
        return name[:-7]
    if name.lower().endswith(".nii"):
        return name[:-4]
    return Path(name).stem


def read_bids_json_sidecar(nii_path: Path) -> dict[str, Any]:
    stem = _strip_nii_ext(nii_path.name)
    json_path = nii_path.parent / f"{stem}.json"
    if not json_path.is_file():
        return {}
    try:
        raw = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    keep_keys = (
        "Modality",
        "MagneticFieldStrength",
        "Manufacturer",
        "ManufacturersModelName",
        "RepetitionTime",
        "EchoTime",
        "InversionTime",
        "FlipAngle",
        "BodyPartExamined",
        "BodyPart",
    )
    return {k: raw[k] for k in keep_keys if k in raw and raw[k] is not None}


def resolve_scan_body_part(forced_body_part: str, sidecar: dict[str, Any]) -> str:
    if forced_body_part != "auto":
        return normalize_body_part(forced_body_part)
    raw_bp = str(
        sidecar.get("BodyPartExamined") or sidecar.get("BodyPart") or ""
    ).strip()
    # Siemens HeadNeck_20/HeadNeck_64 coils frequently populate BodyPartExamined="HEADNECK" on brain scans
    if raw_bp.upper().replace("_", "").replace("-", "") in {
        "HEAD",
        "BRAIN",
        "HEADNECK",
        "SKULL",
    }:
        return "brain"
    if raw_bp:
        try:
            return normalize_body_part(raw_bp)
        except ValueError:
            pass
    return DEFAULT_IMAGING_BODY_PART


def discover_bids_roots(
    raw_dir: Path, datasets_filter: set[str] | None
) -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = []
    for child in sorted(raw_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if (
            ACCESSION_RE.match(child.name.lower())
            or (child / "dataset_description.json").is_file()
        ):
            ds_id = child.name.lower()
            if datasets_filter and ds_id not in datasets_filter:
                continue
            roots.append((ds_id, child))

    if not roots and any(
        p.is_dir() and BIDS_SUB_RE.match(p.name) for p in raw_dir.iterdir()
    ):
        ds_id = "openneuro"
        if not datasets_filter or ds_id in datasets_filter:
            roots.append((ds_id, raw_dir))
    return roots


def discover_dataset_candidates(
    ds_id: str,
    ds_root: Path,
    *,
    allowed_datatypes: set[str] | None,
    allowed_suffixes_low: set[str] | None,
    forced_body_part: str,
    include_derivatives: bool,
    ordinal_session_step_days: float,
) -> tuple[
    dict[str, list[BidsScanCandidate]], dict[str, dict[str, Any]], dict[str, Any]
]:
    ds_desc: dict[str, Any] = {}
    desc_path = ds_root / "dataset_description.json"
    if desc_path.is_file():
        try:
            ds_desc = json.loads(desc_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            ds_desc = {}

    participants_map = load_participants_map(ds_root)
    by_subject: dict[str, list[BidsScanCandidate]] = {}

    sub_dirs = sorted(
        p for p in ds_root.iterdir() if p.is_dir() and BIDS_SUB_RE.match(p.name)
    )
    for sub_dir in sub_dirs:
        sub_label = sub_dir.name
        subject_id = f"{ds_id}_{sub_label}" if ds_id != "openneuro" else sub_label
        part_covs = participants_map.get(sub_label, {"bids_participant_id": sub_label})
        baseline_age = (
            part_covs.get("age_years")
            if isinstance(part_covs.get("age_years"), (int, float))
            else None
        )

        ses_dts, ses_age_days = load_subject_sessions_info(sub_dir, baseline_age)
        sub_scans_dts = load_scans_acq_times(sub_dir)

        ses_dirs = sorted(
            p for p in sub_dir.iterdir() if p.is_dir() and BIDS_SES_RE.match(p.name)
        )
        session_contexts: list[tuple[str | None, Path, int]] = (
            [(sd.name, sd, idx) for idx, sd in enumerate(ses_dirs)]
            if ses_dirs
            else [(None, sub_dir, 0)]
        )

        for ses_label, ses_root, ses_ord_idx in session_contexts:
            local_scans_dts = {
                **sub_scans_dts,
                **(load_scans_acq_times(ses_root) if ses_label else {}),
            }
            ses_label_dt, ses_label_days = _parse_ses_offset_days(ses_label)

            for nii_path in sorted(
                [*ses_root.rglob("*.nii.gz"), *ses_root.rglob("*.nii")]
            ):
                if not nii_path.is_file() or nii_path.name.startswith(
                    (".", "._", ".tmp_")
                ):
                    continue
                rel_to_ds = nii_path.relative_to(ds_root)
                if not include_derivatives and any(
                    part in EXCLUDED_SUBTREES for part in rel_to_ds.parts
                ):
                    continue
                if EXCLUDE_DERIV_MASK_RE.search(rel_to_ds.as_posix()):
                    continue

                datatype = nii_path.parent.name
                if allowed_datatypes is not None and datatype not in allowed_datatypes:
                    continue

                stem = _strip_nii_ext(nii_path.name)
                subtype = stem.rsplit("_", 1)[-1] if "_" in stem else datatype
                if (
                    allowed_suffixes_low is not None
                    and subtype.lower() not in allowed_suffixes_low
                ):
                    continue

                short_tag = re.sub(rf"^{re.escape(sub_label)}_?", "", stem)
                short_tag = (
                    re.sub(r"[^A-Za-z0-9._-]+", "_", short_tag).strip("_") or subtype
                )

                sidecar = read_bids_json_sidecar(nii_path)
                bp = resolve_scan_body_part(forced_body_part, sidecar)

                rel_from_ses = nii_path.relative_to(ses_root).as_posix()
                rel_from_sub = nii_path.relative_to(sub_dir).as_posix()
                acq_dt = (
                    local_scans_dts.get(rel_from_ses)
                    or local_scans_dts.get(rel_from_sub)
                    or local_scans_dts.get(nii_path.name)
                    or (ses_dts.get(ses_label) if ses_label else None)
                    or ses_label_dt
                )

                inferred_days: float | None = None
                if acq_dt is None:
                    if ses_label and ses_label in ses_age_days:
                        inferred_days = ses_age_days[ses_label]
                    elif ses_label_days is not None:
                        inferred_days = ses_label_days
                    else:
                        inferred_days = float(ses_ord_idx) * ordinal_session_step_days

                by_subject.setdefault(subject_id, []).append(
                    BidsScanCandidate(
                        nii_path=nii_path,
                        ds_id=ds_id,
                        sub_label=sub_label,
                        subject_id=subject_id,
                        ses_label=ses_label,
                        datatype=datatype,
                        modality_subtype=subtype,
                        series_tag=short_tag,
                        body_part=bp,
                        acq_dt=acq_dt,
                        inferred_rel_days=inferred_days,
                        sidecar_meta=sidecar,
                    )
                )

    subj_covs_out = {
        (f"{ds_id}_{sub}" if ds_id != "openneuro" else sub): {
            "openneuro_dataset": ds_id,
            **participants_map.get(sub, {"bids_participant_id": sub}),
        }
        for sub in {c.sub_label for cands in by_subject.values() for c in cands}
    }
    return by_subject, subj_covs_out, ds_desc


def canonicalize_bids_nifti(
    src_path: Path,
    dst_nii_gz: Path,
    *,
    strict_3d_only: bool = True,
) -> tuple[list[int], list[float], bool]:
    """Reorient BIDS NIfTI to canonical RAS+ 3D NIfTI-1 (skipping multi-frame 4D series by default)."""
    img_ras = nib.as_closest_canonical(nib.load(str(src_path)))
    if (
        len(img_ras.shape) > 3
        and strict_3d_only
        and any(int(s) > 1 for s in img_ras.shape[3:])
    ):
        return [], [], False

    arr = np.asarray(img_ras.get_fdata(dtype=np.float32), dtype=np.float32)
    if arr.ndim == 4:
        arr = arr.mean(axis=-1) if arr.shape[-1] > 1 else arr[..., 0]
    while arr.ndim > 3:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(
            f"Expected 3D/4D BIDS NIfTI in {src_path}, got shape {arr.shape}."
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
    return [int(x) for x in arr.shape], [round(s, 6) for s in spacing[:3]], True


def _format_acq_prefix(dt: datetime, days_from_t0: float) -> tuple[str, str]:
    has_hm = (dt.hour, dt.minute, dt.second) != (0, 0, 0)
    acq_iso = dt.strftime("%Y-%m-%dT%H:%M:%S") if has_hm else dt.strftime("%Y-%m-%d")
    file_dt = dt.strftime("%Y-%m-%dT%H%M") if has_hm else dt.strftime("%Y-%m-%d")
    day_int = max(0, int(round(days_from_t0)))
    return acq_iso, f"{file_dt}_d+{day_int:05d}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess OpenNeuro BIDS 1_raw datasets into RAS+ 2_preprocessed/<sid>/im/brain/ (zero-arg safe)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional filter for specific `dsXXXXXX` folder(s).",
    )
    parser.add_argument(
        "--datatypes",
        nargs="+",
        default=["anat"],
        help="BIDS datatypes to preprocess (default: `anat`; pass `anat func dwi` or `all` with `--allow-4d-mean`).",
    )
    parser.add_argument(
        "--suffixes",
        nargs="+",
        default=list(DEFAULT_STRUCTURAL_SUFFIXES),
        help="Allowed structural suffixes (default: T1w/T2w/FLAIR/PDw/UNIT1/MP2RAGE/T2starw; `--all-suffixes` disables).",
    )
    parser.add_argument(
        "--all-suffixes",
        action="store_true",
        help="Preprocess all NIfTI suffixes in the selected `--datatypes`.",
    )
    parser.add_argument(
        "--body-part",
        default="brain",
        choices=("auto", *CANONICAL_BODY_PARTS),
        help="Anatomical subfolder under `im/` (default: `brain`; pass `auto` or `spine` for non-brain BIDS studies).",
    )
    parser.add_argument(
        "--ordinal-session-step-days",
        type=float,
        default=30.0,
        help="Fallback day spacing between undated `ses-01`, `ses-02`, ... visits (default: 30.0 days).",
    )
    parser.add_argument(
        "--3d-only",
        dest="strict_3d_only",
        action="store_true",
        default=True,
        help="Skip multi-frame 4D series (enabled by default for zero-argument `submit_job` safety).",
    )
    parser.add_argument(
        "--allow-4d-mean",
        dest="strict_3d_only",
        action="store_false",
        help="Collapse 4D BOLD/DWI/multi-echo series into 3D volumes via temporal mean instead of skipping.",
    )
    parser.add_argument(
        "--include-derivatives",
        action="store_true",
        help="Also scan `derivatives/` if downloaded.",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Limit total subjects across selected studies.",
    )
    parser.add_argument("--min-free-gb", type=float, default=MIN_LOCAL_FREE_GB_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if not RAW_DIR.is_dir():
        raise FileNotFoundError(
            f"{RAW_DIR} not found. Run `python3 datasets/openneuro/1_download.py` first."
        )

    ds_filter = (
        {d.strip().lower() for d in args.datasets if d.strip()}
        if args.datasets
        else None
    )
    dt_raw = [d.strip().lower() for d in args.datatypes if d.strip()]
    allowed_dt = None if "all" in dt_raw else set(dt_raw)

    if (
        args.all_suffixes
        or (args.suffixes and any(s.lower() == "all" for s in args.suffixes))
        or allowed_dt != {"anat"}
    ):
        allowed_suf_low: set[str] | None = (
            None
            if args.all_suffixes or allowed_dt != {"anat"}
            else {s.lower() for s in args.suffixes}
        )
    else:
        allowed_suf_low = (
            {s.strip().lower() for s in args.suffixes if s.strip()}
            if args.suffixes
            else None
        )

    bids_roots = discover_bids_roots(RAW_DIR, ds_filter)
    if not bids_roots:
        raise FileNotFoundError(
            f"No OpenNeuro BIDS directories (`dsXXXXXX/`) found under {RAW_DIR}."
        )

    all_by_subject: dict[str, list[BidsScanCandidate]] = {}
    all_covs: dict[str, dict[str, Any]] = {}
    ds_titles: dict[str, str] = {}

    for ds_id, ds_root in bids_roots:
        by_s, covs_s, desc = discover_dataset_candidates(
            ds_id,
            ds_root,
            allowed_datatypes=allowed_dt,
            allowed_suffixes_low=allowed_suf_low,
            forced_body_part=args.body_part,
            include_derivatives=args.include_derivatives,
            ordinal_session_step_days=args.ordinal_session_step_days,
        )
        all_by_subject.update(by_s)
        all_covs.update(covs_s)
        if isinstance(desc.get("Name"), str):
            ds_titles[ds_id] = desc["Name"].strip()

    if not all_by_subject:
        raise FileNotFoundError(
            f"Found 0 eligible BIDS NIfTI scans across {[d for d, _ in bids_roots]}."
        )

    subject_ids = sorted(all_by_subject)
    if args.max_subjects is not None:
        subject_ids = subject_ids[: args.max_subjects]

    PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0

    for sid in subject_ids:
        cands = all_by_subject[sid]
        explicit_dts = [c.acq_dt for c in cands if c.acq_dt is not None]
        t0_dt = min(explicit_dts) if explicit_dts else ANCHOR_DT

        timed_cands: list[tuple[datetime, float, BidsScanCandidate]] = []
        for c in cands:
            if c.acq_dt is not None:
                rel_days = max(0.0, (c.acq_dt - t0_dt).total_seconds() / 86400.0)
                scan_dt = c.acq_dt
            else:
                rel_days = max(0.0, float(c.inferred_rel_days or 0.0))
                scan_dt = t0_dt + timedelta(days=rel_days)
            timed_cands.append((scan_dt, round(rel_days, 6), c))

        min_rel = min(item[1] for item in timed_cands)
        if min_rel > 0:
            t0_dt = t0_dt + timedelta(days=min_rel)
            timed_cands = [
                (dt, round(max(0.0, d - min_rel), 6), c) for dt, d, c in timed_cands
            ]

        timed_cands.sort(key=lambda x: (x[1], x[2].series_tag, str(x[2].nii_path)))

        subj_dir = PREPROC_DIR / sid
        seen_stems: set[tuple[str, str]] = set()
        timeline_events: list[dict[str, Any]] = []

        for scan_dt, rel_days, cand in timed_cands:
            ensure_local_space(PREPROC_DIR, args.min_free_gb)
            im_bp_dir = subj_dir / "im" / cand.body_part
            im_bp_dir.mkdir(parents=True, exist_ok=True)

            acq_iso, prefix = _format_acq_prefix(scan_dt, rel_days)
            stem = f"{prefix}_{cand.series_tag}"
            if (cand.body_part, stem) in seen_stems:
                rep = 2
                while (cand.body_part, f"{stem}_r{rep}") in seen_stems:
                    rep += 1
                stem = f"{stem}_r{rep}"
            seen_stems.add((cand.body_part, stem))

            out_nii = im_bp_dir / f"{stem}.nii.gz"
            if out_nii.is_file() and not args.overwrite:
                # nib.load is typed as returning the base FileBasedImage; the NIfTI
                # it actually returns is a SpatialImage, which carries .shape/.header.
                img = cast(SpatialImage, nib.load(str(out_nii)))
                native_shape = [int(x) for x in img.shape[:3]]
                spacing = [round(float(z), 6) for z in img.header.get_zooms()[:3]]
                skipped += 1
            else:
                native_shape, spacing, ok = canonicalize_bids_nifti(
                    cand.nii_path,
                    out_nii,
                    strict_3d_only=args.strict_3d_only,
                )
                if not ok:
                    continue
                written += 1

            ev: dict[str, Any] = {
                "modality": "im",
                "body_part": cand.body_part,
                "rel_path": f"im/{cand.body_part}/{out_nii.name}",
                "acq_date_iso": acq_iso,
                "days_from_t0": rel_days,
                "series_description": cand.series_tag,
                "modality_subtype": cand.modality_subtype,
                "bids_datatype": cand.datatype,
                "session_id": cand.ses_label,
                "openneuro_dataset": cand.ds_id,
                "native_shape": native_shape,
                "voxel_spacing_mm": spacing,
                "source_raw_rel_path": cand.nii_path.relative_to(RAW_DIR).as_posix(),
            }
            if cand.sidecar_meta:
                ev["bids_sidecar"] = cand.sidecar_meta
            timeline_events.append(ev)

        if not timeline_events:
            continue

        covs = dict(all_covs.get(sid, {}))
        ds_key = str(covs.get("openneuro_dataset", ""))
        if ds_key in ds_titles:
            covs["study_name"] = ds_titles[ds_key]

        t0_has_hm = (t0_dt.hour, t0_dt.minute, t0_dt.second) != (0, 0, 0)
        t0_iso = (
            t0_dt.strftime("%Y-%m-%dT%H:%M:%S")
            if t0_has_hm
            else t0_dt.strftime("%Y-%m-%d")
        )

        # `t0_source`, `date_shift_note` and `censoring` were absent from the
        # hand-rolled payload; Tier-3 reads all three.
        tl_path = write_subject_timeline(
            dataset="openneuro",
            tier="2_preprocessed",
            subject_id=sid,
            t0_iso=t0_iso,
            t0_source="openneuro_synthetic_epoch",
            date_shift_note=(
                "OpenNeuro BIDS releases carry no calendar dates; subjects are "
                "anchored to a shared synthetic epoch."
            ),
            static_covariates=covs,
            censoring={},
            modalities_present=["im"],
        )
        # Cohort-specific provenance; `tensorize` looks events up by `rel_path`.
        tl_doc = json.loads(tl_path.read_text(encoding="utf-8"))
        tl_doc["num_events"] = len(timeline_events)
        tl_doc["events"] = timeline_events
        tmp_tl = subj_dir / ".tmp_subject_timeline.json"
        tmp_tl.write_text(json.dumps(tl_doc, indent=2) + "\n", encoding="utf-8")
        tmp_tl.replace(tl_path)
        print(
            f"[2_preprocess] {sid}: {len(timeline_events)} RAS+ volume(s) -> {subj_dir / 'im'}"
        )

    print(
        f"[DONE] OpenNeuro 2_preprocessed ready in {PREPROC_DIR} | "
        f"subjects={len(subject_ids)} | written={written}, skipped={skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
