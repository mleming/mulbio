#!/usr/bin/env python3
"""
datasets/cptac/2_preprocess.py

Step 2 (`1_raw` -> `2_preprocessed`) for CPTAC (CPTAC-3 & CPTAC-2):
Harmonizes NCI GDC clinical/genomic/pathology records and TCIA 3D radiology scans
from `datasets/cptac/1_raw/` across all four MulBio modalities, joined 1-to-1 by
CPTAC subject ID (`C3L-XXXXX`, `C3N-XXXXX`, `01BR001`, etc.):

  1. `ehr_tab/visits.npz` + `ehr_tab_features.json` + `subject_timeline.json`:
     Baseline staging/demographics/treatments + longitudinal GDC `follow_ups`,
     with `SCHEMA_MIMIC` right-censored survival (`deceased`, `death_days_from_t0`,
     `censor_days_from_t0`).
  2. `im/<body_part>/<YYYY-MM-DD>_d+<NNNNN>_<series>.nii.gz` (+ `.json` sidecar):
     Converts TCIA DICOM `.zip` archives, DICOM directories, or raw NIfTI scans
     into canonical RAS+ 3D NIfTI-1 volumes partitioned by anatomy (`brain`,
     `chest`, `abdomen`, `pelvis`, `head_neck`, `breast`, `msk`, `whole_body`).
  3. `gen/static_variants.npz` + `unique_variants.tsv.gz`:
     Streams controlled GDC `.vcf[.gz]` archives via `run_genomics_preprocess()`
     AND open-access GDC somatic `.maf[.gz]` tables into sparse GRCh38 variant sets.
  4. `ehr_txt/<YYYY-MM-DD>_d+<NNNNN>_pathology_<idx>.json`:
     Extracts text from GDC pathology report PDFs (`.pdf` via `pypdf`) and `.txt`/`.json`
     supplements for `Bio_ClinicalBERT` / byte tokenization in Step 3.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for _p in (SRC_DIR, REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mulbio._env import install_hint  # noqa: E402
from mulbio.data.genomics_utils import (  # noqa: E402
    CHROM_TO_ID,
    ID_TO_CHROM,
    hash_variant_id,
    run_genomics_preprocess,
)
from mulbio.data.imaging import DEFAULT_IMAGING_BODY_PART, normalize_body_part  # noqa: E402
from mulbio.data.utils import (  # noqa: E402
    DiskSpaceError,
    atomic_subject_dir,
    current_rss_mb,
    ensure_free_space,
    format_temporal_filename,
    get_subject_dir,
    get_tier_dir,
    normalize_dicom_dt,
    normalize_subject_id,
    open_text_stream,
    parse_iso_timestamp,
    read_subject_timeline,
    rebase_subject_t0_if_earlier,
    resolve_subject_limit,
    temp_scratch_dir,
    upsert_subject_timeline,
)

DATASET_NAME = "cptac"
DEFAULT_INDEX_DATE_ISO = "2015-01-01"

CPTAC_CASE_ID_RE = re.compile(
    r"^(C3[LN]-\d{5}|TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}|\d{2}(?:BR|CO|OV)\d{3}|NX\d+|CPT\d+)",
    re.IGNORECASE,
)

COLLECTION_TO_BODY_PART: dict[str, str] = {
    "CPTAC-GBM": "brain",
    "CPTAC-HNSCC": "head_neck",
    "CPTAC-LUAD": "chest",
    "CPTAC-LSCC": "chest",
    "CPTAC-CCRCC": "abdomen",
    "CPTAC-PDA": "abdomen",
    "CPTAC-COAD": "abdomen",
    "CPTAC-UCEC": "pelvis",
    "CPTAC-OV": "pelvis",
    "CPTAC-BRCA": "breast",
    "CPTAC-SAR": "msk",
    "CPTAC-CM": "whole_body",
    "CPTAC-AML": "whole_body",
}

PRIMARY_SITE_ORGANS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("organ_brain", ("brain", "glioblastoma", "cns")),
    ("organ_lung", ("bronchus", "lung")),
    ("organ_kidney", ("kidney", "renal")),
    ("organ_pancreas", ("pancreas",)),
    ("organ_uterus_ovary", ("uterus", "endometrium", "corpus uteri", "ovary")),
    ("organ_head_neck", ("head", "neck", "larynx", "pharynx", "tonsil", "tongue", "oral")),
    ("organ_breast", ("breast",)),
    ("organ_colon", ("colon", "rectum", "colorectal")),
)

EHR_TAB_FEATURES: tuple[str, ...] = (
    "age_years",
    "sex_male",
    "bmi_kg_m2",
    "pack_years_smoked",
    "ajcc_stage_num",
    "tumor_grade_num",
    "residual_tumor_num",
    "treatment_radiation",
    "treatment_pharmaceutical",
    "ecog_performance_status",
    "karnofsky_performance_status",
    "progression_or_recurrence",
    "disease_response_complete",
    *(s[0] for s in PRIMARY_SITE_ORGANS),
)
FEAT_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(EHR_TAB_FEATURES)}


@dataclass
class SubjectClinicalRecord:
    sid: str
    project_id: str = "CPTAC-3"
    primary_site: str = ""
    diagnosis: str = ""
    age_years: float | None = None
    sex: str | None = None  # "M" or "F"
    bmi: float | None = None
    pack_years: float | None = None
    ajcc_stage_raw: str = ""
    ajcc_stage_num: float | None = None
    tumor_grade_num: float | None = None
    residual_tumor_num: float | None = None
    tx_radiation: float | None = None
    tx_pharma: float | None = None
    deceased: bool | None = None
    death_days: float | None = None
    last_followup_days: float | None = None
    # day_offset -> feature_name -> float
    visits_by_day: dict[int, dict[str, float]] = field(default_factory=dict)


def canonicalize_cptac_sid(raw_id: str) -> str:
    """Reduce a sample/aliquot barcode (e.g. `C3L-00016-01`, `01BR001-T`) to the case `submitter_id`."""
    cleaned = raw_id.strip()
    if not cleaned:
        return ""
    m = CPTAC_CASE_ID_RE.match(cleaned)
    if m:
        return normalize_subject_id(m.group(1).upper(), DATASET_NAME)
    return normalize_subject_id(cleaned, DATASET_NAME)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s or s.lower() in {"na", "nan", "null", "none", "not reported", "unknown", "--"}:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _parse_stage_numeric(raw: str) -> float | None:
    s = raw.strip().upper().replace("STAGE", "").strip()
    if not s or "NOT" in s or "UNKNOWN" in s:
        return None
    for prefix, val in (
        ("IV", 4.0),
        ("III", 3.0),
        ("II", 2.0),
        ("I", 1.0),
        ("0", 0.0),
        ("4", 4.0),
        ("3", 3.0),
        ("2", 2.0),
        ("1", 1.0),
    ):
        if s.startswith(prefix):
            return val
    return None


def _parse_grade_numeric(raw: str) -> float | None:
    s = raw.strip().upper()
    if not s or "NOT" in s or "GX" in s:
        return None
    for token, val in (("G4", 4.0), ("HIGH", 3.5), ("G3", 3.0), ("G2", 2.0), ("MODERATE", 2.0), ("G1", 1.0), ("LOW", 1.0)):
        if token in s:
            return val
    return None


def _parse_residual_numeric(raw: str) -> float | None:
    s = raw.strip().upper()
    for token, val in (("R2", 2.0), ("R1", 1.0), ("R0", 0.0)):
        if s.startswith(token):
            return val
    return None


def _infer_body_part(collection: str, dicom_body_part: str, primary_site: str = "") -> str:
    coll_up = collection.strip().upper()
    if coll_up in COLLECTION_TO_BODY_PART:
        return COLLECTION_TO_BODY_PART[coll_up]
    for candidate in (dicom_body_part, primary_site):
        if not candidate:
            continue
        low = candidate.strip().lower()
        for organ_kw, bp in (
            ("brain", "brain"),
            ("head", "head_neck"),
            ("neck", "head_neck"),
            ("chest", "chest"),
            ("thorax", "chest"),
            ("lung", "chest"),
            ("abdomen", "abdomen"),
            ("kidney", "abdomen"),
            ("renal", "abdomen"),
            ("pancreas", "abdomen"),
            ("liver", "abdomen"),
            ("colon", "abdomen"),
            ("pelvis", "pelvis"),
            ("uterus", "pelvis"),
            ("ovary", "pelvis"),
            ("prostate", "pelvis"),
            ("breast", "breast"),
            ("spine", "spine"),
            ("extremity", "msk"),
        ):
            if organ_kw in low:
                return bp
        try:
            return normalize_body_part(candidate)
        except ValueError:
            continue
    return DEFAULT_IMAGING_BODY_PART


# ---------------------------------------------------------------------------
# 1. Clinical & Survival Parser (`cases_clinical.json` + optional `.tsv`/`.csv`)
# ---------------------------------------------------------------------------
def load_gdc_clinical_records(raw_dir: Path) -> dict[str, SubjectClinicalRecord]:
    records: dict[str, SubjectClinicalRecord] = {}
    json_candidates = sorted(raw_dir.rglob("cases_clinical.json"))
    for jp in json_candidates:
        raw_obj = json.loads(jp.read_text(encoding="utf-8"))
        cases = (
            raw_obj
            if isinstance(raw_obj, list)
            else raw_obj.get("cases", raw_obj.get("data", {}).get("hits", []))
        )
        for case in cases:
            if not isinstance(case, dict):
                continue
            sid = canonicalize_cptac_sid(str(case.get("submitter_id") or case.get("case_id") or ""))
            if not sid:
                continue

            rec = records.setdefault(sid, SubjectClinicalRecord(sid=sid))
            proj = (case.get("project") or {}).get("project_id")
            if proj:
                rec.project_id = str(proj)
            if case.get("primary_site"):
                rec.primary_site = str(case["primary_site"])
            if case.get("disease_type"):
                rec.diagnosis = str(case["disease_type"])

            demo = case.get("demographic") or {}
            gender_raw = str(demo.get("gender") or "").strip().lower()
            if gender_raw in ("male", "m"):
                rec.sex = "M"
            elif gender_raw in ("female", "f"):
                rec.sex = "F"

            age_idx = _safe_float(demo.get("age_at_index"))
            days_birth = _safe_float(demo.get("days_to_birth"))
            if age_idx is not None and 0.0 < age_idx < 120.0:
                rec.age_years = age_idx
            elif days_birth is not None and days_birth < 0:
                rec.age_years = round(abs(days_birth) / 365.25, 2)

            vs = str(demo.get("vital_status") or "").strip().lower()
            if vs in ("dead", "deceased"):
                rec.deceased = True
            elif vs in ("alive", "living"):
                rec.deceased = False

            dtd = _safe_float(demo.get("days_to_death"))
            if dtd is not None and dtd >= 0.0:
                rec.death_days = dtd

            for exp in case.get("exposures") or []:
                if not isinstance(exp, dict):
                    continue
                if rec.bmi is None:
                    rec.bmi = _safe_float(exp.get("bmi"))
                if rec.pack_years is None:
                    rec.pack_years = _safe_float(exp.get("pack_years_smoked"))

            for dx in case.get("diagnoses") or []:
                if not isinstance(dx, dict):
                    continue
                if rec.age_years is None:
                    dx_age_days = _safe_float(dx.get("age_at_diagnosis"))
                    if dx_age_days is not None and dx_age_days > 150.0:
                        rec.age_years = round(dx_age_days / 365.25, 2)
                if not rec.diagnosis and dx.get("primary_diagnosis"):
                    rec.diagnosis = str(dx["primary_diagnosis"])
                if not rec.primary_site and dx.get("tissue_or_organ_of_origin"):
                    rec.primary_site = str(dx["tissue_or_organ_of_origin"])
                st_raw = str(dx.get("ajcc_pathologic_stage") or "").strip()
                if st_raw and not rec.ajcc_stage_raw:
                    rec.ajcc_stage_raw = st_raw
                    rec.ajcc_stage_num = _parse_stage_numeric(st_raw)
                if rec.tumor_grade_num is None and dx.get("tumor_grade"):
                    rec.tumor_grade_num = _parse_grade_numeric(str(dx["tumor_grade"]))
                if rec.residual_tumor_num is None and dx.get("residual_disease"):
                    rec.residual_tumor_num = _parse_residual_numeric(str(dx["residual_disease"]))

                dtlf = _safe_float(dx.get("days_to_last_follow_up"))
                if dtlf is not None and dtlf >= 0.0:
                    rec.last_followup_days = max(rec.last_followup_days or 0.0, dtlf)

                for tx in dx.get("treatments") or []:
                    if not isinstance(tx, dict):
                        continue
                    ttype = str(tx.get("treatment_type") or "").lower()
                    yn_raw = str(tx.get("treatment_or_therapy") or "").lower()
                    if yn_raw not in ("yes", "no"):
                        continue
                    val_tx = 1.0 if yn_raw == "yes" else 0.0
                    if "radiation" in ttype:
                        rec.tx_radiation = max(rec.tx_radiation or 0.0, val_tx)
                    elif "pharmaceutical" in ttype or "chemo" in ttype or "immuno" in ttype:
                        rec.tx_pharma = max(rec.tx_pharma or 0.0, val_tx)

            # Baseline visit (`day = 0`)
            b_vis = rec.visits_by_day.setdefault(0, {})
            if rec.age_years is not None:
                b_vis["age_years"] = rec.age_years
            if rec.sex is not None:
                b_vis["sex_male"] = 1.0 if rec.sex == "M" else 0.0
            if rec.bmi is not None and 10.0 <= rec.bmi <= 90.0:
                b_vis["bmi_kg_m2"] = rec.bmi
            if rec.pack_years is not None and 0.0 <= rec.pack_years <= 300.0:
                b_vis["pack_years_smoked"] = rec.pack_years
            if rec.ajcc_stage_num is not None:
                b_vis["ajcc_stage_num"] = rec.ajcc_stage_num
            if rec.tumor_grade_num is not None:
                b_vis["tumor_grade_num"] = rec.tumor_grade_num
            if rec.residual_tumor_num is not None:
                b_vis["residual_tumor_num"] = rec.residual_tumor_num
            if rec.tx_radiation is not None:
                b_vis["treatment_radiation"] = rec.tx_radiation
            if rec.tx_pharma is not None:
                b_vis["treatment_pharmaceutical"] = rec.tx_pharma

            site_low = f"{rec.primary_site} {rec.diagnosis}".lower()
            if site_low.strip():
                for feat_name, kws in PRIMARY_SITE_ORGANS:
                    b_vis[feat_name] = 1.0 if any(k in site_low for k in kws) else 0.0

            # Longitudinal follow-up visits (`days_to_follow_up`)
            for fu in case.get("follow_ups") or []:
                if not isinstance(fu, dict):
                    continue
                d_fu = _safe_float(fu.get("days_to_follow_up"))
                if d_fu is None or d_fu < 0.0:
                    continue
                day_i = int(round(d_fu))
                rec.last_followup_days = max(rec.last_followup_days or 0.0, d_fu)
                f_vis = rec.visits_by_day.setdefault(day_i, {})
                if rec.age_years is not None:
                    f_vis["age_years"] = round(rec.age_years + (d_fu / 365.25), 3)

                ecog_raw = str(fu.get("ecog_performance_status") or "").strip()
                ecog_v = _safe_float(ecog_raw[:1] if ecog_raw[:1].isdigit() else ecog_raw)
                if ecog_v is not None and 0.0 <= ecog_v <= 5.0:
                    f_vis["ecog_performance_status"] = ecog_v

                karn_v = _safe_float(fu.get("karnofsky_performance_status"))
                if karn_v is not None and 0.0 <= karn_v <= 100.0:
                    f_vis["karnofsky_performance_status"] = karn_v

                prog = str(fu.get("progression_or_recurrence") or "").strip().lower()
                if prog in ("yes", "true", "1"):
                    f_vis["progression_or_recurrence"] = 1.0
                elif prog in ("no", "false", "0"):
                    f_vis["progression_or_recurrence"] = 0.0

                resp = str(fu.get("disease_response") or "").strip().lower()
                if "tumor free" in resp or "complete" in resp:
                    f_vis["disease_response_complete"] = 1.0
                elif "with tumor" in resp or "progressive" in resp or "partial" in resp:
                    f_vis["disease_response_complete"] = 0.0

    return records


# ---------------------------------------------------------------------------
# 2. Radiology Imaging (`1_raw/tcia/*.zip` & `.nii[.gz]` -> Canonical RAS+ `.nii.gz`)
# ---------------------------------------------------------------------------
def _write_nifti1_gz_pure(arr_ras: np.ndarray, affine_ras: np.ndarray, out_path: Path) -> None:
    """Zero-dependency NIfTI-1 `.nii.gz` writer used when `nibabel` is absent."""
    vol = np.asfortranarray(arr_ras, dtype="<f4")
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume for NIfTI-1 export, got {vol.shape}")
    zooms = [float(np.linalg.norm(affine_ras[:3, j])) or 1.0 for j in range(3)]
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, vol.shape[0], vol.shape[1], vol.shape[2], 1, 1, 1, 1)
    struct.pack_into("<hh", hdr, 70, 16, 32)  # FLOAT32
    struct.pack_into("<8f", hdr, 76, 1.0, zooms[0], zooms[1], zooms[2], 0.0, 0.0, 0.0, 0.0)
    struct.pack_into("<fff", hdr, 108, 352.0, 1.0, 0.0)
    struct.pack_into("<b", hdr, 123, 2)  # mm
    struct.pack_into("<hh", hdr, 252, 0, 1)  # sform_code = 1
    struct.pack_into("<4f", hdr, 280, *(float(x) for x in affine_ras[0]))
    struct.pack_into("<4f", hdr, 296, *(float(x) for x in affine_ras[1]))
    struct.pack_into("<4f", hdr, 312, *(float(x) for x in affine_ras[2]))
    hdr[344:348] = b"n+1\x00"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.parent / f".tmp_{out_path.name}"
    with gzip.open(tmp_p, "wb", compresslevel=6) as gz_fh:
        gz_fh.write(bytes(hdr))
        gz_fh.write(vol.tobytes(order="F"))
    tmp_p.replace(out_path)


def _save_canonical_nifti(arr: np.ndarray, affine: np.ndarray, out_path: Path) -> None:
    try:
        import nibabel as nib

        img = nib.Nifti1Image(arr.astype(np.float32), affine.astype(np.float32))
        canon = nib.as_closest_canonical(img)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_path.parent / f".tmp_{out_path.name}.nii.gz"
        nib.save(canon, str(tmp_p))
        tmp_p.replace(out_path)
    except ImportError:
        from mulbio.data.tensorize import _reorient_axis_aligned_ras

        arr_ras, aff_ras = _reorient_axis_aligned_ras(arr.astype(np.float32), affine.astype(np.float32))
        _write_nifti1_gz_pure(arr_ras, aff_ras, out_path)


_BARE_NON_FINITE_RE = re.compile(r"-?\b(?:nan|inf(?:inity)?)\b", re.IGNORECASE)


def _replace_bare_non_finite(text: str) -> tuple[str, int]:
    """Replace bare non-finite tokens outside string literals with `null`.

    Walks the text tracking string state so a series described as "Infinity Scan",
    or a key named `NaNPolicy`, is left alone -- only unquoted value positions are
    rewritten.
    """
    out: list[str] = []
    count = 0
    i = 0
    n = len(text)
    in_string = False
    while i < n:
        ch = text[i]
        if in_string:
            if ch == "\\":
                out.append(text[i : i + 2])
                i += 2
                continue
            out.append(ch)
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        match = _BARE_NON_FINITE_RE.match(text, i)
        if match:
            out.append("null")
            count += 1
            i = match.end()
            continue
        out.append(ch)
        i += 1
    return "".join(out), count


def _read_dcm2niix_sidecar(sidecar_path: Path) -> dict[str, Any]:
    """Read a dcm2niix BIDS sidecar without letting a malformed one abort the cohort.

    dcm2niix writes bare `nan`, `-nan`, `inf` and `-inf` for non-finite DICOM
    floats. Those are not JSON -- Python accepts only the capitalised `NaN`,
    `Infinity` and `-Infinity` spellings -- so one series with an unset echo time
    raised `JSONDecodeError` and killed a 2,000-case run partway through.

    By the time this is called the volume has already been written, so the
    sidecar is optional metadata and must never be fatal. Non-finite tokens are
    replaced with `null` rather than a float NaN, so what we carry forward stays
    serialisable as strict JSON. Anything still unparseable is reported with its
    position and offending line, then dropped.
    """
    try:
        text = sidecar_path.read_text(encoding="utf-8")
    except OSError as err:
        print(
            f"  [WARN:cptac] Could not read sidecar {sidecar_path.name}: {err}; "
            "continuing without its metadata.",
            file=sys.stderr,
        )
        return {}

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as first_err:
        repaired, n_fixed = _replace_bare_non_finite(text)
        if n_fixed:
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError:
                pass
            else:
                print(
                    f"  [WARN:cptac] Sidecar {sidecar_path.name}: replaced {n_fixed} "
                    "non-finite value(s) with null (dcm2niix writes bare `nan`/`inf`).",
                    file=sys.stderr,
                )
                return parsed if isinstance(parsed, dict) else {}
        lines = text.splitlines()
        excerpt = (
            lines[first_err.lineno - 1].strip()[:120]
            if 0 < first_err.lineno <= len(lines)
            else ""
        )
        print(
            f"  [WARN:cptac] Unparseable sidecar {sidecar_path.name} at line "
            f"{first_err.lineno} col {first_err.colno}: {first_err.msg}; continuing "
            f"without its metadata. Offending line: {excerpt!r}",
            file=sys.stderr,
        )
        return {}

    return parsed if isinstance(parsed, dict) else {}


def _convert_dicom_files_to_nifti(
    dcm_files: list[Path],
    out_nii_path: Path,
) -> dict[str, Any] | None:
    """Assemble a 3D DICOM series into a canonical RAS+ `.nii.gz` volume + metadata."""
    dcm2niix = shutil.which("dcm2niix")
    if dcm2niix is not None and dcm_files:
        with temp_scratch_dir(out_nii_path.parent, prefix=".dcm2niix_") as scratch:
            in_dir = scratch / "in"
            out_dir = scratch / "out"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, fp in enumerate(dcm_files):
                shutil.copy2(fp, in_dir / f"slice_{idx:05d}.dcm")
            subprocess.run(
                [dcm2niix, "-z", "y", "-b", "y", "-f", "vol", "-o", str(out_dir), str(in_dir)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            niis = sorted(out_dir.glob("*.nii.gz"))
            if niis:
                import nibabel as nib

                loaded = nib.as_closest_canonical(nib.load(str(niis[0])))
                arr = np.asarray(loaded.get_fdata(dtype=np.float32), dtype=np.float32)
                if arr.ndim == 4:
                    arr = arr[..., 0]
                if arr.ndim == 3 and min(arr.shape) >= 4:
                    _save_canonical_nifti(arr, np.asarray(loaded.affine, dtype=np.float32), out_nii_path)
                    j_files = sorted(out_dir.glob("*.json"))
                    j_meta = _read_dcm2niix_sidecar(j_files[0]) if j_files else {}
                    return j_meta

    try:
        import pydicom
    except ImportError as exc:
        raise RuntimeError(
            f"Converting CPTAC DICOM series requires either `dcm2niix` on PATH or `pydicom`.\n"
            f"{install_hint('mulbio')}"
        ) from exc

    slices: list[tuple[float, np.ndarray, Any]] = []
    first_ds: Any = None
    row_cos = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    col_cos = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    slice_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for fp in dcm_files:
        try:
            ds = pydicom.dcmread(str(fp))
            if not hasattr(ds, "pixel_array"):
                continue
            px = np.asarray(ds.pixel_array, dtype=np.float32)
            if px.ndim == 3 and px.shape[0] > 3 and px.shape[-1] not in (3, 4):
                # Multi-frame 3D DICOM in single file
                slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
                inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
                vol_mf = np.transpose(px * slope + inter, (2, 1, 0))
                aff = np.diag([1.0, 1.0, 1.0, 1.0]).astype(np.float32)
                _save_canonical_nifti(vol_mf, aff, out_nii_path)
                return {
                    "Modality": str(getattr(ds, "Modality", "MR")),
                    "SeriesDescription": str(getattr(ds, "SeriesDescription", "series")),
                    "BodyPartExamined": str(getattr(ds, "BodyPartExamined", "")),
                    "StudyDate": str(getattr(ds, "StudyDate", "")),
                }
            if px.ndim != 2:
                continue

            if first_ds is None:
                first_ds = ds
                iop = getattr(ds, "ImageOrientationPatient", None)
                if iop is not None and len(iop) >= 6:
                    row_cos = np.array([float(iop[0]), float(iop[1]), float(iop[2])], dtype=np.float64)
                    col_cos = np.array([float(iop[3]), float(iop[4]), float(iop[5])], dtype=np.float64)
                    norm = np.cross(row_cos, col_cos)
                    if np.linalg.norm(norm) > 1e-6:
                        slice_normal = norm / np.linalg.norm(norm)

            ipp = getattr(ds, "ImagePositionPatient", None)
            if ipp is not None and len(ipp) >= 3:
                pos_vec = np.array([float(ipp[0]), float(ipp[1]), float(ipp[2])], dtype=np.float64)
                proj = float(np.dot(pos_vec, slice_normal))
            else:
                proj = float(getattr(ds, "InstanceNumber", len(slices)) or len(slices))

            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            slices.append((proj, px * slope + inter, ds))
        except Exception:
            continue

    if len(slices) < 3 or first_ds is None:
        return None

    slices.sort(key=lambda t: t[0])
    ref_hw = slices[0][1].shape
    matched = [s for s in slices if s[1].shape == ref_hw]
    if len(matched) < 3:
        return None

    # Stack as (X=col, Y=row, Z=slice) so indices align with DICOM PixelSpacing [row_mm, col_mm]
    vol = np.stack([s[1].T for s in matched], axis=-1).astype(np.float32)

    ps = getattr(first_ds, "PixelSpacing", [1.0, 1.0])
    row_mm = float(ps[0]) if len(ps) >= 1 and float(ps[0]) > 0 else 1.0
    col_mm = float(ps[1]) if len(ps) >= 2 and float(ps[1]) > 0 else 1.0
    dz_diffs = [abs(matched[i + 1][0] - matched[i][0]) for i in range(len(matched) - 1)]
    dz_nonzero = [d for d in dz_diffs if d > 1e-4]
    slice_mm = (
        float(np.median(dz_nonzero))
        if dz_nonzero
        else float(getattr(first_ds, "SliceThickness", 1.0) or 1.0)
    )

    origin_lps = np.array(getattr(matched[0][2], "ImagePositionPatient", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
    # DICOM is LPS (+Left, +Posterior, +Superior); NIfTI RAS+ flips X and Y signs
    lps_to_ras = np.diag([-1.0, -1.0, 1.0])
    aff_ras = np.eye(4, dtype=np.float64)
    aff_ras[:3, 0] = lps_to_ras @ (row_cos * col_mm)
    aff_ras[:3, 1] = lps_to_ras @ (col_cos * row_mm)
    aff_ras[:3, 2] = lps_to_ras @ (slice_normal * slice_mm)
    aff_ras[:3, 3] = lps_to_ras @ origin_lps

    _save_canonical_nifti(vol, aff_ras.astype(np.float32), out_nii_path)
    return {
        "Modality": str(getattr(first_ds, "Modality", "MR")),
        "SeriesDescription": str(getattr(first_ds, "SeriesDescription", "series")),
        "BodyPartExamined": str(getattr(first_ds, "BodyPartExamined", "")),
        "StudyDate": str(getattr(first_ds, "StudyDate", "")),
    }


def preprocess_cptac_imaging(
    *,
    raw_dir: Path,
    tier2_root: Path,
    clinical_records: dict[str, SubjectClinicalRecord],
    allowed_sids: set[str] | None,
    max_subjects: int | None,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> tuple[int, dict[str, str]]:
    """Convert raw TCIA DICOM series `.zip`s and `.nii[.gz]` scans; returns `(count, earliest_t0_by_sid)`."""
    meta_by_zip: dict[str, dict[str, Any]] = {}
    meta_jsonl = raw_dir / "tcia" / "series_metadata.jsonl"
    if meta_jsonl.is_file():
        for line in meta_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("rel_zip_path"):
                meta_by_zip[str(row["rel_zip_path"])] = row

    # Discover `.zip` series under `1_raw/tcia/` and any pre-converted `.nii[.gz]` under `1_raw/`
    candidates: list[tuple[str, Path, str, dict[str, Any]]] = []
    tcia_root = raw_dir / "tcia"
    if tcia_root.is_dir():
        for zp in sorted(tcia_root.rglob("*.zip")):
            rel = zp.relative_to(raw_dir).as_posix()
            s_meta = meta_by_zip.get(rel, {})
            parts = zp.relative_to(tcia_root).parts
            coll = str(s_meta.get("Collection") or (parts[0] if len(parts) >= 2 else "CPTAC"))
            raw_pid = str(s_meta.get("PatientID") or (parts[1] if len(parts) >= 3 else zp.stem))
            sid = canonicalize_cptac_sid(raw_pid)
            if sid and (allowed_sids is None or sid in allowed_sids):
                candidates.append((sid, zp, coll, s_meta))

    for nii_p in sorted(raw_dir.rglob("*")):
        if not nii_p.is_file() or nii_p.name.startswith("."):
            continue
        if not nii_p.name.lower().endswith((".nii.gz", ".nii")):
            continue
        # Infer subject ID and collection from path components or filename
        sid = ""
        coll = "CPTAC"
        for token in reversed((nii_p.stem.split(".")[0], *nii_p.relative_to(raw_dir).parts)):
            if token.upper().startswith("CPTAC-"):
                coll = token.upper()
            m_c = CPTAC_CASE_ID_RE.match(token)
            if m_c and not sid:
                sid = canonicalize_cptac_sid(m_c.group(1))
        if not sid:
            sid = canonicalize_cptac_sid(nii_p.parent.name)
        if sid and (allowed_sids is None or sid in allowed_sids):
            candidates.append((sid, nii_p, coll, {}))

    if not candidates:
        return 0, {}

    by_sid: dict[str, list[tuple[Path, str, dict[str, Any]]]] = defaultdict(list)
    for sid, path_item, coll, sm in candidates:
        by_sid[sid].append((path_item, coll, sm))

    target_sids = sorted(by_sid.keys())
    if max_subjects is not None:
        target_sids = target_sids[:max_subjects]

    if dry_run:
        n_tot = sum(len(by_sid[s]) for s in target_sids)
        print(f"[DRY-RUN:cptac:im] Would convert {n_tot:,} imaging series across {len(target_sids):,} subject(s).")
        return n_tot, {}

    written = 0
    earliest_t0: dict[str, str] = {}

    for sid in target_sids:
        clin = clinical_records.get(sid)
        prim_site = clin.primary_site if clin else ""
        staged_items: list[tuple[str, str, str, Path, dict[str, Any]]] = []

        with temp_scratch_dir(tier2_root, prefix=f".im_{sid}_") as scratch:
            for ord_i, (src_p, coll, s_meta) in enumerate(by_sid[sid], start=1):
                ensure_free_space(tier2_root, extra_bytes=64 * (1024**2), min_free_gb=min_free_gb)
                tmp_nii = scratch / f"series_{ord_i:03d}.nii.gz"
                extracted_meta: dict[str, Any] = {}

                if src_p.name.lower().endswith(".zip"):
                    dcm_dir = scratch / f"dcm_{ord_i:03d}"
                    dcm_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(src_p, "r") as zf:
                        for member in zf.infolist():
                            if member.is_dir() or Path(member.filename).name.startswith("."):
                                continue
                            out_f = dcm_dir / f"{len(list(dcm_dir.iterdir())):05d}.dcm"
                            with zf.open(member) as src_fh, open(out_f, "wb") as dst_fh:
                                shutil.copyfileobj(src_fh, dst_fh)
                    conv = _convert_dicom_files_to_nifti(sorted(dcm_dir.glob("*.dcm")), tmp_nii)
                    shutil.rmtree(dcm_dir, ignore_errors=True)
                    if conv is None or not tmp_nii.is_file():
                        continue
                    extracted_meta = conv
                else:
                    # Direct NIfTI in 1_raw
                    from mulbio.data.tensorize import _load_nifti1_pure, _try_nibabel

                    nib_mod = _try_nibabel()
                    if nib_mod is not None:
                        im_obj = nib_mod.as_closest_canonical(nib_mod.load(str(src_p)))
                        arr = np.asarray(im_obj.get_fdata(dtype=np.float32), dtype=np.float32)
                        if arr.ndim == 4:
                            arr = arr[..., 0]
                        _save_canonical_nifti(arr, np.asarray(im_obj.affine, dtype=np.float32), tmp_nii)
                    else:
                        arr_p, aff_p, _ = _load_nifti1_pure(src_p)
                        _write_nifti1_gz_pure(arr_p, aff_p, tmp_nii)

                merged_meta = {**extracted_meta, **s_meta}
                raw_date = str(merged_meta.get("StudyDate") or "").strip()
                acq_iso = (
                    normalize_dicom_dt(raw_date.replace("-", ""))
                    if raw_date
                    else None
                ) or DEFAULT_INDEX_DATE_ISO
                acq_iso = acq_iso[:10]

                bp = _infer_body_part(
                    coll,
                    str(merged_meta.get("BodyPartExamined") or ""),
                    prim_site,
                )
                mod_tag = str(merged_meta.get("Modality") or "MR").upper()
                desc_raw = str(merged_meta.get("SeriesDescription") or src_p.stem.split(".")[0])
                desc_clean = re.sub(r"[^A-Za-z0-9_-]+", "-", f"{mod_tag}_{desc_raw}").strip("-")[:48] or mod_tag
                staged_items.append((acq_iso, bp, f"{desc_clean}_s{ord_i:02d}", tmp_nii, merged_meta))

            if not staged_items:
                continue

            staged_items.sort(key=lambda x: x[0])
            existing_tl = read_subject_timeline(DATASET_NAME, "2_preprocessed", sid) or {}
            old_t0 = existing_tl.get("t0_iso")
            t0_iso = (
                min((staged_items[0][0], str(old_t0)), key=lambda s: parse_iso_timestamp(s))
                if (isinstance(old_t0, str) and old_t0)
                else staged_items[0][0]
            )
            t0_iso = rebase_subject_t0_if_earlier(DATASET_NAME, "2_preprocessed", sid, t0_iso)
            earliest_t0[sid] = t0_iso

            for acq_iso, bp, desc, tmp_nii, merged_meta in staged_items:
                out_bp_dir = get_subject_dir(DATASET_NAME, "2_preprocessed", sid, "im") / bp
                out_bp_dir.mkdir(parents=True, exist_ok=True)
                fname = format_temporal_filename(
                    acq_iso=acq_iso,
                    t0_iso=t0_iso,
                    descriptor=desc,
                    ext=".nii.gz",
                )
                final_nii = out_bp_dir / fname
                if final_nii.is_file() and not overwrite:
                    continue
                shutil.move(str(tmp_nii), str(final_nii))
                sidecar = final_nii.with_name(fname[: -len(".nii.gz")] + ".json")
                sidecar.write_text(
                    json.dumps(
                        {
                            "Modality": str(merged_meta.get("Modality") or "MR"),
                            "SeriesDescription": str(merged_meta.get("SeriesDescription") or desc),
                            "BodyPartExamined": bp,
                            "Collection": str(merged_meta.get("Collection") or "CPTAC"),
                            "mulbio_acq_date_iso": acq_iso,
                            "mulbio_t0_iso": t0_iso,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                written += 1

            upsert_subject_timeline(
                dataset=DATASET_NAME,
                tier="2_preprocessed",
                subject_id=sid,
                modality="im",
                candidate_t0_iso=t0_iso,
                t0_source="earliest_tcia_study_date",
            )

    return written, earliest_t0


# ---------------------------------------------------------------------------
# 3. Genomics: Controlled VCFs + Open-Access Somatic `.maf[.gz]` -> `static_variants.npz`
# ---------------------------------------------------------------------------
GDC_UUID_ALIQUOT_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{6,12}(?:_[A-Za-z0-9]+)*$"
)
UUID_PREFIX_IN_FILENAME_RE = re.compile(
    r"^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})_"
)


def _build_gdc_id_maps(
    raw_dir: Path, clinical_records: dict[str, SubjectClinicalRecord]
) -> tuple[dict[str, str], dict[str, str]]:
    """Build `(file_id -> submitter_id, case_uuid_or_prefix -> submitter_id)` from GDC manifests."""
    file_to_sid: dict[str, str] = {}
    uuid_to_sid: dict[str, str] = {}

    cases_p = raw_dir / "gdc" / "cases_clinical.json"
    if cases_p.is_file():
        try:
            raw_cases = json.loads(cases_p.read_text(encoding="utf-8"))
            if isinstance(raw_cases, dict):
                raw_cases = raw_cases.get("cases", raw_cases.get("data", {}).get("hits", []))
            for item in raw_cases:
                if not isinstance(item, dict):
                    continue
                sub = canonicalize_cptac_sid(str(item.get("submitter_id") or ""))
                cid = str(item.get("case_id") or item.get("id") or "").strip().lower()
                if sub and cid:
                    uuid_to_sid[cid] = sub
                    uuid_to_sid[cid[:30]] = sub
        except Exception:
            pass

    man_p = raw_dir / "gdc" / "files_manifest.json"
    if man_p.is_file():
        try:
            raw_files = json.loads(man_p.read_text(encoding="utf-8"))
            if isinstance(raw_files, dict):
                raw_files = raw_files.get("files", raw_files.get("data", {}).get("hits", []))
            for gf in raw_files:
                if not isinstance(gf, dict):
                    continue
                fid = str(gf.get("file_id") or "").strip().lower()
                f_cases = [
                    canonicalize_cptac_sid(str(c.get("submitter_id") or ""))
                    for c in (gf.get("cases") or [])
                    if isinstance(c, dict) and c.get("submitter_id")
                ]
                f_cases = [s for s in dict.fromkeys(f_cases) if s]
                if fid and len(f_cases) == 1:
                    file_to_sid[fid] = f_cases[0]
                for c in (gf.get("cases") or []):
                    if isinstance(c, dict) and c.get("case_id") and c.get("submitter_id"):
                        cid = str(c["case_id"]).strip().lower()
                        sub = canonicalize_cptac_sid(str(c["submitter_id"]))
                        if cid and sub:
                            uuid_to_sid[cid] = sub
                            uuid_to_sid[cid[:30]] = sub
        except Exception:
            pass

    for sid in clinical_records:
        uuid_to_sid.setdefault(sid.lower(), sid)
    return file_to_sid, uuid_to_sid


def _resolve_maf_row_sid(
    parts: list[str],
    col_idx: dict[str, int],
    *,
    file_sid: str,
    uuid_to_sid: dict[str, str],
) -> str:
    for col in ("case_submitter_id", "Tumor_Sample_Barcode", "Matched_Norm_Sample_Barcode"):
        if col in col_idx and col_idx[col] < len(parts):
            raw_val = parts[col_idx[col]].strip()
            if not raw_val:
                continue
            if CPTAC_CASE_ID_RE.match(raw_val):
                return canonicalize_cptac_sid(raw_val)
            low_base = raw_val.split("_", 1)[0].lower()
            if low_base in uuid_to_sid:
                return uuid_to_sid[low_base]

    if "case_id" in col_idx and col_idx["case_id"] < len(parts):
        cid = parts[col_idx["case_id"]].strip().lower()
        if cid and (cid in uuid_to_sid or cid[:30] in uuid_to_sid):
            return uuid_to_sid.get(cid) or uuid_to_sid[cid[:30]]

    if file_sid:
        return file_sid

    for col in ("case_submitter_id", "Tumor_Sample_Barcode", "Matched_Norm_Sample_Barcode"):
        if col in col_idx and col_idx[col] < len(parts):
            raw_val = parts[col_idx[col]].strip()
            if raw_val and not GDC_UUID_ALIQUOT_RE.match(raw_val):
                return canonicalize_cptac_sid(raw_val)
    return ""


def cleanup_orphan_uuid_subject_dirs(tier_root: Path) -> int:
    if not tier_root.is_dir():
        return 0
    removed = 0
    for sub in sorted(tier_root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        if GDC_UUID_ALIQUOT_RE.match(sub.name):
            children = {p.name for p in sub.iterdir()}
            if children <= {"gen", "subject_timeline.json"}:
                shutil.rmtree(sub)
                removed += 1
    return removed


def preprocess_cptac_mafs(
    *,
    raw_dir: Path,
    tier2_root: Path,
    clinical_records: dict[str, SubjectClinicalRecord] | None = None,
    allowed_sids: set[str] | None,
    max_subjects: int | None,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> int:
    """Stream GDC open-access `.maf[.gz]` somatic mutation tables into `gen/static_variants.npz`."""
    maf_files = [
        p
        for p in sorted(raw_dir.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.name.lower().endswith((".maf", ".maf.gz"))
    ]
    if not maf_files:
        return 0

    file_to_sid, uuid_to_sid = _build_gdc_id_maps(raw_dir, clinical_records or {})

    if not dry_run:
        cleaned_t2 = cleanup_orphan_uuid_subject_dirs(tier2_root)
        cleaned_t3 = cleanup_orphan_uuid_subject_dirs(get_tier_dir(DATASET_NAME, "3_tensor"))
        if cleaned_t2 or cleaned_t3:
            print(
                f"[2_preprocess:cptac:gen] Cleaned {cleaned_t2:,} Tier-2 and {cleaned_t3:,} Tier-3 "
                "orphaned GDC aliquot-UUID folder(s)."
            )

    calls_by_sid: dict[str, dict[tuple[int, int, int], int]] = defaultdict(dict)
    catalog_meta: dict[int, tuple[str, int, str, str, set[str], str, str]] = {}

    for mf in maf_files:
        m_uuid = UUID_PREFIX_IN_FILENAME_RE.match(mf.name)
        file_sid = file_to_sid.get(m_uuid.group(1).lower(), "") if m_uuid else ""
        if not file_sid and mf.parent.name not in ("maf", "gdc", "1_raw"):
            cand_parent = canonicalize_cptac_sid(mf.parent.name)
            if cand_parent and not GDC_UUID_ALIQUOT_RE.match(cand_parent):
                file_sid = cand_parent

        with open_text_stream(mf) as fh:
            header: list[str] | None = None
            col_idx: dict[str, int] = {}
            for raw_line in fh:
                if not raw_line or raw_line.startswith("#"):
                    continue
                parts = raw_line.rstrip("\r\n").split("\t")
                if header is None:
                    header = parts
                    col_idx = {c.strip(): i for i, c in enumerate(header)}
                    continue
                if len(parts) < 6:
                    continue

                sid = _resolve_maf_row_sid(
                    parts, col_idx, file_sid=file_sid, uuid_to_sid=uuid_to_sid
                )
                if not sid or (allowed_sids is not None and sid not in allowed_sids):
                    continue

                if "FILTER" in col_idx and col_idx["FILTER"] < len(parts):
                    flt = parts[col_idx["FILTER"]].strip()
                    if flt and flt.upper() not in {"PASS", "."}:
                        continue

                chrom_s = parts[col_idx.get("Chromosome", 4)].strip()
                c_id = CHROM_TO_ID.get(chrom_s)
                if c_id is None:
                    continue
                try:
                    pos_i = int(parts[col_idx.get("Start_Position", 5)].strip())
                except ValueError:
                    continue

                ref = parts[col_idx.get("Reference_Allele", 10)].strip().upper()
                a1 = (
                    parts[col_idx["Tumor_Seq_Allele1"]].strip().upper()
                    if "Tumor_Seq_Allele1" in col_idx and col_idx["Tumor_Seq_Allele1"] < len(parts)
                    else ref
                )
                a2 = (
                    parts[col_idx["Tumor_Seq_Allele2"]].strip().upper()
                    if "Tumor_Seq_Allele2" in col_idx and col_idx["Tumor_Seq_Allele2"] < len(parts)
                    else ""
                )
                alt = a2 if (a2 and a2 != ref) else (a1 if (a1 and a1 != ref) else "")
                if not ref or not alt or ref == "-" or alt == "-":
                    ref = ref if ref and ref != "-" else "N"
                    alt = alt if alt and alt != "-" else "DEL"
                if ref == alt:
                    continue

                gene_sym = (
                    parts[col_idx["Hugo_Symbol"]].strip()
                    if "Hugo_Symbol" in col_idx and col_idx["Hugo_Symbol"] < len(parts)
                    else ""
                )
                if gene_sym.lower() in {"unknown", ".", "na", "--"}:
                    gene_sym = ""
                hgvsp = ""
                for p_col in ("HGVSp_Short", "HGVSp", "Variant_Classification"):
                    if p_col in col_idx and col_idx[p_col] < len(parts):
                        val_p = parts[col_idx[p_col]].strip()
                        if val_p and val_p not in {".", "NA", "--"}:
                            hgvsp = val_p
                            break

                dosage = 2 if (a1 == alt and a2 == alt) else 1
                v_hash = hash_variant_id(c_id, pos_i, ref, alt)
                key = (c_id, pos_i, v_hash)
                if dosage > calls_by_sid[sid].get(key, 0):
                    calls_by_sid[sid][key] = dosage

                cat_entry = catalog_meta.get(v_hash)
                if cat_entry is None:
                    catalog_meta[v_hash] = (
                        ID_TO_CHROM.get(c_id, f"chr{c_id}"),
                        pos_i,
                        ref,
                        alt,
                        {sid},
                        gene_sym,
                        hgvsp,
                    )
                else:
                    cat_entry[4].add(sid)

    if not calls_by_sid:
        return 0

    target_sids = sorted(calls_by_sid.keys())
    if max_subjects is not None:
        existing_t2 = (
            {p.name for p in tier2_root.iterdir() if p.is_dir() and not p.name.startswith(".")}
            if tier2_root.is_dir()
            else set()
        )
        known_clin = set(clinical_records or {})
        target_sids.sort(key=lambda s: (0 if (s in existing_t2 or s in known_clin) else 1, s))
        target_sids = sorted(target_sids[:max_subjects])

    if dry_run:
        print(f"[DRY-RUN:cptac:gen-maf] Would write `static_variants.npz` for {len(target_sids):,} subject(s).")
        return len(target_sids)

    ensure_free_space(tier2_root, extra_bytes=64 * (1024**2), min_free_gb=min_free_gb)
    written = 0
    for sid in target_sids:
        gen_dir = get_subject_dir(DATASET_NAME, "2_preprocessed", sid, "gen")
        npz_path = gen_dir / "static_variants.npz"
        merged_calls = dict(calls_by_sid[sid])

        if npz_path.is_file() and not overwrite:
            with np.load(npz_path) as existing:
                for c_v, p_v, h_v, d_v in zip(
                    existing["chrom_id"].tolist(),
                    existing["pos"].tolist(),
                    existing["allele_hash"].tolist(),
                    existing["dosage"].tolist(),
                    strict=True,
                ):
                    k = (int(c_v), int(p_v), int(h_v))
                    merged_calls[k] = max(int(d_v), merged_calls.get(k, 0))

        ordered = sorted(merged_calls.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]))
        with atomic_subject_dir(gen_dir) as staging:
            np.savez_compressed(
                staging / "static_variants.npz",
                chrom_id=np.array([k[0] for k, _ in ordered], dtype=np.uint8),
                pos=np.array([k[1] for k, _ in ordered], dtype=np.int32),
                allele_hash=np.array([k[2] for k, _ in ordered], dtype=np.uint64),
                dosage=np.array([v for _, v in ordered], dtype=np.uint8),
            )

        upsert_subject_timeline(
            dataset=DATASET_NAME,
            tier="2_preprocessed",
            subject_id=sid,
            modality="gen",
            static_covariates={"num_nonref_variants": int(len(ordered))},
        )
        written += 1

    cat_path = tier2_root / "unique_variants.tsv.gz"
    existing_cat: dict[int, tuple[str, int, str, str, int, str, str]] = {}
    if cat_path.is_file():
        with gzip.open(cat_path, "rt", encoding="utf-8") as gzf:
            for line in gzf:
                if line.startswith("allele_hash"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if len(cols) >= 6:
                    existing_cat[int(cols[0])] = (
                        cols[1],
                        int(cols[2]),
                        cols[3],
                        cols[4],
                        int(cols[5]),
                        cols[6] if len(cols) >= 7 else "",
                        cols[7] if len(cols) >= 8 else "",
                    )

    for vh, (c_str, pos_i, ref, alt, carriers, g_sym, hgvsp) in catalog_meta.items():
        if vh in existing_cat:
            prev_c = existing_cat[vh]
            existing_cat[vh] = (
                prev_c[0],
                prev_c[1],
                prev_c[2],
                prev_c[3],
                max(prev_c[4], len(carriers)),
                g_sym or prev_c[5],
                hgvsp or prev_c[6],
            )
        else:
            existing_cat[vh] = (c_str, pos_i, ref, alt, len(carriers), g_sym, hgvsp)

    tmp_cat = tier2_root / ".tmp_unique_variants.tsv.gz"
    with gzip.open(tmp_cat, "wt", encoding="utf-8") as gz_out:
        gz_out.write("allele_hash\tchrom\tpos\tref\talt\tcarrier_count\tgene\thgvsp\n")
        for vh in sorted(existing_cat.keys()):
            c_str, pos_i, ref, alt, cnt, g_sym, hgvsp = existing_cat[vh]
            gz_out.write(f"{vh}\t{c_str}\t{pos_i}\t{ref}\t{alt}\t{cnt}\t{g_sym}\t{hgvsp}\n")
    tmp_cat.replace(cat_path)
    return written


# ---------------------------------------------------------------------------
# 4. Pathology & Clinical Notes (`ehr_txt/*.json`)
# ---------------------------------------------------------------------------
def _extract_report_text(path: Path) -> str:
    low = path.name.lower()
    if low.endswith((".txt", ".md")):
        return path.read_text(encoding="utf-8", errors="replace").strip()
    if low.endswith(".json"):
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(obj, dict):
            return str(obj.get("text") or obj.get("report_text") or "").strip()
        return ""
    if low.endswith(".pdf"):
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError:
            return ""
        try:
            reader = PdfReader(str(path))
            pages = [(pg.extract_text() or "").strip() for pg in reader.pages]
            return "\n\n".join(p for p in pages if p).strip()
        except Exception:
            return ""
    return ""


def preprocess_cptac_notes(
    *,
    raw_dir: Path,
    tier2_root: Path,
    t0_by_sid: dict[str, str],
    allowed_sids: set[str] | None,
    max_subjects: int | None,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> int:
    notes_root = raw_dir / "gdc" / "pathology_reports"
    if not notes_root.is_dir():
        return 0

    by_sid: dict[str, list[Path]] = defaultdict(list)
    for fp in sorted(notes_root.rglob("*")):
        if not fp.is_file() or fp.name.startswith("."):
            continue
        if not fp.name.lower().endswith((".pdf", ".txt", ".md", ".json")):
            continue
        sid = ""
        for part in reversed((fp.stem, *fp.relative_to(notes_root).parts)):
            m = CPTAC_CASE_ID_RE.match(part)
            if m:
                sid = canonicalize_cptac_sid(m.group(1))
                break
        if sid and (allowed_sids is None or sid in allowed_sids):
            by_sid[sid].append(fp)

    if not by_sid:
        return 0

    target_sids = sorted(by_sid.keys())
    if max_subjects is not None:
        target_sids = target_sids[:max_subjects]

    if dry_run:
        n_files = sum(len(by_sid[s]) for s in target_sids)
        print(f"[DRY-RUN:cptac:ehr_txt] Would extract {n_files:,} pathology report(s) across {len(target_sids):,} subject(s).")
        return n_files

    written = 0
    for sid in target_sids:
        existing_tl = read_subject_timeline(DATASET_NAME, "2_preprocessed", sid) or {}
        t0_iso = str(t0_by_sid.get(sid) or existing_tl.get("t0_iso") or DEFAULT_INDEX_DATE_ISO)[:10]
        out_txt_dir = get_subject_dir(DATASET_NAME, "2_preprocessed", sid, "ehr_txt")
        out_txt_dir.mkdir(parents=True, exist_ok=True)

        subj_wrote = 0
        for idx, fp in enumerate(by_sid[sid], start=1):
            fname = format_temporal_filename(
                acq_iso=t0_iso,
                t0_iso=t0_iso,
                descriptor=f"pathology_{idx:02d}",
                ext=".json",
            )
            out_json = out_txt_dir / fname
            if out_json.is_file() and not overwrite:
                continue
            text = _extract_report_text(fp)
            if len(text) < 20:
                continue
            ensure_free_space(tier2_root, extra_bytes=4 * (1024**2), min_free_gb=min_free_gb)
            payload = {
                "subject_id": sid,
                "note_id": fp.stem,
                "note_category": "pathology",
                "charttime_iso": f"{t0_iso}T09:00:00",
                "t0_iso": t0_iso,
                "text": text,
            }
            tmp_j = out_txt_dir / f".tmp_{fname}"
            tmp_j.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp_j.replace(out_json)
            written += 1
            subj_wrote += 1

        if subj_wrote > 0:
            upsert_subject_timeline(
                dataset=DATASET_NAME,
                tier="2_preprocessed",
                subject_id=sid,
                modality="ehr_txt",
                candidate_t0_iso=t0_iso,
                t0_source="cptac_diagnosis_index",
            )

    return written


# ---------------------------------------------------------------------------
# 5. Tabular Visits & Survival Timelines (`ehr_tab/visits.npz` + `subject_timeline.json`)
# ---------------------------------------------------------------------------
def write_clinical_visits_and_timelines(
    *,
    clinical_records: dict[str, SubjectClinicalRecord],
    t0_by_sid: dict[str, str],
    tier2_root: Path,
    allowed_sids: set[str] | None,
    max_subjects: int | None,
    min_free_gb: float,
    overwrite: bool,
    dry_run: bool,
) -> int:
    if not clinical_records:
        return 0

    target_sids = sorted(s for s in clinical_records if (allowed_sids is None or s in allowed_sids))
    if max_subjects is not None:
        target_sids = target_sids[:max_subjects]
    if not target_sids:
        return 0

    if dry_run:
        print(
            f"[DRY-RUN:cptac:ehr_tab] Would write `visits.npz` ({len(EHR_TAB_FEATURES)} oncology features) "
            f"& survival timelines for {len(target_sids):,} subject(s)."
        )
        return len(target_sids)

    tier2_root.mkdir(parents=True, exist_ok=True)
    ensure_free_space(tier2_root, extra_bytes=64 * (1024**2), min_free_gb=min_free_gb)

    tmp_feat = tier2_root / ".tmp_ehr_tab_features.json"
    tmp_feat.write_text(
        json.dumps({"dataset": DATASET_NAME, "feature_names": list(EHR_TAB_FEATURES)}, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_feat.replace(tier2_root / "ehr_tab_features.json")

    written = 0
    n_feat = len(EHR_TAB_FEATURES)

    for sid in target_sids:
        rec = clinical_records[sid]
        existing_tl = read_subject_timeline(DATASET_NAME, "2_preprocessed", sid) or {}
        t0_iso = str(t0_by_sid.get(sid) or existing_tl.get("t0_iso") or DEFAULT_INDEX_DATE_ISO)[:10]
        t0_dt = datetime.fromisoformat(t0_iso)

        out_dir = get_subject_dir(DATASET_NAME, "2_preprocessed", sid, "ehr_tab")
        npz_path = out_dir / "visits.npz"

        days_sorted = sorted(rec.visits_by_day.keys())
        if days_sorted and (overwrite or not npz_path.is_file()):
            n_vis = len(days_sorted)
            values = np.zeros((n_vis, n_feat), dtype=np.float32)
            obs_mask = np.zeros((n_vis, n_feat), dtype=np.uint8)
            dates_iso: list[str] = []

            for v_i, d_off in enumerate(days_sorted):
                dates_iso.append((t0_dt + timedelta(days=int(d_off))).strftime("%Y-%m-%d"))
                for fname, fval in rec.visits_by_day[d_off].items():
                    f_idx = FEAT_TO_IDX.get(fname)
                    if f_idx is not None and math.isfinite(fval):
                        values[v_i, f_idx] = float(fval)
                        obs_mask[v_i, f_idx] = 1

            if int(obs_mask.sum()) > 0:
                with atomic_subject_dir(out_dir) as staging:
                    np.savez_compressed(
                        staging / "visits.npz",
                        dates_iso=np.array(dates_iso),
                        values=values,
                        obs_mask=obs_mask,
                        t0_iso=np.array([t0_iso]),
                    )
                written += 1

        static_covs: dict[str, Any] = {
            "site_id": rec.project_id,
            "project_id": rec.project_id,
        }
        if rec.age_years is not None:
            static_covs["age_years"] = float(rec.age_years)
        if rec.sex is not None:
            static_covs["sex"] = rec.sex
        if rec.primary_site:
            static_covs["primary_site"] = rec.primary_site
        if rec.diagnosis:
            static_covs["diagnosis"] = rec.diagnosis
        if rec.ajcc_stage_raw:
            static_covs["ajcc_stage"] = rec.ajcc_stage_raw

        censoring: dict[str, Any] = {}
        if rec.deceased is True:
            censoring["deceased"] = True
            if rec.death_days is not None and rec.death_days >= 0.0:
                censoring["death_days_from_t0"] = round(float(rec.death_days), 4)
        elif rec.deceased is False:
            censoring["deceased"] = False
            if rec.last_followup_days is not None and rec.last_followup_days >= 0.0:
                censoring["censor_days_from_t0"] = round(float(rec.last_followup_days), 4)

        has_visits = (out_dir / "visits.npz").is_file()
        upsert_subject_timeline(
            dataset=DATASET_NAME,
            tier="2_preprocessed",
            subject_id=sid,
            modality="ehr_tab" if has_visits else None,
            candidate_t0_iso=t0_iso,
            t0_source="earliest_tcia_study_date" if sid in t0_by_sid else "gdc_diagnosis_index",
            date_shift_note="GDC relative days_to_* offsets anchored at subject t0_iso.",
            static_covariates=static_covs,
            censoring=censoring if censoring else None,
        )

    return written


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CPTAC Step 2 (1_raw GDC + TCIA -> 2_preprocessed/<sid>/{im,gen,ehr_tab,ehr_txt})."
    )
    p.add_argument("--source", type=Path, default=get_tier_dir(DATASET_NAME, "1_raw"))
    p.add_argument(
        "--modalities",
        nargs="+",
        choices=("im", "gen", "ehr_tab", "ehr_txt"),
        default=["im", "gen", "ehr_tab", "ehr_txt"],
    )
    p.add_argument("--subjects", nargs="+", default=None, help="Optional CPTAC submitter_ids.")
    p.add_argument("--max-subjects", type=int, default=0, help="Max subjects per modality (0 = ALL).")
    p.add_argument("--num-buckets", type=int, default=64, help="VCF binary spill buckets (default: 64).")
    p.add_argument("--snps-only", action="store_true", help="Restrict controlled VCF ingestion to SNPs.")
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = args.source.expanduser().resolve()
    if not raw_dir.is_dir():
        sys.exit(f"Error: CPTAC raw directory not found: {raw_dir}. Run `datasets/cptac/1_download.py` first.")

    tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    req = set(args.modalities)
    allowed = {canonicalize_cptac_sid(s) for s in args.subjects if canonicalize_cptac_sid(s)} if args.subjects else None
    limit = resolve_subject_limit(args.max_subjects)

    clinical_records = load_gdc_clinical_records(raw_dir)
    print(f"[2_preprocess:cptac] Indexed {len(clinical_records):,} GDC clinical/survival subject record(s).")

    try:
        n_im = 0
        t0_by_sid: dict[str, str] = {}
        if "im" in req:
            n_im, t0_by_sid = preprocess_cptac_imaging(
                raw_dir=raw_dir,
                tier2_root=tier2_root,
                clinical_records=clinical_records,
                allowed_sids=allowed,
                max_subjects=limit,
                min_free_gb=args.min_free_gb,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

        n_tab = 0
        if "ehr_tab" in req and clinical_records:
            n_tab = write_clinical_visits_and_timelines(
                clinical_records=clinical_records,
                t0_by_sid=t0_by_sid,
                tier2_root=tier2_root,
                allowed_sids=allowed,
                max_subjects=limit,
                min_free_gb=args.min_free_gb,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

        n_gen_vcf = 0
        n_gen_maf = 0
        if "gen" in req:
            n_gen_vcf = run_genomics_preprocess(
                dataset=DATASET_NAME,
                raw_source=raw_dir,
                subjects=sorted(allowed) if allowed else None,
                max_subjects=args.max_subjects,
                num_buckets=args.num_buckets,
                snps_only=args.snps_only,
                min_free_gb=args.min_free_gb,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            n_gen_maf = preprocess_cptac_mafs(
                raw_dir=raw_dir,
                tier2_root=tier2_root,
                clinical_records=clinical_records,
                allowed_sids=allowed,
                max_subjects=limit,
                min_free_gb=args.min_free_gb,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

        n_txt = 0
        if "ehr_txt" in req:
            n_txt = preprocess_cptac_notes(
                raw_dir=raw_dir,
                tier2_root=tier2_root,
                t0_by_sid=t0_by_sid,
                allowed_sids=allowed,
                max_subjects=limit,
                min_free_gb=args.min_free_gb,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    print(
        f"[DONE:cptac] Tier-2 ready in {tier2_root} | "
        f"im_volumes={n_im:,} | ehr_tab_subjects={n_tab:,} | "
        f"gen_vcf_subjects={n_gen_vcf:,} | gen_maf_subjects={n_gen_maf:,} | ehr_txt_notes={n_txt:,} "
        f"(RSS={current_rss_mb():.0f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
