#!/usr/bin/env python3
"""
datasets/eicu/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed) for eICU-CRD v2.0 and eICU-CRD Demo v2.0.1:
Streams raw eICU `.csv.gz` / `.csv` tables (`patient`, `lab`, `vitalPeriodic`,
`vitalAperiodic`, `diagnosis`) from `datasets/eicu/1_raw/` into memory-bounded
binary hash buckets and writes inspectable, un-normalized physiological arrays:

    datasets/eicu/2_preprocessed/<subject_id>/ehr_tab/static.npz
    datasets/eicu/2_preprocessed/<subject_id>/ehr_tab/visits.npz
    datasets/eicu/2_preprocessed/<subject_id>/subject_timeline.json
    datasets/eicu/2_preprocessed/ehr_tab_schema.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import inspect
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final, TextIO

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if __package__ in (None, "") and SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Split so the file can be type-checked: mypy sees only the real import, while at
# runtime the try/except below still installs the fallbacks. Unsplit, every stand-in
# is a second conflicting definition of an imported name.
if TYPE_CHECKING:
    from mulbio.data.utils import (
        DiskSpaceError,
        atomic_subject_dir,
        current_rss_mb,
        ensure_free_space,
        get_subject_dir,
        get_tier_dir,
        normalize_subject_id,
        open_text_stream,
        resolve_subject_limit,
        upsert_subject_timeline,
    )
else:
    try:
        from mulbio.data.utils import (
            DiskSpaceError,
            atomic_subject_dir,
            current_rss_mb,
            ensure_free_space,
            get_subject_dir,
            get_tier_dir,
            normalize_subject_id,
            open_text_stream,
            resolve_subject_limit,
            upsert_subject_timeline,
        )
    except ImportError:

        class DiskSpaceError(RuntimeError):
            pass

        def get_tier_dir(dataset: str, tier: str) -> Path:
            return REPO_ROOT / "datasets" / dataset / tier

        def get_subject_dir(dataset: str, tier: str, sid: str, modality: str) -> Path:
            return get_tier_dir(dataset, tier) / sid / modality

        def normalize_subject_id(raw_sid: str, dataset: str = "eicu") -> str:
            return re.sub(r"[^A-Za-z0-9._-]+", "_", raw_sid.strip()).strip("_")

        def resolve_subject_limit(max_subjects: int) -> int | None:
            return max_subjects if max_subjects and max_subjects > 0 else None

        def current_rss_mb() -> float:
            return 0.0

        def ensure_free_space(
            target_dir: Path, extra_bytes: int = 0, min_free_gb: float = 20.0
        ) -> None:
            target_dir.mkdir(parents=True, exist_ok=True)
            if min_free_gb <= 0:
                return
            free_b = shutil.disk_usage(target_dir).free
            if free_b - extra_bytes < int(min_free_gb * (1024**3)):
                raise DiskSpaceError(
                    f"Insufficient disk space in {target_dir} (< {min_free_gb:.1f} GB free)."
                )

        @contextmanager
        def atomic_subject_dir(target_dir: Path) -> Iterator[Path]:
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            staging = target_dir.parent / f".tmp_{target_dir.name}"
            if staging.exists():
                shutil.rmtree(staging)
            staging.mkdir(parents=True, exist_ok=True)
            try:
                yield staging
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                staging.replace(target_dir)
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)

        @contextmanager
        def open_text_stream(path: Path) -> Iterator[TextIO]:
            if path.suffix.lower() == ".gz":
                decomp = shutil.which("pigz") or shutil.which("gzip")
                if decomp is not None:
                    proc = subprocess.Popen(
                        [decomp, "-dc", str(path)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        bufsize=1024 * 1024,
                    )
                    try:
                        assert proc.stdout is not None
                        yield proc.stdout
                    finally:
                        if proc.stdout is not None:
                            proc.stdout.close()
                        if proc.poll() is None:
                            proc.terminate()
                        proc.wait()
                    return
                with gzip.open(
                    path, mode="rt", encoding="utf-8", errors="replace", newline=""
                ) as gz_fh:
                    yield gz_fh
                return
            with open(path, encoding="utf-8", errors="replace", newline="") as fh:
                yield fh

        def upsert_subject_timeline(**_: object) -> None:
            return None


DATASET_NAME = "eicu"
# Final so the literal type survives: `get_subject_dir` takes a
# Literal["im", "ehr_txt", "ehr_tab", "gen"], not a bare str.
MODALITY: Final = "ehr_tab"

STATIC_CONTINUOUS_FEATURES: tuple[str, ...] = (
    "age_years",
    "admission_height_cm",
    "admission_weight_kg",
    "bmi_kg_m2",
)
GENDER_CATEGORIES: tuple[str, ...] = ("female", "male", "other_unknown")
ETHNICITY_CATEGORIES: tuple[str, ...] = (
    "caucasian",
    "african_american",
    "hispanic",
    "asian",
    "native_american",
    "other_unknown",
)
UNITTYPE_CATEGORIES: tuple[str, ...] = (
    "med_surg_icu",
    "micu",
    "sicu",
    "cticu",
    "ccu_cticu",
    "csicu",
    "cardiac_icu",
    "neuro_icu",
)

STATIC_FEATURE_NAMES: tuple[str, ...] = (
    *STATIC_CONTINUOUS_FEATURES,
    *(f"gender_{g}" for g in GENDER_CATEGORIES),
    *(f"ethnicity_{e}" for e in ETHNICITY_CATEGORIES),
    *(f"unittype_{u}" for u in UNITTYPE_CATEGORIES),
)

VITAL_PERIODIC_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("vital_heartrate", "heartrate", 10.0, 300.0),
    ("vital_respiration", "respiration", 2.0, 100.0),
    ("vital_sao2", "sao2", 20.0, 100.0),
    ("vital_temperature_c", "temperature", 25.0, 45.0),
    ("vital_sbp_invasive", "systemicsystolic", 20.0, 350.0),
    ("vital_dbp_invasive", "systemicdiastolic", 10.0, 250.0),
    ("vital_map_invasive", "systemicmean", 15.0, 280.0),
    ("vital_cvp", "cvp", -10.0, 60.0),
    ("vital_etco2", "etco2", 5.0, 150.0),
)

VITAL_APERIODIC_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("vital_sbp_noninvasive", "noninvasivesystolic", 20.0, 350.0),
    ("vital_dbp_noninvasive", "noninvasivediastolic", 10.0, 250.0),
    ("vital_map_noninvasive", "noninvasivemean", 15.0, 280.0),
)

LAB_SPECS: tuple[tuple[str, tuple[str, ...], float, float], ...] = (
    ("lab_glucose", ("glucose", "bedside glucose"), 10.0, 2500.0),
    ("lab_sodium", ("sodium",), 90.0, 220.0),
    ("lab_potassium", ("potassium",), 1.0, 15.0),
    ("lab_chloride", ("chloride",), 50.0, 180.0),
    ("lab_bicarbonate", ("bicarbonate", "hco3", "total co2"), 2.0, 70.0),
    ("lab_bun", ("bun",), 1.0, 300.0),
    ("lab_creatinine", ("creatinine",), 0.1, 30.0),
    ("lab_calcium", ("calcium",), 2.0, 25.0),
    ("lab_ionized_calcium", ("ionized calcium",), 0.2, 10.0),
    ("lab_magnesium", ("magnesium",), 0.2, 15.0),
    ("lab_phosphate", ("phosphate",), 0.2, 25.0),
    ("lab_lactate", ("lactate",), 0.1, 40.0),
    ("lab_ph", ("ph",), 6.5, 8.0),
    ("lab_pao2", ("pao2",), 10.0, 700.0),
    ("lab_paco2", ("paco2",), 5.0, 200.0),
    ("lab_fio2", ("fio2",), 20.0, 100.0),
    ("lab_base_excess", ("base excess",), -40.0, 40.0),
    ("lab_wbc", ("wbc x 1000",), 0.05, 500.0),
    ("lab_hemoglobin", ("hgb",), 1.0, 28.0),
    ("lab_hematocrit", ("hct",), 5.0, 85.0),
    ("lab_platelets", ("platelets x 1000",), 1.0, 2000.0),
    ("lab_bilirubin_total", ("total bilirubin",), 0.05, 80.0),
    ("lab_ast", ("ast (sgot)",), 1.0, 25000.0),
    ("lab_alt", ("alt (sgpt)",), 1.0, 25000.0),
    ("lab_alk_phos", ("alkaline phosphatase",), 5.0, 5000.0),
    ("lab_albumin", ("albumin",), 0.3, 8.0),
    ("lab_inr", ("inr", "pt - inr"), 0.5, 25.0),
    ("lab_troponin_i", ("troponin - i",), 0.0, 500.0),
)

DIAGNOSIS_DOMAINS: tuple[str, ...] = (
    "dx_cardiovascular",
    "dx_pulmonary",
    "dx_renal",
    "dx_neurologic",
    "dx_gastrointestinal",
    "dx_infectious",
    "dx_endocrine",
    "dx_hematology_oncology",
)

DYNAMIC_CONTINUOUS_NAMES: tuple[str, ...] = (
    *(s[0] for s in VITAL_PERIODIC_SPECS),
    *(s[0] for s in VITAL_APERIODIC_SPECS),
    *(s[0] for s in LAB_SPECS),
)
DYNAMIC_FEATURE_NAMES: tuple[str, ...] = (*DYNAMIC_CONTINUOUS_NAMES, *DIAGNOSIS_DOMAINS)
NUM_DYN_CONTINUOUS = len(DYNAMIC_CONTINUOUS_NAMES)
NUM_DYN_TOTAL = len(DYNAMIC_FEATURE_NAMES)

FEAT_NAME_TO_IDX: dict[str, int] = {
    name: i for i, name in enumerate(DYNAMIC_FEATURE_NAMES)
}
LABNAME_TO_SPEC: dict[str, tuple[int, float, float, str]] = {
    alias: (FEAT_NAME_TO_IDX[feat_name], lo, hi, feat_name)
    for feat_name, aliases, lo, hi in LAB_SPECS
    for alias in aliases
}

# 26-byte packed spill record: sid_idx(u4), stay_id(i4), bin_idx(i4), feat_idx(u2), count(u4), sum_val(f8)
BIN_SPILL_STRUCT = struct.Struct("<IiiHId")
BIN_SPILL_DTYPE = np.dtype(
    [
        ("sid_idx", "<u4"),
        ("stay_id", "<i4"),
        ("bin_idx", "<i4"),
        ("feat_idx", "<u2"),
        ("count", "<u4"),
        ("sum_val", "<f8"),
    ]
)


@dataclass
class StayAnchor:
    stay_id: int
    hosp_stay_id: int
    sid: str
    sid_idx: int
    anchor_min_from_t0: float
    min_valid_offset_min: float
    max_valid_offset_min: float


@dataclass
class SubjectMeta:
    sid: str
    sid_idx: int
    t0_iso: str
    static_values: np.ndarray
    static_mask: np.ndarray
    static_covariates: dict[str, object]
    censoring: dict[str, object]


def find_eicu_table(raw_dir: Path, stem: str) -> Path | None:
    """Case-insensitive lookup for `<stem>.csv.gz` or `<stem>.csv` in `datasets/eicu/1_raw`."""
    target_gz = f"{stem.lower()}.csv.gz"
    target_csv = f"{stem.lower()}.csv"
    subdirs = [
        p
        for p in sorted(raw_dir.iterdir())
        if p.is_dir() and not p.name.startswith(".")
    ]
    for folder in (raw_dir, *subdirs):
        by_lower = {f.name.lower(): f for f in folder.iterdir() if f.is_file()}
        if target_gz in by_lower:
            return by_lower[target_gz]
        if target_csv in by_lower:
            return by_lower[target_csv]
    return None


def _parse_age(raw_age: str) -> float | None:
    s = raw_age.strip()
    if not s:
        return None
    if ">" in s:
        return 90.0
    try:
        v = float(s)
        return v if 0.0 <= v <= 120.0 else None
    except ValueError:
        return None


def _parse_float(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _parse_clock_hms(time24: str) -> tuple[int, int, int]:
    parts = time24.strip().split(":")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        hh = min(23, max(0, int(parts[0])))
        mm = min(59, max(0, int(parts[1])))
        ss = (
            min(59, max(0, int(parts[2])))
            if len(parts) >= 3 and parts[2].isdigit()
            else 0
        )
        return hh, mm, ss
    return 0, 0, 0


def _write_tier2_timeline(
    tier2_root: Path,
    sid: str,
    t0_iso: str,
    static_covariates: dict[str, object],
    censoring: dict[str, object],
) -> None:
    """Call `upsert_subject_timeline` safely and ensure `t0_iso` + `censoring` persist on disk."""
    sig = inspect.signature(upsert_subject_timeline)
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, object] = {
        "dataset": DATASET_NAME,
        "tier": "2_preprocessed",
        "subject_id": sid,
        "modality": MODALITY,
    }
    if "static_covariates" in params or has_varkw:
        kwargs["static_covariates"] = static_covariates
    if "censoring" in params or has_varkw:
        kwargs["censoring"] = censoring
    if "t0_iso" in params or has_varkw:
        kwargs["t0_iso"] = t0_iso
    elif "acq_date_iso" in params:
        kwargs["acq_date_iso"] = t0_iso
    try:
        upsert_subject_timeline(**kwargs)  # type: ignore[arg-type]
    except Exception:
        pass

    subj_dir = tier2_root / sid
    subj_dir.mkdir(parents=True, exist_ok=True)
    tl_path = subj_dir / "subject_timeline.json"
    data: dict[str, object] = {}
    if tl_path.is_file():
        try:
            data = json.loads(tl_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data["dataset"] = DATASET_NAME
    data["subject_id"] = sid
    data["t0_iso"] = data.get("t0_iso") or t0_iso
    mods = set(data.get("modalities") or [])  # type: ignore[call-overload]
    mods.add(MODALITY)
    data["modalities"] = sorted(mods)
    data["static_covariates"] = {**(data.get("static_covariates") or {}), **static_covariates}  # type: ignore[dict-item]
    data["censoring"] = {**(data.get("censoring") or {}), **censoring}  # type: ignore[dict-item]
    tmp = subj_dir / ".tmp_subject_timeline.json"
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(tl_path)


def _encode_static_features(
    first_row: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    vals = np.zeros(len(STATIC_FEATURE_NAMES), dtype=np.float32)
    mask = np.zeros(len(STATIC_FEATURE_NAMES), dtype=bool)

    age = _parse_age(first_row.get("age", ""))
    ht = _parse_float(first_row.get("admissionheight", ""))
    wt = _parse_float(first_row.get("admissionweight", ""))
    if ht is not None and not (100.0 <= ht <= 240.0):
        ht = None
    if wt is not None and not (25.0 <= wt <= 350.0):
        wt = None
    bmi = (wt / ((ht / 100.0) ** 2)) if (ht is not None and wt is not None) else None
    if bmi is not None and not (10.0 <= bmi <= 100.0):
        bmi = None

    for idx, num_v in enumerate((age, ht, wt, bmi)):
        if num_v is not None:
            vals[idx] = float(num_v)
            mask[idx] = True

    offset = len(STATIC_CONTINUOUS_FEATURES)
    g_raw = (first_row.get("gender") or "").strip().lower()
    g_key = (
        "female"
        if g_raw == "female"
        else ("male" if g_raw == "male" else "other_unknown")
    )
    for i, cat in enumerate(GENDER_CATEGORIES):
        vals[offset + i] = 1.0 if cat == g_key else 0.0
        mask[offset + i] = g_raw != ""
    offset += len(GENDER_CATEGORIES)

    e_raw = (first_row.get("ethnicity") or "").strip().lower()
    e_map = {
        "caucasian": "caucasian",
        "african american": "african_american",
        "hispanic": "hispanic",
        "asian": "asian",
        "native american": "native_american",
    }
    e_key = e_map.get(e_raw, "other_unknown")
    for i, cat in enumerate(ETHNICITY_CATEGORIES):
        vals[offset + i] = 1.0 if cat == e_key else 0.0
        mask[offset + i] = e_raw != ""
    offset += len(ETHNICITY_CATEGORIES)

    u_raw = (first_row.get("unittype") or "").strip().lower()
    u_norm = re.sub(r"[^a-z0-9]+", "_", u_raw).strip("_")
    u_key = u_norm if u_norm in UNITTYPE_CATEGORIES else "med_surg_icu"
    for i, cat in enumerate(UNITTYPE_CATEGORIES):
        vals[offset + i] = 1.0 if cat == u_key else 0.0
        mask[offset + i] = u_raw != ""

    covs: dict[str, object] = {
        "gender": g_key,
        "ethnicity": e_key,
        "initial_unittype": u_raw or "unknown",
    }
    if age is not None:
        covs["age_years"] = round(age, 1)
    if bmi is not None:
        covs["bmi_kg_m2"] = round(bmi, 2)
    return vals, mask, covs


def _map_diagnosis_domain(dx_string: str) -> int | None:
    low = dx_string.strip().lower()
    if not low:
        return None
    top = low.split("|", 1)[0].strip()
    if "infectious" in top or "sepsis" in low:
        return FEAT_NAME_TO_IDX["dx_infectious"]
    if "cardiovascular" in top:
        return FEAT_NAME_TO_IDX["dx_cardiovascular"]
    if "pulmonary" in top:
        return FEAT_NAME_TO_IDX["dx_pulmonary"]
    if "renal" in top:
        return FEAT_NAME_TO_IDX["dx_renal"]
    if "neurologic" in top:
        return FEAT_NAME_TO_IDX["dx_neurologic"]
    if "gastrointestinal" in top:
        return FEAT_NAME_TO_IDX["dx_gastrointestinal"]
    if "endocrine" in top:
        return FEAT_NAME_TO_IDX["dx_endocrine"]
    if "hematology" in top or "oncology" in top:
        return FEAT_NAME_TO_IDX["dx_hematology_oncology"]
    return None


class WindowedEhrSpiller:
    """Bounded in-memory `(stay_id, bin_idx)` combiner spilling 26-byte records across hash buckets."""

    def __init__(
        self, spill_dir: Path, num_buckets: int = 64, flush_max_bins: int = 50_000
    ) -> None:
        self.spill_dir = spill_dir
        self.num_buckets = num_buckets
        self.flush_max_bins = flush_max_bins
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir)
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        # BinaryIO, not BufferedWriter: that is what `open()` is typed to return,
        # and the concrete buffered writer satisfies it.
        self._handles: dict[int, BinaryIO] = {}
        self._buffer: dict[tuple[int, int, int], dict[int, list[float]]] = {}

    def bucket_path(self, b_idx: int) -> Path:
        return self.spill_dir / f"ehr_bins_{b_idx:03d}.bin"

    def add(
        self,
        sid_idx: int,
        stay_id: int,
        bin_idx: int,
        feat_idx: int,
        val: float,
        is_binary: bool = False,
    ) -> None:
        key = (sid_idx, stay_id, bin_idx)
        fmap = self._buffer.get(key)
        if fmap is None:
            if len(self._buffer) >= self.flush_max_bins:
                self.flush()
            fmap = {}
            self._buffer[key] = fmap

        acc = fmap.get(feat_idx)
        if acc is None:
            fmap[feat_idx] = [1.0, val]
        elif is_binary:
            acc[0] += 1.0
            if val > acc[1]:
                acc[1] = val
        else:
            acc[0] += 1.0
            acc[1] += val

    def flush(self) -> None:
        if not self._buffer:
            return
        pack = BIN_SPILL_STRUCT.pack
        for (sid_idx, stay_id, bin_idx), fmap in self._buffer.items():
            b = sid_idx % self.num_buckets
            fh = self._handles.get(b)
            if fh is None:
                fh = open(self.bucket_path(b), "ab", buffering=512 * 1024)
                self._handles[b] = fh
            for feat_idx, (cnt, s_val) in fmap.items():
                fh.write(
                    pack(sid_idx, stay_id, bin_idx, feat_idx, int(cnt), float(s_val))
                )
        self._buffer.clear()

    def close_all(self) -> None:
        self.flush()
        for fh in self._handles.values():
            try:
                fh.flush()
                fh.close()
            except OSError:
                pass
        self._handles.clear()

    def cleanup(self) -> None:
        self.close_all()
        shutil.rmtree(self.spill_dir, ignore_errors=True)


def build_patient_cohort_and_anchors(
    patient_path: Path,
    *,
    allowed_subjects: set[str] | None,
    max_subjects: int | None,
    overwrite: bool,
) -> tuple[list[SubjectMeta], dict[int, StayAnchor], int]:
    """Stream `patient.csv[.gz]` and construct non-overlapping multi-stay timelines per `uniquepid`."""
    raw_rows_by_sid: dict[str, list[dict[str, str]]] = {}
    skipped_complete = 0

    with open_text_stream(patient_path) as fh:
        for row in csv.DictReader(fh):
            stay_str = (row.get("patientunitstayid") or "").strip()
            if not stay_str.isdigit():
                continue
            raw_pid = (row.get("uniquepid") or "").strip() or f"stay_{stay_str}"
            sid = normalize_subject_id(raw_pid, DATASET_NAME)
            if allowed_subjects is not None and sid not in allowed_subjects:
                continue

            if sid not in raw_rows_by_sid:
                ehr_dir = get_subject_dir(DATASET_NAME, "2_preprocessed", sid, MODALITY)
                if (
                    not overwrite
                    and (ehr_dir / "visits.npz").is_file()
                    and (ehr_dir / "static.npz").is_file()
                ):
                    skipped_complete += 1
                    continue
                if max_subjects is not None and len(raw_rows_by_sid) >= max_subjects:
                    continue
                raw_rows_by_sid[sid] = []

            raw_rows_by_sid[sid].append(row)

    subjects_meta: list[SubjectMeta] = []
    stay_anchors: dict[int, StayAnchor] = {}

    for sid_idx, sid in enumerate(sorted(raw_rows_by_sid)):
        rows = raw_rows_by_sid[sid]

        def _stay_sort_key(
            r: dict[str, str],
        ) -> tuple[int, float, int, float, int, int]:
            yr_s = (r.get("hospitaldischargeyear") or "").strip()
            yr = int(yr_s) if yr_s.isdigit() else 2014
            age_v = _parse_age(r.get("age", "")) or 0.0
            h_id_s = (
                r.get("patienthealthsystemstayid") or r.get("patientunitstayid") or "0"
            ).strip()
            h_id = int(h_id_s) if h_id_s.isdigit() else 0
            h_adm_off = _parse_float(r.get("hospitaladmitoffset", "")) or 0.0
            visit_num_s = (r.get("unitvisitnumber") or "1").strip()
            visit_num = int(visit_num_s) if visit_num_s.isdigit() else 1
            u_id = int(r["patientunitstayid"].strip())
            return (yr, age_v, h_id, -h_adm_off, visit_num, u_id)

        rows.sort(key=_stay_sort_key)
        first = rows[0]
        first_yr_s = (first.get("hospitaldischargeyear") or "").strip()
        base_year = int(first_yr_s) if first_yr_s.isdigit() else 2014
        hh0, mm0, ss0 = _parse_clock_hms(first.get("unitadmittime24", ""))
        t0_dt = datetime(base_year, 1, 1, hh0, mm0, ss0)

        hosp_anchor_min: dict[int, float] = {}
        hosp_first_admit_off: dict[int, float] = {}
        prev_end_min = 0.0
        prev_year = base_year
        icu_expired = 0
        hosp_expired = 0
        max_censor_min = 0.0

        for idx_r, r in enumerate(rows):
            u_id = int(r["patientunitstayid"].strip())
            h_id_s = (r.get("patienthealthsystemstayid") or str(u_id)).strip()
            h_id = int(h_id_s) if h_id_s.isdigit() else u_id
            yr_s = (r.get("hospitaldischargeyear") or "").strip()
            yr = int(yr_s) if yr_s.isdigit() else prev_year

            h_adm_off = _parse_float(r.get("hospitaladmitoffset", "")) or 0.0
            u_dis_off = max(0.0, _parse_float(r.get("unitdischargeoffset", "")) or 0.0)
            h_dis_off = max(
                u_dis_off,
                _parse_float(r.get("hospitaldischargeoffset", "")) or u_dis_off,
            )

            if idx_r == 0:
                anchor_min = 0.0
                hosp_anchor_min[h_id] = 0.0
                hosp_first_admit_off[h_id] = h_adm_off
            elif h_id in hosp_anchor_min:
                rel_delta = (-h_adm_off) - (-hosp_first_admit_off[h_id])
                anchor_min = max(prev_end_min, hosp_anchor_min[h_id] + rel_delta)
            else:
                year_gap_min = max(0, yr - prev_year) * 365.0 * 1440.0
                min_gap_min = max(prev_end_min + 30.0 * 1440.0, year_gap_min)
                hh, mm, ss = _parse_clock_hms(r.get("unitadmittime24", ""))
                cand_dt = t0_dt + timedelta(minutes=min_gap_min)
                aligned_dt = cand_dt.replace(hour=hh, minute=mm, second=ss)
                if aligned_dt < cand_dt:
                    aligned_dt += timedelta(days=1)
                anchor_min = (aligned_dt - t0_dt).total_seconds() / 60.0
                hosp_anchor_min[h_id] = anchor_min
                hosp_first_admit_off[h_id] = h_adm_off

            prev_end_min = max(prev_end_min, anchor_min + h_dis_off)
            prev_year = max(prev_year, yr)
            max_censor_min = max(max_censor_min, anchor_min + u_dis_off)

            if (r.get("unitdischargestatus") or "").strip().lower() == "expired":
                icu_expired = 1
            if (r.get("hospitaldischargestatus") or "").strip().lower() == "expired":
                hosp_expired = 1

            stay_anchors[u_id] = StayAnchor(
                stay_id=u_id,
                hosp_stay_id=h_id,
                sid=sid,
                sid_idx=sid_idx,
                anchor_min_from_t0=anchor_min,
                min_valid_offset_min=min(h_adm_off, 0.0) - 1440.0,
                max_valid_offset_min=max(h_dis_off, u_dis_off, 60.0) + 1440.0,
            )

        static_vals, static_mask, static_covs = _encode_static_features(first)
        static_covs["num_icu_stays"] = len(rows)
        censoring: dict[str, object] = {
            "icu_mortality": icu_expired,
            "hospital_mortality": max(icu_expired, hosp_expired),
            "censor_days_from_t0": round(max_censor_min / 1440.0, 4),
        }
        subjects_meta.append(
            SubjectMeta(
                sid=sid,
                sid_idx=sid_idx,
                t0_iso=t0_dt.isoformat(),
                static_values=static_vals,
                static_mask=static_mask,
                static_covariates=static_covs,
                censoring=censoring,
            )
        )

    return subjects_meta, stay_anchors, skipped_complete


def _compute_bin_index(
    anchor: StayAnchor, offset_min: float, bin_minutes: float
) -> int | None:
    if (
        offset_min < anchor.min_valid_offset_min
        or offset_min > anchor.max_valid_offset_min
    ):
        return None
    return int(math.floor((anchor.anchor_min_from_t0 + offset_min) / bin_minutes))


def stream_wide_vitals_table(
    table_path: Path,
    specs: tuple[tuple[str, str, float, float], ...],
    stay_anchors: dict[int, StayAnchor],
    spiller: WindowedEhrSpiller,
    bin_minutes: float,
    log_every_rows: int,
) -> int:
    t0 = time.monotonic()
    accepted = 0
    with open_text_stream(table_path) as fh:
        header_line = fh.readline()
        if not header_line:
            return 0
        cols = [c.strip().lower() for c in next(csv.reader([header_line]))]
        col_idx = {name: i for i, name in enumerate(cols)}
        stay_col = col_idx.get("patientunitstayid")
        off_col = col_idx.get("observationoffset")
        if stay_col is None or off_col is None:
            return 0

        active_cols = [
            (
                col_idx[raw_col],
                FEAT_NAME_TO_IDX[feat_name],
                lo,
                hi,
                feat_name == "vital_temperature_c",
            )
            for feat_name, raw_col, lo, hi in specs
            if raw_col in col_idx
        ]

        for row_i, row in enumerate(csv.reader(fh), start=1):
            if log_every_rows > 0 and row_i % log_every_rows == 0:
                dt = max(1e-3, time.monotonic() - t0)
                print(
                    f"  [STREAM:{table_path.name}] rows={row_i:,} | accepted_obs={accepted:,} | "
                    f"rate={row_i / dt:,.0f} rows/s | RSS={current_rss_mb():.0f} MB"
                )
            if stay_col >= len(row) or off_col >= len(row):
                continue
            s_tok = row[stay_col].strip()
            if not s_tok.isdigit():
                continue
            anc = stay_anchors.get(int(s_tok))
            if anc is None:
                continue
            off_v = _parse_float(row[off_col])
            if off_v is None:
                continue
            b_idx = _compute_bin_index(anc, off_v, bin_minutes)
            if b_idx is None:
                continue

            for c_i, f_idx, lo, hi, is_temp in active_cols:
                if c_i >= len(row):
                    continue
                raw_s = row[c_i].strip()
                if not raw_s:
                    continue
                val = _parse_float(raw_s)
                if val is None:
                    continue
                if is_temp and 86.0 <= val <= 113.0:
                    val = (val - 32.0) * (5.0 / 9.0)
                if lo <= val <= hi:
                    spiller.add(
                        anc.sid_idx, anc.stay_id, b_idx, f_idx, val, is_binary=False
                    )
                    accepted += 1
    return accepted


def stream_lab_table(
    lab_path: Path,
    stay_anchors: dict[int, StayAnchor],
    spiller: WindowedEhrSpiller,
    bin_minutes: float,
    log_every_rows: int,
) -> int:
    t0 = time.monotonic()
    accepted = 0
    with open_text_stream(lab_path) as fh:
        header_line = fh.readline()
        if not header_line:
            return 0
        cols = [c.strip().lower() for c in next(csv.reader([header_line]))]
        col_idx = {name: i for i, name in enumerate(cols)}
        stay_col = col_idx.get("patientunitstayid")
        off_col = col_idx.get("labresultoffset")
        name_col = col_idx.get("labname")
        val_col = col_idx.get("labresult")
        if None in (stay_col, off_col, name_col, val_col):
            return 0
        assert (
            stay_col is not None
            and off_col is not None
            and name_col is not None
            and val_col is not None
        )

        for row_i, row in enumerate(csv.reader(fh), start=1):
            if log_every_rows > 0 and row_i % log_every_rows == 0:
                dt = max(1e-3, time.monotonic() - t0)
                print(
                    f"  [STREAM:{lab_path.name}] rows={row_i:,} | accepted_labs={accepted:,} | "
                    f"rate={row_i / dt:,.0f} rows/s | RSS={current_rss_mb():.0f} MB"
                )
            if max(stay_col, off_col, name_col, val_col) >= len(row):
                continue
            s_tok = row[stay_col].strip()
            if not s_tok.isdigit():
                continue
            anc = stay_anchors.get(int(s_tok))
            if anc is None:
                continue
            spec = LABNAME_TO_SPEC.get(row[name_col].strip().lower())
            if spec is None:
                continue
            val = _parse_float(row[val_col])
            off_v = _parse_float(row[off_col])
            if val is None or off_v is None:
                continue
            f_idx, lo, hi, feat_name = spec
            if feat_name == "lab_fio2" and 0.20 <= val <= 1.0:
                val *= 100.0
            if not (lo <= val <= hi):
                continue
            b_idx = _compute_bin_index(anc, off_v, bin_minutes)
            if b_idx is None:
                continue
            spiller.add(anc.sid_idx, anc.stay_id, b_idx, f_idx, val, is_binary=False)
            accepted += 1
    return accepted


def stream_diagnosis_table(
    dx_path: Path,
    stay_anchors: dict[int, StayAnchor],
    spiller: WindowedEhrSpiller,
    bin_minutes: float,
) -> int:
    accepted = 0
    with open_text_stream(dx_path) as fh:
        for row in csv.DictReader(fh):
            s_tok = (row.get("patientunitstayid") or "").strip()
            if not s_tok.isdigit():
                continue
            anc = stay_anchors.get(int(s_tok))
            if anc is None:
                continue
            f_idx = _map_diagnosis_domain(row.get("diagnosisstring") or "")
            if f_idx is None:
                continue
            off_v = _parse_float(row.get("diagnosisoffset") or "") or 0.0
            b_idx = _compute_bin_index(anc, off_v, bin_minutes)
            if b_idx is None:
                continue
            spiller.add(anc.sid_idx, anc.stay_id, b_idx, f_idx, 1.0, is_binary=True)
            accepted += 1
    return accepted


def commit_buckets_to_tier2(
    subjects_meta: list[SubjectMeta],
    spiller: WindowedEhrSpiller,
    tier2_root: Path,
    bin_hours: float,
    min_free_gb: float,
) -> tuple[int, int]:
    spiller.close_all()
    bin_minutes = bin_hours * 60.0
    written_subjects = 0
    written_bins = 0

    for b_idx in range(spiller.num_buckets):
        b_path = spiller.bucket_path(b_idx)
        if not b_path.is_file() or b_path.stat().st_size == 0:
            b_path.unlink(missing_ok=True)
            continue

        ensure_free_space(
            tier2_root, extra_bytes=64 * (1024**2), min_free_gb=min_free_gb
        )
        recs = np.fromfile(b_path, dtype=BIN_SPILL_DTYPE)
        b_path.unlink(missing_ok=True)
        if recs.size == 0:
            continue

        order = np.lexsort(
            (recs["feat_idx"], recs["stay_id"], recs["bin_idx"], recs["sid_idx"])
        )
        recs = recs[order]
        del order

        uniq_sids, starts, counts = np.unique(
            recs["sid_idx"], return_index=True, return_counts=True
        )
        for s_idx_val, st_i, cnt_i in zip(
            uniq_sids.tolist(), starts.tolist(), counts.tolist(), strict=False
        ):
            meta = subjects_meta[int(s_idx_val)]
            sub = recs[st_i : st_i + cnt_i]

            bin_pairs: list[tuple[int, int]] = []
            pair_to_row: dict[tuple[int, int], int] = {}
            for b_v, u_v in zip(sub["bin_idx"].tolist(), sub["stay_id"].tolist(), strict=False):
                pk = (int(b_v), int(u_v))
                if pk not in pair_to_row:
                    pair_to_row[pk] = len(bin_pairs)
                    bin_pairs.append(pk)

            n_bins = len(bin_pairs)
            if n_bins == 0:
                continue

            sum_mat = np.zeros((n_bins, NUM_DYN_TOTAL), dtype=np.float64)
            cnt_mat = np.zeros((n_bins, NUM_DYN_TOTAL), dtype=np.int32)

            for b_v, u_v, f_v, c_v, s_v in zip(
                sub["bin_idx"].tolist(),
                sub["stay_id"].tolist(),
                sub["feat_idx"].tolist(),
                sub["count"].tolist(),
                sub["sum_val"].tolist(), strict=False,
            ):
                r_i = pair_to_row[(int(b_v), int(u_v))]
                f_i = int(f_v)
                cnt_mat[r_i, f_i] += int(c_v)
                if f_i >= NUM_DYN_CONTINUOUS:
                    sum_mat[r_i, f_i] = max(sum_mat[r_i, f_i], float(s_v))
                else:
                    sum_mat[r_i, f_i] += float(s_v)

            obs_mask = cnt_mat > 0
            values = np.full((n_bins, NUM_DYN_TOTAL), np.nan, dtype=np.float32)
            cont_obs = obs_mask[:, :NUM_DYN_CONTINUOUS]
            values[:, :NUM_DYN_CONTINUOUS][cont_obs] = (
                sum_mat[:, :NUM_DYN_CONTINUOUS][cont_obs]
                / cnt_mat[:, :NUM_DYN_CONTINUOUS][cont_obs]
            ).astype(np.float32)
            bin_obs = obs_mask[:, NUM_DYN_CONTINUOUS:]
            values[:, NUM_DYN_CONTINUOUS:][bin_obs] = sum_mat[:, NUM_DYN_CONTINUOUS:][
                bin_obs
            ].astype(np.float32)

            raw_min_offsets = np.array(
                [bp[0] * bin_minutes for bp in bin_pairs], dtype=np.float64
            )
            shift_min = min(0.0, float(raw_min_offsets[0]))
            adj_min_offsets = raw_min_offsets - shift_min
            t0_dt = datetime.fromisoformat(meta.t0_iso) + timedelta(minutes=shift_min)
            t0_iso_final = t0_dt.isoformat()

            days_from_t0 = (adj_min_offsets / 1440.0).astype(np.float32)
            stay_ids_arr = np.array([bp[1] for bp in bin_pairs], dtype=np.int64)
            acq_dates_iso = np.array(
                [
                    (t0_dt + timedelta(minutes=float(m))).strftime("%Y-%m-%dT%H:%M:%S")
                    for m in adj_min_offsets
                ],
                dtype="<U19",
            )

            ehr_dir = get_subject_dir(
                DATASET_NAME, "2_preprocessed", meta.sid, MODALITY
            )
            with atomic_subject_dir(ehr_dir) as staging_dir:
                np.savez_compressed(
                    staging_dir / "static.npz",
                    values=meta.static_values,
                    obs_mask=meta.static_mask,
                )
                np.savez_compressed(
                    staging_dir / "visits.npz",
                    values=values,
                    obs_mask=obs_mask,
                    obs_count=cnt_mat,
                    days_from_t0=days_from_t0,
                    stay_ids=stay_ids_arr,
                    acq_dates_iso=acq_dates_iso,
                )

            censoring_adj = dict(meta.censoring)
            censoring_adj["censor_days_from_t0"] = round(
                float(meta.censoring["censor_days_from_t0"]) - (shift_min / 1440.0), 4  # type: ignore[arg-type]
            )
            _write_tier2_timeline(
                tier2_root=tier2_root,
                sid=meta.sid,
                t0_iso=t0_iso_final,
                static_covariates={
                    **meta.static_covariates,
                    "num_ehr_bins": n_bins,
                    "bin_hours": bin_hours,
                },
                censoring=censoring_adj,
            )
            written_subjects += 1
            written_bins += n_bins

        del recs

    return written_subjects, written_bins


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="eICU-CRD Step 2 (1_raw CSVs -> 2_preprocessed/<sid>/ehr_tab/{static.npz,visits.npz})."
    )
    parser.add_argument(
        "--source", type=Path, default=get_tier_dir(DATASET_NAME, "1_raw")
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional subset of subject IDs (`uniquepid`).",
    )
    parser.add_argument(
        "--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL)."
    )
    parser.add_argument(
        "--bin-hours",
        type=float,
        default=6.0,
        help="Clinical aggregation window in hours (default: 6.0).",
    )
    parser.add_argument(
        "--num-buckets",
        type=int,
        default=64,
        help="Binary hash-spill buckets (default: 64).",
    )
    parser.add_argument("--log-every-rows", type=int, default=2_000_000)
    parser.add_argument(
        "--skip-periodic-vitals",
        action="store_true",
        help="Skip 5-min `vitalPeriodic.csv.gz` scan.",
    )
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


# ---------------------------------------------------------------------------
# Extended eICU-CRD v2.0 tabular tokenizers (medications, infusions, I/O,
# treatments, microbiology, respiratory charting, admissionDx/pastHistory,
# and ICD-9/ICD-10 3-char categories from diagnosis.csv.gz)
# ---------------------------------------------------------------------------

def _eicu_norm_slug(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:max_len]


def _eicu_try_float(val: str | None, default: float = 1.0) -> float:
    if val is None:
        return default
    s = val.strip()
    if not s:
        return default
    try:
        v = float(s)
        return v if v == v else default
    except ValueError:
        return default


def _eicu_open_csv(path: Path):
    import csv
    import gzip

    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
            yield from csv.DictReader(fh)
    else:
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            yield from csv.DictReader(fh)


def _eicu_find_table(raw_root: Path, stem: str) -> Path | None:
    for name in (f"{stem}.csv.gz", f"{stem}.csv"):
        cand = raw_root / name
        if cand.is_file():
            return cand
    return None


def _eicu_parse_icd_field(raw_icd: str) -> list[str]:
    """Parse eICU `diagnosis.icd9code` (comma-separated ICD-9 and/or ICD-10 codes) into `icd10:<CAT3>` keys."""
    from mulbio.data.ehr_tab_vocab import normalize_icd_to_icd10_cat3

    out: set[str] = set()
    for part in raw_icd.split(","):
        code = part.strip().upper()
        if not code:
            continue
        # eICU stores both ICD-9 (numeric or V/E + digits) and ICD-10 (letter != V/E or letter+digit+alnum)
        is_icd10 = bool(re.match(r"^[A-DF-UW-Z][0-9]", code))
        ver = 10 if is_icd10 else 9
        for key in normalize_icd_to_icd10_cat3(code, ver):
            out.add(key)
    return sorted(out)


def collect_extended_eicu_events(
    raw_root: Path,
    stay_to_sid: dict[int, str],
    stay_t0_days: dict[int, float] | None = None,
) -> dict[str, list[tuple[float, str, float]]]:
    """Stream skipped eICU-CRD v2.0 tables and return `sid -> [(days_from_t0, feature_key, value), ...]`.

    Uses the same canonical/namespaced token keys as MIMIC-IV (`med:*`, `icu_in:*`,
    `icu_out:*`, `icu_proc:*`, `micro_org:*`, `resp:*`, `icd10:<CAT3>`) so shared
    concepts hash to identical `EHRJEPA` token IDs across both cohorts.
    """
    from collections import defaultdict

    events: dict[str, list[tuple[float, str, float]]] = defaultdict(list)
    t0_map = stay_t0_days or {}

    def _add(stay_raw: str | None, offset_min_raw: str | None, fkey: str, val: float) -> None:
        if not stay_raw or not fkey:
            return
        try:
            stay_id = int(stay_raw)
        except ValueError:
            return
        sid = stay_to_sid.get(stay_id)
        if sid is None:
            return
        off_min = _eicu_try_float(offset_min_raw, 0.0)
        days = t0_map.get(stay_id, 0.0) + (off_min / 1440.0)
        events[sid].append((days, fkey, val))

    # 1. `medication.csv.gz` -> `med:<slug>`
    med_p = _eicu_find_table(raw_root, "medication")
    if med_p is not None:
        n = 0
        for row in _eicu_open_csv(med_p):
            slug = _eicu_norm_slug(row.get("drugname") or "")
            if not slug:
                continue
            _add(row.get("patientunitstayid"), row.get("drugstartoffset"), f"med:{slug}", 1.0)
            n += 1
        print(f"[eICU:EXT] medication: collected {n:,} med:* events")

    # 2. `infusionDrug.csv.gz` -> `icu_in:<slug>`
    inf_p = _eicu_find_table(raw_root, "infusionDrug")
    if inf_p is not None:
        n = 0
        for row in _eicu_open_csv(inf_p):
            slug = _eicu_norm_slug(row.get("drugname") or "")
            if not slug:
                continue
            rate = _eicu_try_float(row.get("drugrate") or row.get("infusionrate"), 1.0)
            _add(row.get("patientunitstayid"), row.get("infusionoffset"), f"icu_in:{slug}", rate)
            n += 1
        print(f"[eICU:EXT] infusionDrug: collected {n:,} icu_in:* events")

    # 3. `intakeOutput.csv.gz` -> `icu_out:<slug>` / `icu_in:<slug>`
    io_p = _eicu_find_table(raw_root, "intakeOutput")
    if io_p is not None:
        n = 0
        for row in _eicu_open_csv(io_p):
            label = _eicu_norm_slug(row.get("celllabel") or "")
            if not label:
                continue
            val = _eicu_try_float(row.get("cellvaluenumeric"), 1.0)
            cpath = (row.get("cellpath") or "").lower()
            prefix = "icu_in" if "intake" in cpath else "icu_out"
            _add(row.get("patientunitstayid"), row.get("intakeoutputoffset"), f"{prefix}:{label}", val)
            n += 1
        print(f"[eICU:EXT] intakeOutput: collected {n:,} icu_in/out:* events")

    # 4. `treatment.csv.gz` -> `icu_proc:<slug>`
    tx_p = _eicu_find_table(raw_root, "treatment")
    if tx_p is not None:
        n = 0
        for row in _eicu_open_csv(tx_p):
            tstr = (row.get("treatmentstring") or "").split("|")[-1]
            slug = _eicu_norm_slug(tstr)
            if not slug:
                continue
            _add(row.get("patientunitstayid"), row.get("treatmentoffset"), f"icu_proc:{slug}", 1.0)
            n += 1
        print(f"[eICU:EXT] treatment: collected {n:,} icu_proc:* events")

    # 5. `microLab.csv.gz` -> `micro_org:<slug>`
    mic_p = _eicu_find_table(raw_root, "microLab")
    if mic_p is not None:
        n = 0
        for row in _eicu_open_csv(mic_p):
            org = _eicu_norm_slug(row.get("organism") or "")
            if not org:
                continue
            _add(row.get("patientunitstayid"), row.get("culturetakenoffset"), f"micro_org:{org}", 1.0)
            n += 1
        print(f"[eICU:EXT] microLab: collected {n:,} micro_org:* events")

    # 6. `respiratoryCharting.csv.gz` -> `resp:<slug>`
    resp_p = _eicu_find_table(raw_root, "respiratoryCharting")
    if resp_p is not None:
        n = 0
        for row in _eicu_open_csv(resp_p):
            lbl = _eicu_norm_slug(row.get("respchartvaluelabel") or "")
            if not lbl:
                continue
            val = _eicu_try_float(row.get("respchartvalue"), 1.0)
            _add(row.get("patientunitstayid"), row.get("respchartoffset"), f"resp:{lbl}", val)
            n += 1
        print(f"[eICU:EXT] respiratoryCharting: collected {n:,} resp:* events")

    # 7. `diagnosis.csv.gz` (`icd9code` column) -> `icd10:<CAT3>`
    dx_p = _eicu_find_table(raw_root, "diagnosis")
    if dx_p is not None:
        n = 0
        for row in _eicu_open_csv(dx_p):
            raw_icd = (row.get("icd9code") or "").strip()
            if not raw_icd:
                continue
            for fkey in _eicu_parse_icd_field(raw_icd):
                _add(row.get("patientunitstayid"), row.get("diagnosisoffset"), fkey, 1.0)
                n += 1
        print(f"[eICU:EXT] diagnosis (ICD-9/10 -> icd10:<CAT3>): collected {n:,} events")

    # 8. `admissionDx.csv.gz` & `pastHistory.csv.gz` -> `admdx:<slug>` / `pmh:<slug>`
    adx_p = _eicu_find_table(raw_root, "admissionDx")
    if adx_p is not None:
        n = 0
        for row in _eicu_open_csv(adx_p):
            leaf = (row.get("admitdxpath") or "").split("|")[-1]
            slug = _eicu_norm_slug(leaf)
            if not slug:
                continue
            _add(row.get("patientunitstayid"), row.get("admitdxenteredoffset"), f"admdx:{slug}", 1.0)
            n += 1
        print(f"[eICU:EXT] admissionDx: collected {n:,} admdx:* events")

    pmh_p = _eicu_find_table(raw_root, "pastHistory")
    if pmh_p is not None:
        n = 0
        for row in _eicu_open_csv(pmh_p):
            leaf = (row.get("pasthistorypath") or "").split("|")[-1]
            slug = _eicu_norm_slug(leaf)
            if not slug:
                continue
            _add(row.get("patientunitstayid"), row.get("pasthistoryoffset"), f"pmh:{slug}", 1.0)
            n += 1
        print(f"[eICU:EXT] pastHistory: collected {n:,} pmh:* events")

    return dict(events)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = args.source.expanduser().resolve()
    if not raw_dir.is_dir():
        sys.exit(
            f"Error: eICU raw directory not found: {raw_dir}. Run `datasets/eicu/1_download.py` first."
        )

    patient_path = find_eicu_table(raw_dir, "patient")
    if patient_path is None:
        sys.exit(
            f"Error: `patient.csv[.gz]` not found in {raw_dir}. Run `datasets/eicu/1_download.py` first."
        )

    allowed = (
        {normalize_subject_id(s, DATASET_NAME) for s in args.subjects}
        if args.subjects
        else None
    )
    limit = resolve_subject_limit(args.max_subjects)

    print(
        f"[2_preprocess:eicu] Indexing patient cohort & multi-stay timelines from {patient_path.name} ..."
    )
    subjects_meta, stay_anchors, skipped = build_patient_cohort_and_anchors(
        patient_path,
        allowed_subjects=allowed,
        max_subjects=limit,
        overwrite=args.overwrite,
    )
    print(
        f"[2_preprocess:eicu] Queued {len(subjects_meta):,} patient(s) ({len(stay_anchors):,} ICU stay(s)); "
        f"skipped_already_complete={skipped:,}."
    )
    if not subjects_meta:
        return 0

    tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    if args.dry_run:
        print(
            f"[DRY-RUN:eicu] Would stream vitals/labs/diagnoses in {args.bin_hours:.1f}h bins into "
            f"{tier2_root}/<subject_id>/{MODALITY}/{{static.npz,visits.npz}}"
        )
        return 0

    tier2_root.mkdir(parents=True, exist_ok=True)
    ensure_free_space(
        tier2_root, extra_bytes=128 * (1024**2), min_free_gb=args.min_free_gb
    )

    bin_minutes = float(args.bin_hours) * 60.0
    spiller = WindowedEhrSpiller(
        tier2_root / ".tmp_eicu_spill", num_buckets=args.num_buckets
    )

    try:
        lab_path = find_eicu_table(raw_dir, "lab")
        if lab_path is not None:
            print(f"[2_preprocess:eicu] Streaming {lab_path.name} ...")
            n_labs = stream_lab_table(
                lab_path, stay_anchors, spiller, bin_minutes, args.log_every_rows
            )
            print(f"  -> accepted {n_labs:,} plausible lab measurements.")

        if not args.skip_periodic_vitals:
            vp_path = find_eicu_table(raw_dir, "vitalPeriodic")
            if vp_path is not None:
                print(f"[2_preprocess:eicu] Streaming {vp_path.name} ...")
                n_vp = stream_wide_vitals_table(
                    vp_path,
                    VITAL_PERIODIC_SPECS,
                    stay_anchors,
                    spiller,
                    bin_minutes,
                    args.log_every_rows,
                )
                print(f"  -> accepted {n_vp:,} periodic vital measurements.")

        va_path = find_eicu_table(raw_dir, "vitalAperiodic")
        if va_path is not None:
            print(f"[2_preprocess:eicu] Streaming {va_path.name} ...")
            n_va = stream_wide_vitals_table(
                va_path,
                VITAL_APERIODIC_SPECS,
                stay_anchors,
                spiller,
                bin_minutes,
                args.log_every_rows,
            )
            print(f"  -> accepted {n_va:,} non-invasive blood pressure measurements.")

        dx_path = find_eicu_table(raw_dir, "diagnosis")
        if dx_path is not None:
            print(f"[2_preprocess:eicu] Streaming {dx_path.name} ...")
            n_dx = stream_diagnosis_table(dx_path, stay_anchors, spiller, bin_minutes)
            print(f"  -> accepted {n_dx:,} organ-system diagnosis indicators.")

        written_subj, written_bins = commit_buckets_to_tier2(
            subjects_meta=subjects_meta,
            spiller=spiller,
            tier2_root=tier2_root,
            bin_hours=float(args.bin_hours),
            min_free_gb=args.min_free_gb,
        )
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2
    finally:
        spiller.cleanup()

    schema_payload = {
        "dataset": DATASET_NAME,
        "modality": MODALITY,
        "bin_hours": float(args.bin_hours),
        "static_feature_names": list(STATIC_FEATURE_NAMES),
        "static_continuous_count": len(STATIC_CONTINUOUS_FEATURES),
        "dynamic_feature_names": list(DYNAMIC_FEATURE_NAMES),
        "dynamic_continuous_count": NUM_DYN_CONTINUOUS,
    }
    tmp_schema = tier2_root / ".tmp_ehr_tab_schema.json"
    tmp_schema.write_text(json.dumps(schema_payload, indent=2) + "\n", encoding="utf-8")
    tmp_schema.replace(tier2_root / "ehr_tab_schema.json")

    print(
        f"[DONE] eICU 2_preprocessed ready in {tier2_root} | "
        f"subjects_written={written_subj:,} | clinical_bins={written_bins:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
