#!/usr/bin/env python3
"""
datasets/hirid/2_preprocess.py

Step 2 (`1_raw` -> `2_preprocessed`) for HiRID v1.1.1:
  - Reads `general_table.csv` and `hirid_variable_reference.csv` (unpacked or from
    `reference_data.tar.gz`), joining variable definitions on `(Source Table, ID)`.
  - Streams `raw_stage` `observation_tables` and `pharma_records` from Parquet or
    CSV shards (unpacked directories or `.tar.gz` archives) into memory-bounded
    26-byte binary hash-spill buckets.
  - Harmonizes Swiss/European SI units onto MulBio's cross-ICU clinical channels
    and records right-censored ICU survival offsets (`censor_days_from_t0`,
    `icu_mortality`, `hospital_mortality`) from each stay's last observed event.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import inspect
import io
import json
import math
import re
import shutil
import struct
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Final, TextIO

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if __package__ in (None, "") and SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Split so the file can be type-checked: mypy sees only the real import, while at
# runtime the try/except below still installs the fallbacks. Unsplit, every stand-in
# is a second conflicting definition of an imported name.
if TYPE_CHECKING:
    from mulbio._env import install_hint
else:
    try:
        from mulbio._env import install_hint
    except ImportError:

        def install_hint(pkg: str, *, rerun: str = "") -> str:
            return f"  pip install {pkg}"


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

        def normalize_subject_id(raw_sid: str, dataset: str = "hirid") -> str:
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
            if shutil.disk_usage(target_dir).free - extra_bytes < int(
                min_free_gb * (1024**3)
            ):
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
                with gzip.open(
                    path, mode="rt", encoding="utf-8", errors="replace", newline=""
                ) as gz_fh:
                    yield gz_fh
                return
            with open(path, encoding="utf-8", errors="replace", newline="") as fh:
                yield fh

        def upsert_subject_timeline(**_: object) -> None:
            return None


DATASET_NAME = "hirid"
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
STATIC_FEATURE_NAMES: tuple[str, ...] = (
    *STATIC_CONTINUOUS_FEATURES,
    *(f"gender_{g}" for g in GENDER_CATEGORIES),
)

OBSERVATION_CHANNEL_SPECS: tuple[
    tuple[str, tuple[str, ...], float, float, str], ...
] = (
    ("vital_heartrate", ("heart rate", "herzfrequenz"), 10.0, 300.0, "raw"),
    (
        "vital_respiration",
        ("respiratory rate", "atemfrequenz", "rr total"),
        2.0,
        100.0,
        "raw",
    ),
    (
        "vital_sao2",
        ("spo2", "peripheral oxygen saturation", "arterial oxygen saturation", "sao2"),
        20.0,
        100.0,
        "raw",
    ),
    (
        "vital_temperature_c",
        (
            "core body temperature",
            "body temperature",
            "temperatur",
            "rectal temperature",
            "axillary temperature",
        ),
        25.0,
        45.0,
        "temp_c",
    ),
    (
        "vital_sbp_invasive",
        ("invasive systolic arterial pressure", "abp systolic", "art sys"),
        20.0,
        350.0,
        "raw",
    ),
    (
        "vital_dbp_invasive",
        ("invasive diastolic arterial pressure", "abp diastolic", "art dia"),
        10.0,
        250.0,
        "raw",
    ),
    (
        "vital_map_invasive",
        ("invasive mean arterial pressure", "abp mean", "art mean"),
        15.0,
        280.0,
        "raw",
    ),
    (
        "vital_sbp_noninvasive",
        ("non-invasive systolic arterial pressure", "nibp systolic", "nbp sys"),
        20.0,
        350.0,
        "raw",
    ),
    (
        "vital_dbp_noninvasive",
        ("non-invasive diastolic arterial pressure", "nibp diastolic", "nbp dia"),
        10.0,
        250.0,
        "raw",
    ),
    (
        "vital_map_noninvasive",
        ("non-invasive mean arterial pressure", "nibp mean", "nbp mean"),
        15.0,
        280.0,
        "raw",
    ),
    ("vital_cvp", ("central venous pressure", "cvp", "zvd"), -10.0, 60.0, "raw"),
    (
        "vital_etco2",
        ("etco2", "end-tidal co2", "endtidal co2"),
        5.0,
        150.0,
        "pressure_mmhg",
    ),
    ("vital_cardiac_output", ("cardiac output", "herzzeitvolumen"), 0.5, 25.0, "raw"),
    ("vent_peep", ("peep", "positive end-expiratory pressure"), 0.0, 40.0, "raw"),
    (
        "vent_peak_pressure",
        ("peak inspiratory pressure", "airway peak pressure", "ppeak"),
        2.0,
        80.0,
        "raw",
    ),
    ("vent_tidal_volume_ml", ("tidal volume", "atemzugvolumen"), 50.0, 2500.0, "raw"),
    (
        "neuro_gcs_eye",
        ("glasgow coma scale eye", "gcs eye", "gcs augen"),
        1.0,
        4.0,
        "raw",
    ),
    ("neuro_gcs_verbal", ("glasgow coma scale verbal", "gcs verbal"), 1.0, 5.0, "raw"),
    ("neuro_gcs_motor", ("glasgow coma scale motor", "gcs motor"), 1.0, 6.0, "raw"),
    ("neuro_rass", ("richmond agitation", "rass"), -5.0, 4.0, "raw"),
    (
        "fluid_urine_output_ml",
        ("urine output", "hourly urine", "urin"),
        0.0,
        5000.0,
        "raw",
    ),
    (
        "lab_glucose",
        ("glucose", "glukose", "blood sugar"),
        10.0,
        2500.0,
        "glucose_mgdl",
    ),
    ("lab_sodium", ("sodium", "natrium", "na+"), 90.0, 220.0, "raw"),
    ("lab_potassium", ("potassium", "kalium", "k+"), 1.0, 15.0, "raw"),
    ("lab_chloride", ("chloride", "chlorid", "cl-"), 50.0, 180.0, "raw"),
    (
        "lab_bicarbonate",
        ("bicarbonate", "standard bicarbonate", "hco3"),
        2.0,
        70.0,
        "raw",
    ),
    (
        "lab_bun",
        ("urea", "blood urea nitrogen", "harnstoff", "bun"),
        1.0,
        300.0,
        "urea_bun_mgdl",
    ),
    ("lab_creatinine", ("creatinine", "kreatinin"), 0.1, 30.0, "creatinine_mgdl"),
    (
        "lab_calcium",
        ("total calcium", "calcium total", "calcium [Moles/volume] in serum"),
        2.0,
        25.0,
        "calcium_mgdl",
    ),
    (
        "lab_ionized_calcium",
        ("ionized calcium", "calcium ionized", "ca2+"),
        0.2,
        10.0,
        "raw",
    ),
    ("lab_magnesium", ("magnesium",), 0.2, 15.0, "magnesium_mgdl"),
    (
        "lab_phosphate",
        ("phosphate", "phosphat", "inorganic phosphate"),
        0.2,
        25.0,
        "phosphate_mgdl",
    ),
    ("lab_lactate", ("lactate", "laktat"), 0.1, 40.0, "raw"),
    ("lab_ph", ("arterial ph", "blood ph", "ph arterial", "ph"), 6.5, 8.0, "raw"),
    (
        "lab_pao2",
        ("pao2", "po2 arterial", "partial pressure of oxygen"),
        10.0,
        700.0,
        "pressure_mmhg",
    ),
    (
        "lab_paco2",
        ("paco2", "pco2 arterial", "partial pressure of carbon dioxide"),
        5.0,
        200.0,
        "pressure_mmhg",
    ),
    (
        "lab_fio2",
        ("fio2", "inspired oxygen fraction", "fraction of inspired oxygen"),
        20.0,
        100.0,
        "fio2_pct",
    ),
    ("lab_base_excess", ("base excess", "basenabweichung"), -40.0, 40.0, "raw"),
    (
        "lab_wbc",
        ("leukocytes", "white blood cell", "wbc", "leukozyten"),
        0.05,
        500.0,
        "raw",
    ),
    (
        "lab_hemoglobin",
        ("hemoglobin", "haemoglobin", "hgb", "hb "),
        1.0,
        28.0,
        "hemoglobin_gdl",
    ),
    (
        "lab_hematocrit",
        ("hematocrit", "haematocrit", "hct", "hk"),
        5.0,
        85.0,
        "hematocrit_pct",
    ),
    (
        "lab_platelets",
        ("platelets", "thrombocytes", "thrombozyten", "plt"),
        1.0,
        2000.0,
        "raw",
    ),
    (
        "lab_bilirubin_total",
        ("total bilirubin", "bilirubin total", "bilirubin"),
        0.05,
        80.0,
        "bilirubin_mgdl",
    ),
    (
        "lab_ast",
        ("aspartate aminotransferase", "ast", "got", "asat"),
        1.0,
        25000.0,
        "raw",
    ),
    (
        "lab_alt",
        ("alanine aminotransferase", "alt", "gpt", "alat"),
        1.0,
        25000.0,
        "raw",
    ),
    (
        "lab_alk_phos",
        ("alkaline phosphatase", "alkalische phosphatase"),
        5.0,
        5000.0,
        "raw",
    ),
    ("lab_albumin", ("albumin",), 0.3, 8.0, "albumin_gdl"),
    ("lab_inr", ("inr", "international normalized ratio"), 0.5, 25.0, "raw"),
    ("lab_troponin_ng_l", ("troponin", "hs-troponin"), 0.0, 50000.0, "raw"),
    ("lab_crp", ("c-reactive protein", "crp"), 0.0, 800.0, "raw"),
)

PHARMA_BINARY_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("med_norepinephrine", ("norepinephrin", "noradrenalin")),
    ("med_epinephrine", ("epinephrin", "adrenalin")),
    ("med_dobutamine", ("dobutamin",)),
    ("med_vasopressin", ("vasopressin", "argipressin", "terlipressin")),
    ("med_milrinone", ("milrinon", "levosimendan")),
    ("med_propofol", ("propofol",)),
    ("med_midazolam", ("midazolam", "lorazepam", "diazepam")),
    (
        "med_opioid",
        ("fentanyl", "morphin", "sufentanil", "remifentanil", "hydromorphon"),
    ),
    ("med_insulin", ("insulin", "actrapid", "novorapid")),
    ("med_loop_diuretic", ("furosemid", "lasix", "torasemid")),
    ("med_amiodarone", ("amiodaron", "cordarone")),
    ("med_heparin", ("heparin", "liquemin", "enoxaparin", "fragmin")),
)

CORE_OBSERVATION_ID_FALLBACKS: dict[int, tuple[str, str]] = {
    200: ("vital_heartrate", "/min"),
    100: ("vital_sbp_invasive", "mmHg"),
    105: ("vital_dbp_invasive", "mmHg"),
    110: ("vital_map_invasive", "mmHg"),
    600: ("vital_sbp_noninvasive", "mmHg"),
    605: ("vital_dbp_noninvasive", "mmHg"),
    610: ("vital_map_noninvasive", "mmHg"),
    300: ("vital_respiration", "/min"),
    400: ("vital_temperature_c", "C"),
    4000: ("vital_sao2", "%"),
    700: ("vital_cvp", "mmHg"),
    8280: ("vital_etco2", "mmHg"),
    20000110: ("lab_lactate", "mmol/l"),
    20000700: ("lab_creatinine", "umol/l"),
    20000800: ("lab_bilirubin_total", "umol/l"),
    20000900: ("lab_platelets", "G/l"),
    20000400: ("lab_sodium", "mmol/l"),
    20000500: ("lab_potassium", "mmol/l"),
    20000600: ("lab_glucose", "mmol/l"),
    20000200: ("lab_hemoglobin", "g/l"),
    20000300: ("lab_wbc", "G/l"),
    20001200: ("lab_ph", ""),
    20001300: ("lab_pao2", "mmHg"),
    20001400: ("lab_paco2", "mmHg"),
    20002600: ("lab_crp", "mg/l"),
    24000538: ("lab_troponin_ng_l", "ng/l"),
    24000806: ("lab_troponin_ng_l", "ng/l"),
    10000450: ("admission_height_cm", "cm"),
    10000400: ("admission_weight_kg", "kg"),
}

DYNAMIC_CONTINUOUS_NAMES: tuple[str, ...] = tuple(
    s[0] for s in OBSERVATION_CHANNEL_SPECS
)
DYNAMIC_BINARY_NAMES: tuple[str, ...] = tuple(s[0] for s in PHARMA_BINARY_SPECS)
DYNAMIC_FEATURE_NAMES: tuple[str, ...] = (
    *DYNAMIC_CONTINUOUS_NAMES,
    *DYNAMIC_BINARY_NAMES,
)
NUM_DYN_CONTINUOUS = len(DYNAMIC_CONTINUOUS_NAMES)
NUM_DYN_TOTAL = len(DYNAMIC_FEATURE_NAMES)
FEAT_NAME_TO_IDX: dict[str, int] = {
    name: idx for idx, name in enumerate(DYNAMIC_FEATURE_NAMES)
}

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
class SubjectStay:
    patient_id: int
    sid: str
    sid_idx: int
    t0_dt: datetime
    t0_iso: str
    age_years: float | None
    sex: str
    discharge_status: str
    static_values: np.ndarray
    static_mask: np.ndarray
    last_obs_min: float = 0.0
    height_cm: float | None = None
    weight_kg: float | None = None


@dataclass(frozen=True)
class MappedObsRule:
    target: str
    feat_idx: int
    lo: float
    hi: float
    unit_kind: str
    raw_unit: str


class WindowedEhrSpiller:
    def __init__(self, spill_dir: Path, num_buckets: int = 64) -> None:
        self.spill_dir = spill_dir
        self.num_buckets = max(1, int(num_buckets))
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir)
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        # BinaryIO, not BufferedWriter: see the note in the eicu spiller.
        self._handles: list[BinaryIO | None] = [
            open(self.bucket_path(i), "wb", buffering=256 * 1024)
            for i in range(self.num_buckets)
        ]

    def bucket_path(self, bucket_idx: int) -> Path:
        return self.spill_dir / f"bucket_{bucket_idx:04d}.bin"

    def emit(
        self, sid_idx: int, stay_id: int, bin_idx: int, feat_idx: int, val: float
    ) -> None:
        h = self._handles[sid_idx % self.num_buckets]
        assert h is not None
        h.write(BIN_SPILL_STRUCT.pack(sid_idx, stay_id, bin_idx, feat_idx, 1, val))

    def close_all(self) -> None:
        for i, h in enumerate(self._handles):
            if h is not None:
                h.flush()
                h.close()
                self._handles[i] = None

    def cleanup(self) -> None:
        self.close_all()
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)


def _convert_unit(val: float, unit_kind: str, raw_unit: str) -> float:
    u = raw_unit.strip().lower().replace("µ", "u").replace("μ", "u")
    if unit_kind == "raw":
        return val
    if unit_kind == "temp_c":
        return (val - 32.0) * (5.0 / 9.0) if ("f" in u and val > 70.0) else val
    if unit_kind == "glucose_mgdl":
        return val * 18.0182 if "mmol" in u else val
    if unit_kind == "urea_bun_mgdl":
        return val * 2.801 if "mmol" in u else val
    if unit_kind == "creatinine_mgdl":
        return val / 88.42 if "umol" in u else (val * 11.31 if "mmol" in u else val)
    if unit_kind == "bilirubin_mgdl":
        return val / 17.104 if "umol" in u else val
    if unit_kind == "calcium_mgdl":
        return val * 4.008 if "mmol" in u else val
    if unit_kind == "magnesium_mgdl":
        return val * 2.4305 if "mmol" in u else val
    if unit_kind == "phosphate_mgdl":
        return val * 3.097 if "mmol" in u else val
    if unit_kind == "hemoglobin_gdl":
        if "mmol" in u:
            return val * 1.611
        if "g/l" in u or (not u and val > 35.0):
            return val / 10.0
        return val
    if unit_kind == "albumin_gdl":
        return val / 10.0 if ("g/l" in u or (not u and val > 12.0)) else val
    if unit_kind == "hematocrit_pct":
        return val * 100.0 if (0.05 <= val <= 0.95 and "%" not in u) else val
    if unit_kind == "fio2_pct":
        return val * 100.0 if (0.15 <= val <= 1.05) else val
    if unit_kind == "pressure_mmhg":
        return val * 7.50062 if "kpa" in u else val
    return val


def _match_observation_spec(var_name: str, raw_unit: str) -> MappedObsRule | None:
    low = var_name.strip().lower()
    if not low:
        return None
    if any(
        k in low for k in ("body height", "height", "körpergrösse", "koerpergroesse")
    ) and "cm" in (raw_unit.lower() or "cm"):
        return MappedObsRule("admission_height_cm", -1, 100.0, 240.0, "raw", raw_unit)
    if any(
        k in low
        for k in ("body weight", "admission weight", "patient weight", "körpergewicht")
    ):
        return MappedObsRule("admission_weight_kg", -1, 25.0, 350.0, "raw", raw_unit)

    for feat_name, patterns, lo, hi, u_kind in OBSERVATION_CHANNEL_SPECS:
        if any(pat.lower() in low for pat in patterns):
            return MappedObsRule(
                feat_name, FEAT_NAME_TO_IDX[feat_name], lo, hi, u_kind, raw_unit
            )
    return None


def _match_pharma_spec(var_name: str) -> int | None:
    low = var_name.strip().lower()
    if not low:
        return None
    for feat_name, patterns in PHARMA_BINARY_SPECS:
        if any(pat in low for pat in patterns):
            return FEAT_NAME_TO_IDX[feat_name]
    return None


def _read_csv_from_raw_or_tar(
    raw_dir: Path, filename_patterns: tuple[str, ...]
) -> list[dict[str, str]]:
    for pat in filename_patterns:
        matches = [
            p
            for p in sorted(raw_dir.rglob(pat))
            if p.is_file() and not p.name.startswith(".")
        ]
        if matches:
            with open_text_stream(matches[0]) as fh:
                return list(csv.DictReader(fh))

    for tar_cand in sorted(raw_dir.rglob("*reference*.tar*")):
        if not tar_cand.is_file():
            continue
        with tarfile.open(tar_cand, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                mbase = Path(member.name).name.lower()
                if any(
                    mbase == pat.lower().replace("*", "")
                    or pat.lower().strip("*") in mbase
                    for pat in filename_patterns
                ):
                    raw_fh = tf.extractfile(member)
                    if raw_fh is not None:
                        text = raw_fh.read().decode("utf-8", errors="replace")
                        return list(csv.DictReader(io.StringIO(text)))
    return []


def build_variable_maps(
    raw_dir: Path,
) -> tuple[dict[int, MappedObsRule], dict[int, int]]:
    obs_map: dict[int, MappedObsRule] = {}
    pharma_map: dict[int, int] = {}

    for vid, (t_name, u_str) in CORE_OBSERVATION_ID_FALLBACKS.items():
        if t_name in ("admission_height_cm", "admission_weight_kg"):
            lo, hi = (100.0, 240.0) if "height" in t_name else (25.0, 350.0)
            obs_map[vid] = MappedObsRule(t_name, -1, lo, hi, "raw", u_str)
        else:
            spec = next(s for s in OBSERVATION_CHANNEL_SPECS if s[0] == t_name)
            obs_map[vid] = MappedObsRule(
                t_name, FEAT_NAME_TO_IDX[t_name], spec[2], spec[3], spec[4], u_str
            )

    ref_rows = _read_csv_from_raw_or_tar(
        raw_dir,
        (
            "hirid_variable_reference.csv",
            "hirid-variable-reference.csv",
            "*variable*reference*.csv*",
        ),
    )
    for row in ref_rows:
        norm = {
            str(k).strip().lower(): str(v or "").strip() for k, v in row.items() if k
        }
        raw_id = norm.get("id") or norm.get("variableid") or ""
        if not raw_id.isdigit():
            continue
        vid = int(raw_id)
        src_tbl = (
            norm.get("source table")
            or norm.get("source_table")
            or norm.get("table")
            or ""
        ).lower()
        vname = (
            norm.get("variable name")
            or norm.get("variable_name")
            or norm.get("name")
            or ""
        )
        unit = norm.get("unit") or ""

        if "pharma" in src_tbl or "drug" in src_tbl or "med" in src_tbl:
            f_idx = _match_pharma_spec(vname)
            if f_idx is not None:
                pharma_map[vid] = f_idx
        elif "obs" in src_tbl or not src_tbl:
            rule = _match_observation_spec(vname, unit)
            if rule is not None:
                obs_map[vid] = rule

    return obs_map, pharma_map


def _parse_iso_datetime(raw: Any) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.replace(tzinfo=None)
    s = str(raw).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1]
    try:
        return datetime.fromisoformat(s[:19].replace(" ", "T"))
    except ValueError:
        return None


def load_general_table(
    raw_dir: Path,
    allowed_subjects: set[str] | None,
    max_subjects: int | None,
    overwrite: bool,
) -> tuple[list[SubjectStay], dict[int, SubjectStay], int]:
    rows = _read_csv_from_raw_or_tar(
        raw_dir, ("general_table.csv", "general_table.csv.gz")
    )
    if not rows:
        raise FileNotFoundError(
            f"`general_table.csv` (or `reference_data.tar.gz`) not found under {raw_dir}. "
            "Run `python3 datasets/hirid/1_download.py` first."
        )

    tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    stays_list: list[SubjectStay] = []
    by_pid: dict[int, SubjectStay] = {}
    skipped = 0

    parsed_rows: list[tuple[int, dict[str, str]]] = []
    for r in rows:
        norm = {str(k).strip().lower(): str(v or "").strip() for k, v in r.items() if k}
        pid_s = norm.get("patientid") or norm.get("patient_id") or ""
        if pid_s.isdigit():
            parsed_rows.append((int(pid_s), norm))
    parsed_rows.sort(key=lambda pair: pair[0])

    for pid, norm in parsed_rows:
        sid = normalize_subject_id(str(pid), DATASET_NAME)
        if allowed_subjects is not None and sid not in allowed_subjects:
            continue

        ehr_dir = tier2_root / sid / MODALITY
        if (
            not overwrite
            and (ehr_dir / "visits.npz").is_file()
            and (ehr_dir / "static.npz").is_file()
        ):
            skipped += 1
            continue

        adm_dt = _parse_iso_datetime(norm.get("admissiontime"))
        if adm_dt is None:
            continue

        age_val: float | None = None
        raw_age = norm.get("age", "")
        if raw_age:
            try:
                av = float(raw_age)
                if 0.0 < av <= 120.0:
                    age_val = av
            except ValueError:
                pass

        sex_raw = norm.get("sex", "").upper()
        sex_norm = (
            "M"
            if sex_raw in ("M", "MALE", "1")
            else ("F" if sex_raw in ("F", "FEMALE", "2") else "U")
        )

        ds_raw = norm.get("discharge_status", "").lower()
        if ds_raw in ("dead", "deceased", "expired", "1"):
            d_status = "dead"
        elif ds_raw in ("alive", "survived", "0"):
            d_status = "alive"
        else:
            d_status = "unknown"

        st_vals = np.zeros(len(STATIC_FEATURE_NAMES), dtype=np.float32)
        st_mask = np.zeros(len(STATIC_FEATURE_NAMES), dtype=bool)
        if age_val is not None:
            st_vals[0] = float(age_val)
            st_mask[0] = True

        g_offset = len(STATIC_CONTINUOUS_FEATURES)
        g_slot = 0 if sex_norm == "F" else (1 if sex_norm == "M" else 2)
        st_vals[g_offset + g_slot] = 1.0
        for k_g in range(len(GENDER_CATEGORIES)):
            st_mask[g_offset + k_g] = True

        stay = SubjectStay(
            patient_id=pid,
            sid=sid,
            sid_idx=len(stays_list),
            t0_dt=adm_dt,
            t0_iso=adm_dt.strftime("%Y-%m-%dT%H:%M:%S"),
            age_years=age_val,
            sex=sex_norm,
            discharge_status=d_status,
            static_values=st_vals,
            static_mask=st_mask,
        )
        stays_list.append(stay)
        by_pid[pid] = stay
        if max_subjects is not None and len(stays_list) >= max_subjects:
            break

    return stays_list, by_pid, skipped


def _iter_table_rows(
    raw_dir: Path,
    table_tag: str,
    wanted_cols: tuple[str, ...],
) -> Iterator[dict[str, Any]]:
    pq_files = [
        p
        for p in sorted(raw_dir.rglob("*.parquet"))
        if p.is_file()
        and table_tag in p.as_posix().lower()
        and "merged" not in p.as_posix().lower()
    ]
    if pq_files:
        for pq_p in pq_files:
            yield from _stream_parquet_file(pq_p, wanted_cols)
        return

    csv_files = [
        p
        for p in sorted(raw_dir.rglob("*"))
        if p.is_file()
        and p.name.lower().endswith((".csv", ".csv.gz"))
        and table_tag in p.as_posix().lower()
        and "merged" not in p.as_posix().lower()
        and "variable_reference" not in p.name.lower()
        and "general_table" not in p.name.lower()
    ]
    if csv_files:
        for csv_p in csv_files:
            with open_text_stream(csv_p) as fh:
                yield from csv.DictReader(fh)
        return

    tar_files = [
        p
        for p in sorted(raw_dir.rglob("*.tar*"))
        if p.is_file()
        and table_tag in p.name.lower()
        and "merged" not in p.name.lower()
    ]
    for tar_p in tar_files:
        with tarfile.open(tar_p, mode="r:*") as tf:
            for member in tf:
                if not member.isfile() or Path(member.name).name.startswith("."):
                    continue
                low_m = member.name.lower()
                if low_m.endswith(".parquet"):
                    fh_raw = tf.extractfile(member)
                    if fh_raw is None:
                        continue
                    with tempfile.NamedTemporaryFile(
                        suffix=".parquet", delete=True
                    ) as tmp_pq:
                        shutil.copyfileobj(fh_raw, tmp_pq)
                        tmp_pq.flush()
                        yield from _stream_parquet_file(Path(tmp_pq.name), wanted_cols)
                elif low_m.endswith((".csv", ".csv.gz")):
                    fh_raw = tf.extractfile(member)
                    if fh_raw is None:
                        continue
                    if low_m.endswith(".gz"):
                        with gzip.open(
                            fh_raw,
                            mode="rt",
                            encoding="utf-8",
                            errors="replace",
                            newline="",
                        ) as gz_txt:
                            yield from csv.DictReader(gz_txt)
                    else:
                        txt_wrap = io.TextIOWrapper(
                            fh_raw, encoding="utf-8", errors="replace", newline=""
                        )
                        yield from csv.DictReader(txt_wrap)


def _stream_parquet_file(
    pq_path: Path, wanted_cols: tuple[str, ...]
) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Reading HiRID Parquet shard `{pq_path.name}` requires `pyarrow`.\n"
            f"{install_hint('pyarrow', rerun='python3 datasets/hirid/2_preprocess.py')}\n"
            "Or run `1_download.py --format csv` to use stdlib CSV streaming."
        ) from exc

    pf = pq.ParquetFile(pq_path)
    avail = {name.lower(): name for name in pf.schema.names}
    read_cols = [avail[c] for c in wanted_cols if c in avail]
    for batch in pf.iter_batches(batch_size=131_072, columns=read_cols):
        cols_py = {
            k.lower(): batch.column(i).to_pylist()
            for i, k in enumerate(batch.schema.names)
        }
        n_rows = batch.num_rows
        keys = tuple(cols_py.keys())
        arrays = tuple(cols_py[k] for k in keys)
        for idx in range(n_rows):
            yield {k: arr[idx] for k, arr in zip(keys, arrays, strict=True)}


def stream_observations(
    raw_dir: Path,
    by_pid: dict[int, SubjectStay],
    obs_map: dict[int, MappedObsRule],
    spiller: WindowedEhrSpiller,
    bin_minutes: float,
    log_every_rows: int,
) -> int:
    accepted = 0
    scanned = 0
    t0 = time.monotonic()

    for row in _iter_table_rows(
        raw_dir,
        "observation_tables",
        ("patientid", "datetime", "variableid", "value", "status"),
    ):
        scanned += 1
        if log_every_rows > 0 and scanned % log_every_rows == 0:
            rate = scanned / max(1e-3, time.monotonic() - t0)
            print(
                f"  [OBS] scanned={scanned:,} | accepted={accepted:,} | {rate:,.0f} rows/s | RSS={current_rss_mb():.0f} MB"
            )

        raw_pid = row.get("patientid")
        if raw_pid is None:
            continue
        try:
            pid = int(raw_pid)
        except (TypeError, ValueError):
            continue
        stay = by_pid.get(pid)
        if stay is None:
            continue

        dt = _parse_iso_datetime(row.get("datetime"))
        if dt is None:
            continue
        offset_min = (dt - stay.t0_dt).total_seconds() / 60.0
        if offset_min < -1440.0 or offset_min > 180.0 * 1440.0:
            continue
        if offset_min > stay.last_obs_min:
            stay.last_obs_min = offset_min

        raw_vid = row.get("variableid")
        raw_val = row.get("value")
        if raw_vid is None or raw_val is None or raw_val == "":
            continue
        try:
            vid = int(raw_vid)
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(val):
            continue

        rule = obs_map.get(vid)
        if rule is None:
            continue

        conv = _convert_unit(val, rule.unit_kind, rule.raw_unit)
        if not (rule.lo <= conv <= rule.hi):
            continue

        if rule.target == "admission_height_cm":
            if stay.height_cm is None:
                stay.height_cm = conv
            continue
        if rule.target == "admission_weight_kg":
            if stay.weight_kg is None:
                stay.weight_kg = conv
            continue

        bin_idx = int(math.floor(max(0.0, offset_min) / bin_minutes))
        spiller.emit(stay.sid_idx, stay.patient_id, bin_idx, rule.feat_idx, conv)
        accepted += 1

    return accepted


def stream_pharma(
    raw_dir: Path,
    by_pid: dict[int, SubjectStay],
    pharma_map: dict[int, int],
    spiller: WindowedEhrSpiller,
    bin_minutes: float,
    log_every_rows: int,
) -> int:
    accepted = 0
    scanned = 0
    t0 = time.monotonic()

    for row in _iter_table_rows(
        raw_dir,
        "pharma_records",
        ("patientid", "givenat", "enteredentryat", "pharmaid", "givendose"),
    ):
        scanned += 1
        if log_every_rows > 0 and scanned % log_every_rows == 0:
            rate = scanned / max(1e-3, time.monotonic() - t0)
            print(
                f"  [PHARMA] scanned={scanned:,} | accepted={accepted:,} | {rate:,.0f} rows/s | RSS={current_rss_mb():.0f} MB"
            )

        raw_pid = row.get("patientid")
        if raw_pid is None:
            continue
        try:
            pid = int(raw_pid)
        except (TypeError, ValueError):
            continue
        stay = by_pid.get(pid)
        if stay is None:
            continue

        dt = _parse_iso_datetime(row.get("givenat") or row.get("enteredentryat"))
        if dt is None:
            continue
        offset_min = (dt - stay.t0_dt).total_seconds() / 60.0
        if offset_min < -1440.0 or offset_min > 180.0 * 1440.0:
            continue
        if offset_min > stay.last_obs_min:
            stay.last_obs_min = offset_min

        raw_phid = row.get("pharmaid")
        raw_dose = row.get("givendose")
        if raw_phid is None:
            continue
        try:
            phid = int(raw_phid)
            dose = float(raw_dose) if (raw_dose is not None and raw_dose != "") else 1.0
        except (TypeError, ValueError):
            continue
        if not math.isfinite(dose) or dose <= 0.0:
            continue

        feat_idx = pharma_map.get(phid)
        if feat_idx is None:
            continue

        bin_idx = int(math.floor(max(0.0, offset_min) / bin_minutes))
        spiller.emit(stay.sid_idx, stay.patient_id, bin_idx, feat_idx, 1.0)
        accepted += 1

    return accepted


def _write_tier2_timeline(
    tier2_root: Path,
    sid: str,
    t0_iso: str,
    static_covariates: dict[str, object],
    censoring: dict[str, object],
) -> None:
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
    if "candidate_t0_iso" in params or has_varkw:
        kwargs["candidate_t0_iso"] = t0_iso
    if "t0_source" in params or has_varkw:
        kwargs["t0_source"] = "hirid_icu_admissiontime"
    if "date_shift_note" in params or has_varkw:
        kwargs["date_shift_note"] = (
            "HiRID de-identified 22nd-century shifted timestamps; intra-stay intervals exact."
        )
    try:
        upsert_subject_timeline(**kwargs)  # type: ignore[arg-type]
    except Exception:
        pass

    subj_dir = tier2_root / sid
    subj_dir.mkdir(parents=True, exist_ok=True)
    tl_path = subj_dir / "subject_timeline.json"
    data: dict[str, Any] = {}
    if tl_path.is_file():
        try:
            data = json.loads(tl_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data["dataset"] = DATASET_NAME
    data["subject_id"] = sid
    data["t0_iso"] = data.get("t0_iso") or t0_iso
    data["t0_source"] = data.get("t0_source") or "hirid_icu_admissiontime"
    data["date_shift_note"] = (
        data.get("date_shift_note")
        or "HiRID de-identified 22nd-century shifted timestamps; intra-stay intervals exact."
    )
    mods = set(data.get("modalities_present") or data.get("modalities") or [])
    mods.add(MODALITY)
    data["modalities_present"] = sorted(mods)
    data["static_covariates"] = {
        **(data.get("static_covariates") or {}),
        **static_covariates,
    }
    data["censoring"] = {**(data.get("censoring") or {}), **censoring}
    tmp = subj_dir / ".tmp_subject_timeline.json"
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(tl_path)


def commit_buckets_to_tier2(
    stays_list: list[SubjectStay],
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
            uniq_sids.tolist(), starts.tolist(), counts.tolist(), strict=True
        ):
            stay = stays_list[int(s_idx_val)]
            sub = recs[st_i : st_i + cnt_i]

            if stay.height_cm is not None:
                stay.static_values[1] = float(stay.height_cm)
                stay.static_mask[1] = True
            if stay.weight_kg is not None:
                stay.static_values[2] = float(stay.weight_kg)
                stay.static_mask[2] = True
            if stay.height_cm is not None and stay.weight_kg is not None:
                bmi = stay.weight_kg / ((stay.height_cm / 100.0) ** 2)
                if 10.0 <= bmi <= 90.0:
                    stay.static_values[3] = float(bmi)
                    stay.static_mask[3] = True

            bin_pairs: list[tuple[int, int]] = []
            pair_to_row: dict[tuple[int, int], int] = {}
            for b_v, u_v in zip(
                sub["bin_idx"].tolist(), sub["stay_id"].tolist(), strict=True
            ):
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
                sub["sum_val"].tolist(),
                strict=True,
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

            min_offsets = np.array(
                [bp[0] * bin_minutes for bp in bin_pairs], dtype=np.float64
            )
            days_from_t0 = (min_offsets / 1440.0).astype(np.float32)
            stay_ids_arr = np.array([bp[1] for bp in bin_pairs], dtype=np.int64)
            acq_dates_iso = np.array(
                [
                    (stay.t0_dt + timedelta(minutes=float(m))).strftime(
                        "%Y-%m-%dT%H:%M:%S"
                    )
                    for m in min_offsets
                ],
                dtype="<U19",
            )

            ehr_dir = get_subject_dir(
                DATASET_NAME, "2_preprocessed", stay.sid, MODALITY
            )
            with atomic_subject_dir(ehr_dir) as staging_dir:
                np.savez_compressed(
                    staging_dir / "static.npz",
                    values=stay.static_values,
                    obs_mask=stay.static_mask,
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

            censor_days = round(
                max(float(days_from_t0[-1]), stay.last_obs_min / 1440.0), 4
            )
            censoring: dict[str, object] = {
                "discharge_status": stay.discharge_status,
                "censor_days_from_t0": censor_days,
            }
            if stay.discharge_status in ("alive", "dead"):
                mort_flag = 1 if stay.discharge_status == "dead" else 0
                censoring["icu_mortality"] = mort_flag
                censoring["hospital_mortality"] = mort_flag

            static_covs: dict[str, object] = {
                "hospital_id": "inselspital_bern",
                "site_id": "inselspital_bern",
                "care_unit": "icu_bern",
                "num_ehr_bins": n_bins,
                "bin_hours": bin_hours,
            }
            if stay.age_years is not None:
                static_covs["age_years"] = float(stay.age_years)
            if stay.sex != "U":
                static_covs["sex"] = stay.sex
            if stay.height_cm is not None:
                static_covs["height_cm"] = round(stay.height_cm, 2)
            if stay.weight_kg is not None:
                static_covs["weight_kg"] = round(stay.weight_kg, 2)

            _write_tier2_timeline(
                tier2_root=tier2_root,
                sid=stay.sid,
                t0_iso=stay.t0_iso,
                static_covariates=static_covs,
                censoring=censoring,
            )
            written_subjects += 1
            written_bins += n_bins

        del recs

    return written_subjects, written_bins


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="HiRID v1.1.1 Step 2 (1_raw Parquet/CSV -> 2_preprocessed/<sid>/ehr_tab/{static.npz,visits.npz})."
    )
    p.add_argument("--source", type=Path, default=get_tier_dir(DATASET_NAME, "1_raw"))
    p.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional subset of HiRID `patientid`s.",
    )
    p.add_argument(
        "--max-subjects",
        type=int,
        default=0,
        help="Max admissions to process (0 = ALL).",
    )
    p.add_argument(
        "--bin-hours",
        type=float,
        default=1.0,
        help="Aggregation window in hours (default: 1.0).",
    )
    p.add_argument(
        "--num-buckets",
        type=int,
        default=64,
        help="Binary hash-spill buckets (default: 64).",
    )
    p.add_argument("--log-every-rows", type=int, default=5_000_000)
    p.add_argument(
        "--skip-pharma", action="store_true", help="Skip streaming `pharma_records`."
    )
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = args.source.expanduser().resolve()
    if not raw_dir.is_dir():
        sys.exit(
            f"Error: HiRID raw directory not found: {raw_dir}. Run `datasets/hirid/1_download.py` first."
        )

    allowed = (
        {normalize_subject_id(s, DATASET_NAME) for s in args.subjects}
        if args.subjects
        else None
    )
    limit = resolve_subject_limit(args.max_subjects)

    stays_list, by_pid, skipped = load_general_table(
        raw_dir,
        allowed_subjects=allowed,
        max_subjects=limit,
        overwrite=args.overwrite,
    )
    obs_map, pharma_map = build_variable_maps(raw_dir)
    print(
        f"[2_preprocess:hirid] Queued {len(stays_list):,} ICU admission(s) (skipped_complete={skipped:,}) | "
        f"mapped {len(obs_map)} observation IDs & {len(pharma_map)} pharma IDs."
    )
    if not stays_list:
        return 0

    tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    if args.dry_run:
        print(
            f"[DRY-RUN:hirid] Would stream observations/pharma in {args.bin_hours:.2f}h bins into "
            f"{tier2_root}/<patientid>/{MODALITY}/{{static.npz,visits.npz}}"
        )
        return 0

    tier2_root.mkdir(parents=True, exist_ok=True)
    ensure_free_space(
        tier2_root, extra_bytes=128 * (1024**2), min_free_gb=args.min_free_gb
    )

    bin_minutes = float(args.bin_hours) * 60.0
    spiller = WindowedEhrSpiller(
        tier2_root / ".tmp_hirid_spill", num_buckets=args.num_buckets
    )
    try:
        print("[2_preprocess:hirid] Streaming `observation_tables` ...")
        n_obs = stream_observations(
            raw_dir, by_pid, obs_map, spiller, bin_minutes, args.log_every_rows
        )
        print(f"  -> accepted {n_obs:,} physiological & lab measurements.")

        if not args.skip_pharma:
            print("[2_preprocess:hirid] Streaming `pharma_records` ...")
            n_ph = stream_pharma(
                raw_dir, by_pid, pharma_map, spiller, bin_minutes, args.log_every_rows
            )
            print(f"  -> accepted {n_ph:,} active medication administration events.")

        written_subj, written_bins = commit_buckets_to_tier2(
            stays_list=stays_list,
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
        f"[DONE] HiRID 2_preprocessed ready in {tier2_root} | "
        f"subjects_written={written_subj:,} | clinical_bins={written_bins:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
