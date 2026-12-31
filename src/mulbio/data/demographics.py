"""
Pull age, sex and diagnosis out of cohort CSVs into `static_covariates`.

ADNI and OASIS write no `static_covariates` at all, which blocks every probe that
needs a label: brain age, the sex floor check, AD/MCI/CN slope stratification and
any leave-one-cohort-out run. Those are also the two cohorts where those probes
matter most, since they are the ones with atrophy.

The columns are known and stable per cohort family (ADNIMERGE, the OASIS
cross-sectional and longitudinal sheets, UDS Form D1), so this scans whatever CSVs
are staged under `1_raw/` for recognised headers rather than demanding one exact
filename. A cohort that stages no clinical CSV simply yields nothing, which the
caller reports; it is never silently filled with zeros.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

# Ordered by preference: the first header present in a file wins.
SUBJECT_COLUMNS: tuple[str, ...] = (
    "PTID",
    "RID",
    "Subject",
    "SubjectID",
    "subject_id",
    "participant_id",
    "OASISID",
    "OASIS_session_label",
    "MRI ID",
    "ID",
    "Session",
)
AGE_COLUMNS: tuple[str, ...] = (
    "AGE",
    "Age",
    "age",
    "ageAtEntry",
    "age_at_visit",
    "AGE_BL",
)
SEX_COLUMNS: tuple[str, ...] = (
    "PTGENDER",
    "M/F",
    "Sex",
    "SEX",
    "GENDER",
    "gender",
    "sex",
)
DX_COLUMNS: tuple[str, ...] = (
    "DX",
    "DX_bl",
    "DIAGNOSIS",
    "Diagnosis",
    "dx",
    "cdr",
    "CDR",
    "CDRGLOB",
)
APOE_COLUMNS: tuple[str, ...] = ("APOE4", "apoe4", "APOE_genotype")
MMSE_COLUMNS: tuple[str, ...] = ("MMSE", "mmse", "MMSCORE")

# OASIS session ids look like OAS2_0001_MR1 / OAS30001_MR_d0129; the subject is the
# leading accession. ADNI PTIDs look like 011_S_0002 and are already subject-level.
_OASIS_SESSION = re.compile(r"^(OAS\d*_?\d+)", re.IGNORECASE)


def normalize_subject_id(raw: str) -> str:
    """Reduce a session-level identifier to its subject-level accession."""
    token = str(raw).strip()
    if not token:
        return ""
    m = _OASIS_SESSION.match(token)
    if m and ("_MR" in token.upper() or "_D" in token.upper()):
        return m.group(1)
    return token


def _pick(fieldnames: Iterable[str], candidates: Iterable[str]) -> str | None:
    present = {f.strip(): f for f in fieldnames if f}
    for c in candidates:
        if c in present:
            return present[c]
    lowered = {f.strip().lower(): f for f in fieldnames if f}
    for c in candidates:
        if c.lower() in lowered:
            return lowered[c.lower()]
    return None


def _to_float(raw: Any) -> float | None:
    if raw is None:
        return None
    token = str(raw).strip()
    if not token or token.upper() in {"NA", "N/A", "NAN", "", "."}:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _normalize_sex(raw: Any) -> str | None:
    """ADNI writes Male/Female or 1/2; OASIS writes M/F. Emit M or F."""
    token = str(raw or "").strip().lower()
    if token in {"m", "male", "1", "1.0"}:
        return "M"
    if token in {"f", "female", "2", "2.0"}:
        return "F"
    return None


def scan_demographics(raw_dir: Path, max_files: int = 400) -> dict[str, dict[str, Any]]:
    """
    Collect per-subject demographics from every recognisable CSV under `raw_dir`.

    Later files refine earlier ones rather than replacing them, so a baseline sheet
    and a longitudinal sheet can both contribute. A field already set is not
    overwritten by a blank, which keeps a sparse follow-up row from erasing a
    populated baseline.
    """
    out: dict[str, dict[str, Any]] = {}
    if not raw_dir.is_dir():
        return out

    for n, csv_path in enumerate(sorted(raw_dir.rglob("*.csv"))):
        if n >= max_files:
            break
        try:
            with open(csv_path, encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh)
                names = reader.fieldnames or []
                sid_col = _pick(names, SUBJECT_COLUMNS)
                if sid_col is None:
                    continue
                cols = {
                    "age_years": _pick(names, AGE_COLUMNS),
                    "sex": _pick(names, SEX_COLUMNS),
                    "diagnosis": _pick(names, DX_COLUMNS),
                    "apoe4": _pick(names, APOE_COLUMNS),
                    "mmse": _pick(names, MMSE_COLUMNS),
                }
                if not any(cols.values()):
                    continue

                for row in reader:
                    sid = normalize_subject_id(row.get(sid_col, ""))
                    if not sid:
                        continue
                    rec = out.setdefault(sid, {})
                    for field, col in cols.items():
                        if col is None:
                            continue
                        raw = row.get(col)
                        if field == "sex":
                            val: Any = _normalize_sex(raw)
                        elif field == "diagnosis":
                            token = str(raw or "").strip()
                            val = token or None
                        else:
                            val = _to_float(raw)
                        if val is not None and rec.get(field) in (None, "", "U"):
                            rec[field] = val
        except (OSError, csv.Error):
            continue
    return out


def covariates_for_subject(
    demographics: Mapping[str, Mapping[str, Any]], subject_id: str
) -> dict[str, Any]:
    """`static_covariates` for one subject, keyed so `eval.covariates` recognises them."""
    rec = demographics.get(subject_id) or demographics.get(
        normalize_subject_id(subject_id)
    )
    if not rec:
        return {}
    cov: dict[str, Any] = {}
    if rec.get("age_years") is not None:
        cov["age_years"] = float(rec["age_years"])
    if rec.get("sex"):
        cov["sex"] = rec["sex"]
    if rec.get("diagnosis"):
        cov["diagnosis"] = str(rec["diagnosis"])
    if rec.get("apoe4") is not None:
        cov["apoe4"] = float(rec["apoe4"])
    if rec.get("mmse") is not None:
        cov["mmse"] = float(rec["mmse"])
    return cov
