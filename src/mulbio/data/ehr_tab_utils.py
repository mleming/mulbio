#!/usr/bin/env python3
"""
data/adni/ehr_tab_utils.py

Dataset-scoped `ADNIMERGE2` CSV ingestion (Tier-2 `ehr_tab/visits.npz`) and
leakage-free z-scored longitudinal tensorization (Tier-3 `ehr_tab/visits.pt`)
for `adni`.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mulbio.data.utils import (
    ModalityName,
    atomic_subject_dir,
    current_rss_mb,
    ensure_free_space,
    get_subject_dir,
    get_tier_dir,
    normalize_subject_id,
    parse_iso_timestamp,
    read_subject_timeline,
    rebase_subject_t0_if_earlier,
    resolve_subject_limit,
    upsert_subject_timeline,
)

DATASET_NAME = "adni"
EHR_MODALITY = "ehr_tab"

ADNI_SID_EXACT_RE = re.compile(r"^\d{3}_S_\d{4}$")
DATE_COL_CANDIDATES = (
    "EXAMDATE",
    "VISDATE",
    "USERDATE",
    "USERDATE2",
    "RUNDATE",
    "SCANDATE",
    "COLPROT_DATE",
)
ID_COL_CANDIDATES = ("PTID", "SUBJECT_ID", "USUBJID", "RID")
DROP_COLS_EXACT = {
    "PHASE",
    "PTID",
    "RID",
    "VISCODE",
    "VISCODE2",
    "EXAMDATE",
    "VISDATE",
    "USERDATE",
    "USERDATE2",
    "ORIGPROT",
    "COLPROT",
    "SITEID",
    "FLDSTRENG",
    "FSVERSION",
    "IMAGEUID",
    "LONIUID",
    "RUNDATE",
    "UPDATE_STAMP",
}
SKIP_TABLE_PREFIXES = (
    "ADNIMERGE2_DATADIC",
    "ADNIMERGE2_DERIVED_DATADIC",
    "ADNIMERGE2_REMOTE_DATADIC",
    "ADNIMERGE2_MUSE_volume_ADNI123_DATADIC",
    "ADNIMERGE2_UCSFFSX",
    "ADNIMERGE2_UCSFFSL",
    "ADNIMERGE2_MUSE_",
    "ADNIMERGE2_BAIPETNMRC",
    "ADNIMERGE2_ADSP_PHC_T1_",
    "ADNIMERGE2_ADSP_PHC_PET_",
    "ADNIMERGE2_ADSP_PHC_FLAIR",
    "ADNIMERGE2_PETQC",
    "ADNIMERGE2_MRIQC",
    "ADNIMERGE2_TAUQC",
    "ADNIMERGE2_AMYQC",
    "ADNIMERGE2_AV45QC",
)
DX_MAP = {
    "CN": 0.0,
    "NL": 0.0,
    "SMC": 0.5,
    "MCI": 1.0,
    "EMCI": 1.0,
    "LMCI": 1.5,
    "AD": 2.0,
    "DEMENTIA": 2.0,
}


def discover_adnimerge_csvs(tabular_dir: Path) -> list[Path]:
    if not tabular_dir.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(tabular_dir.glob("*.csv")):
        if p.name.startswith("ADNIMERGE2_") and p.name.startswith(SKIP_TABLE_PREFIXES):
            continue
        out.append(p)
    return out


#: Tokens ADNI writes in a DATE column to mean "no date". `-4` is ADNI's missing
#: code throughout; `-1` is used for "unknown" or "not done".
ADNI_MISSING_DATE_TOKENS = frozenset({"NA", "NAN", "NULL", "-4", "-1"})

#: Values ADNI writes in a NUMERIC column to mean "no measurement".
#:
#: `-4` is here and `-1` deliberately is not, which looks inconsistent with the
#: date tokens above and is not. A date column has no legitimate negative value,
#: so filtering both costs nothing there. A numeric column does: a change score
#: or an asymmetry index of -1 is an ordinary result, and dropping every one of
#: them would lose far more real data than the occasional genuine -4 that this
#: filter discards. Add to this tuple only for a code with no plausible reading
#: as a measurement.
ADNI_MISSING_NUMERIC_VALUES = (-4.0,)


def _normalize_date(raw: str) -> str | None:
    s = raw.strip()
    if not s or s.upper() in ADNI_MISSING_DATE_TOKENS:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
        try:
            from datetime import datetime

            dt = datetime.strptime(s[:19], fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _parse_numeric(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.upper() in {"NA", "NAN", "NULL", ".", ""}:
        return None
    up = s.upper()
    if up in DX_MAP:
        return DX_MAP[up]
    if up in {"YES", "TRUE", "POS", "POSITIVE"}:
        return 1.0
    if up in {"NO", "FALSE", "NEG", "NEGATIVE"}:
        return 0.0
    # Strip inequality qualifiers like "<42" or ">1200" only if numeric core parses
    cleaned = s.lstrip("<>=")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if not np.isfinite(val):
        return None
    # Checked against the parsed value, not the raw text, so `-4`, `-4.0` and
    # `-4.00` are all recognised as the same missing code.
    if any(val == code for code in ADNI_MISSING_NUMERIC_VALUES):
        return None
    return val


def _build_rid_to_ptid(csv_paths: list[Path]) -> dict[str, str]:
    rid_map: dict[str, str] = {}
    for p in csv_paths:
        if "ADSL" not in p.name and "PTDEMOG" not in p.name:
            continue
        with open(p, encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                continue
            if "RID" not in reader.fieldnames or "PTID" not in reader.fieldnames:
                continue
            for row in reader:
                ptid = normalize_subject_id(row.get("PTID", ""), DATASET_NAME)
                rid = (row.get("RID") or "").strip()
                if rid and ADNI_SID_EXACT_RE.match(ptid):
                    rid_map.setdefault(rid, ptid)
    return rid_map


def _detect_long_value_cols(fieldnames: Sequence[str]) -> tuple[str, str] | None:
    upper_map = {f.upper(): f for f in fieldnames}
    for key_col in ("PARAMCD", "TESTCD", "LABTEST", "ANALYTE", "ITEM"):
        if key_col in upper_map:
            for val_col in ("AVAL", "STRESN", "RESULT", "VALUE", "VAL"):
                if val_col in upper_map:
                    return upper_map[key_col], upper_map[val_col]
    return None


def run_adni_ehr_tab_preprocess(
    *,
    tabular_dir: Path,
    subjects: list[str] | None = None,
    max_subjects: int = 0,
    min_free_gb: float = 20.0,
    overwrite: bool = False,
    dry_run: bool = False,
) -> int:
    """
    Stream `ADNIMERGE2_*.csv` files into per-subject visit matrices under:
      data/adni/2_preprocessed/<sid>/ehr_tab/visits.npz
    """
    csv_paths = discover_adnimerge_csvs(tabular_dir)
    if not csv_paths:
        return 0

    allowed = (
        {normalize_subject_id(s, DATASET_NAME) for s in subjects} if subjects else None
    )
    limit = resolve_subject_limit(max_subjects)
    rid_to_ptid = _build_rid_to_ptid(csv_paths)

    # subject_id -> date_iso -> feature_name -> float_value
    records: dict[str, dict[str, dict[str, float]]] = {}
    feature_set: set[str] = set()

    for csv_p in csv_paths:
        table_tag = csv_p.stem.replace("ADNIMERGE2_", "")
        with open(csv_p, encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames or []
            if not fields:
                continue

            id_col = next((c for c in ID_COL_CANDIDATES if c in fields), None)
            if id_col is None:
                continue
            date_cols = [c for c in DATE_COL_CANDIDATES if c in fields]
            long_pair = _detect_long_value_cols(fields)

            if long_pair is not None:
                key_col, val_col = long_pair
                for row in reader:
                    raw_id = (row.get(id_col) or "").strip()
                    sid = (
                        rid_to_ptid.get(raw_id, "")
                        if id_col == "RID"
                        else normalize_subject_id(raw_id, DATASET_NAME)
                    )
                    if not ADNI_SID_EXACT_RE.match(sid):
                        continue
                    if allowed is not None and sid not in allowed:
                        continue

                    dt_iso = next(
                        (
                            d
                            for c in date_cols
                            if (d := _normalize_date(row.get(c, "")))
                        ),
                        "1900-01-01",
                    )
                    feat_key = (row.get(key_col) or "").strip()
                    val = _parse_numeric(row.get(val_col, ""))
                    if not feat_key or val is None:
                        continue
                    fname = f"{table_tag}:{feat_key}"
                    feature_set.add(fname)
                    records.setdefault(sid, {}).setdefault(dt_iso, {})[fname] = val
            else:
                num_cols = [
                    c
                    for c in fields
                    if c not in DROP_COLS_EXACT and c not in date_cols and c != id_col
                ]
                for row in reader:
                    raw_id = (row.get(id_col) or "").strip()
                    sid = (
                        rid_to_ptid.get(raw_id, "")
                        if id_col == "RID"
                        else normalize_subject_id(raw_id, DATASET_NAME)
                    )
                    if not ADNI_SID_EXACT_RE.match(sid):
                        continue
                    if allowed is not None and sid not in allowed:
                        continue

                    dt_iso = next(
                        (
                            d
                            for c in date_cols
                            if (d := _normalize_date(row.get(c, "")))
                        ),
                        "1900-01-01",
                    )
                    visit_bucket = records.setdefault(sid, {}).setdefault(dt_iso, {})
                    for c in num_cols:
                        val = _parse_numeric(row.get(c, ""))
                        if val is not None:
                            fname = f"{table_tag}:{c}"
                            feature_set.add(fname)
                            visit_bucket[fname] = val

    if not records:
        print(f"[EHR-TAB] No valid ADNI subject rows found in {tabular_dir}.")
        return 0

    all_sids = sorted(records.keys())
    if limit is not None:
        all_sids = all_sids[:limit]

    feature_names = sorted(feature_set)
    feat_to_idx = {f: i for i, f in enumerate(feature_names)}
    n_feat = len(feature_names)

    if dry_run:
        print(
            f"[DRY-RUN:EHR-TAB] {len(csv_paths)} table(s) -> {len(all_sids):,} ADNI subject(s), "
            f"{n_feat:,} numeric features -> 2_preprocessed/<sid>/{EHR_MODALITY}/visits.npz"
        )
        return len(all_sids)

    tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    ensure_free_space(tier2_root, extra_bytes=256 * (1024**2), min_free_gb=min_free_gb)

    # Save shared feature schema once at Tier-2 root
    (tier2_root / "ehr_tab_features.json").write_text(
        json.dumps({"feature_names": feature_names}, indent=2) + "\n", encoding="utf-8"
    )

    written = 0
    for sid in all_sids:
        out_dir = get_subject_dir(
            DATASET_NAME, "2_preprocessed", sid, cast(ModalityName, EHR_MODALITY)
        )
        npz_path = out_dir / "visits.npz"
        if not overwrite and npz_path.is_file():
            continue

        visit_map = records[sid]
        dates_sorted = sorted(visit_map.keys(), key=lambda d: parse_iso_timestamp(d))
        n_visits = len(dates_sorted)

        values = np.zeros((n_visits, n_feat), dtype=np.float32)
        obs_mask = np.zeros((n_visits, n_feat), dtype=np.uint8)
        for v_i, d_iso in enumerate(dates_sorted):
            for fname, val in visit_map[d_iso].items():
                f_i = feat_to_idx[fname]
                values[v_i, f_i] = val
                obs_mask[v_i, f_i] = 1

        # Anchor / rebase timeline only using real visit dates (ignore sentinel 1900-01-01)
        real_dates = [d for d in dates_sorted if not d.startswith("1900-01-01")]
        t0_iso: str | None = None
        if real_dates:
            earliest_iso = real_dates[0]
            existing_tl = (
                read_subject_timeline(DATASET_NAME, "2_preprocessed", sid) or {}
            )
            old_t0 = existing_tl.get("t0_iso")
            old_src = str(existing_tl.get("t0_source") or "")
            if (
                isinstance(old_t0, str)
                and old_t0
                and old_src != "static_germline_cohort"
            ):
                best_t0 = min(
                    (earliest_iso, old_t0), key=lambda s: parse_iso_timestamp(s)
                )
                t0_iso = rebase_subject_t0_if_earlier(
                    DATASET_NAME, "2_preprocessed", sid, best_t0
                )
            else:
                t0_iso = earliest_iso
            t0_iso = upsert_subject_timeline(
                dataset=DATASET_NAME,
                tier="2_preprocessed",
                subject_id=sid,
                modality=EHR_MODALITY,
                candidate_t0_iso=t0_iso,
                t0_source="earliest_adnimerge_visit",
            )

        with atomic_subject_dir(out_dir) as staging:
            np.savez_compressed(
                staging / "visits.npz",
                dates_iso=np.array(dates_sorted),
                values=values,
                obs_mask=obs_mask,
                t0_iso=np.array([t0_iso or ""]),
            )
        written += 1

    print(
        f"[EHR-TAB-SUMMARY] Wrote {written:,} `visits.npz` file(s) ({n_feat:,} features) "
        f"for {DATASET_NAME} (RSS={current_rss_mb():.0f} MB)."
    )
    return written
