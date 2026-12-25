#!/usr/bin/env python3
"""
data/mimic/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed):
Streams MIMIC-IV (`hosp/`, `icu/`), MIMIC-IV-Note (`note/`), and optional linked
MIMIC-CXR-JPG / MIMIC-IV-ECG (`machine_measurements.csv`) tables from
`data/mimic/1_raw/`, mapping everything cleanly into the canonical MulBio
modalities (`ehr_txt`, `ehr_tab`, `im`) anchored on `subject_timeline.json`:

  - `ehr_txt`: discharge summaries, radiology reports, + optional ECG report text
  - `ehr_tab`: hospital labs, ICU vitals, + optional ECG quantitative intervals/axes
  - `im`     : MIMIC-CXR-JPG chest radiographs (when present in `1_raw/`)

Run from repo root:
    python3 -m data.mimic.2_preprocess --max-subjects 50 --dry-run
    python3 -m data.mimic.2_preprocess --modalities ehr_txt ehr_tab --max-subjects 500
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Iterator, TextIO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.utils import (
    DiskSpaceError,
    TEMPORAL_PREFIX_RE,
    atomic_subject_dir,
    compute_days_from_t0,
    ensure_free_space,
    format_temporal_filename,
    get_subject_dir,
    get_tier_dir,
    parse_iso_timestamp,
    read_subject_timeline,
    rebase_subject_t0_if_earlier,
    write_subject_timeline,
)

DATASET_NAME = "mimic_iv"
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")
MIMIC_MODALITIES = ("ehr_txt", "ehr_tab", "im")

# Quantitative columns in MIMIC-IV-ECG `machine_measurements.csv` folded into `ehr_tab`
ECG_NUMERIC_COLS: tuple[tuple[str, str, str], ...] = (
    ("rr_interval", "ECG RR Interval", "msec"),
    ("p_onset", "ECG P-Wave Onset", "msec"),
    ("p_end", "ECG P-Wave End", "msec"),
    ("qrs_onset", "ECG QRS Onset", "msec"),
    ("qrs_end", "ECG QRS End", "msec"),
    ("t_end", "ECG T-Wave End", "msec"),
    ("p_axis", "ECG P-Wave Axis", "deg"),
    ("qrs_axis", "ECG QRS Axis", "deg"),
    ("t_axis", "ECG T-Wave Axis", "deg"),
)
# Sentinel values used by ECG carts when an axis/interval cannot be measured
ECG_SENTINEL_ABS_MAX = 25000.0


@dataclass
class RunningMoments:
    """Online Welford accumulator for per-feature z-score normalization."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    @property
    def std(self) -> float:
        if self.count < 2:
            return 1.0
        val = math.sqrt(max(0.0, self.m2 / (self.count - 1)))
        return val if val > 1e-6 else 1.0


@dataclass
class SubjectMeta:
    gender: str = "U"
    anchor_age: int | None = None
    anchor_year: int | None = None
    anchor_year_group: str = ""
    dod_iso: str | None = None
    deathtime_iso: str | None = None
    earliest_iso: str | None = None
    modalities: set[str] = field(default_factory=set)

    def observe_time(self, iso_str: str | None) -> None:
        if not iso_str:
            return
        if self.earliest_iso is None or parse_iso_timestamp(iso_str) < parse_iso_timestamp(self.earliest_iso):
            self.earliest_iso = iso_str


def discover_mimic_tables(raw_root: Path) -> dict[str, Path]:
    """Locate MIMIC-IV, Note, CXR-JPG, and ECG measurement CSVs anywhere under `1_raw/`."""
    exact_known = {
        "patients",
        "admissions",
        "labevents",
        "d_labitems",
        "icustays",
        "chartevents",
        "d_items",
        "discharge",
        "radiology",
        "machine_measurements",  # MIMIC-IV-ECG structured intervals + machine report text
    }
    found: dict[str, Path] = {}
    for p in sorted(raw_root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        lower = p.name.lower()
        stem: str | None = None
        if lower.endswith(".csv.gz"):
            stem = lower[:-7]
        elif lower.endswith(".csv"):
            stem = lower[:-4]
        if stem is None:
            continue

        key: str | None = None
        if stem in exact_known:
            key = stem
        elif "cxr" in stem and stem.endswith("metadata"):
            key = "cxr_metadata"

        if key is not None and (key not in found or lower.endswith(".csv.gz")):
            found[key] = p
    return found


def open_csv_rows(path: Path) -> Iterator[dict[str, str]]:
    fh: TextIO
    if path.name.lower().endswith(".gz"):
        fh = gzip.open(path, mode="rt", encoding="utf-8", errors="replace", newline="")
    else:
        fh = open(path, mode="r", encoding="utf-8", errors="replace", newline="")
    try:
        yield from csv.DictReader(fh)
    finally:
        fh.close()


def normalize_mimic_ts(raw_ts: str | None) -> str | None:
    if not raw_ts:
        return None
    s = raw_ts.strip()
    if not s:
        return None
    s = s.replace(" ", "T", 1)
    try:
        dt = parse_iso_timestamp(s)
    except ValueError:
        return None
    if (dt.hour, dt.minute, dt.second) == (0, 0, 0) and "T" not in s:
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def normalize_cxr_study_dt(study_date: str | None, study_time: str | None) -> str | None:
    if not study_date:
        return None
    d = re.sub(r"[^0-9]", "", study_date.strip())
    if len(d) < 8:
        return None
    iso_d = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    try:
        parse_iso_timestamp(iso_d)
    except ValueError:
        return None

    if study_time:
        t_digits = re.sub(r"[^0-9]", "", study_time.strip().split(".")[0])
        if t_digits:
            t_padded = t_digits.zfill(6)[:6]
            hh, mm, ss = int(t_padded[:2]), int(t_padded[2:4]), int(t_padded[4:6])
            if hh < 24 and mm < 60 and ss < 60 and (hh, mm) != (0, 0):
                return f"{iso_d}T{hh:02d}:{mm:02d}:{ss:02d}"
    return iso_d


def is_modality_complete(mod_dir: Path, ext: str) -> bool:
    if not mod_dir.is_dir():
        return False
    files = list(mod_dir.glob(f"*{ext}"))
    return bool(files) and all(TEMPORAL_PREFIX_RE.match(f.name) for f in files)


def load_item_labels(tables: dict[str, Path]) -> dict[str, str]:
    labels: dict[str, str] = {f"ecg:{col}": desc for col, desc, _ in ECG_NUMERIC_COLS}
    if "d_labitems" in tables:
        for row in open_csv_rows(tables["d_labitems"]):
            iid = (row.get("itemid") or "").strip()
            lbl = (row.get("label") or "").strip()
            if iid and lbl:
                labels[f"lab:{iid}"] = lbl
    if "d_items" in tables:
        for row in open_csv_rows(tables["d_items"]):
            iid = (row.get("itemid") or "").strip()
            lbl = (row.get("label") or "").strip()
            if iid and lbl:
                labels[f"icu:{iid}"] = lbl
    return labels


def select_cohort_and_metadata(
    tables: dict[str, Path],
    requested_mods: set[str],
    allowed_subjects: set[str] | None,
    max_subjects: int,
    overwrite: bool,
    dataset: str,
) -> dict[str, SubjectMeta]:
    cohort: dict[str, SubjectMeta] = {}
    mod_ext = {"ehr_tab": ".csv", "ehr_txt": ".json", "im": ".jpg"}
    mod_available = {
        "ehr_tab": any(t in tables for t in ("labevents", "chartevents", "machine_measurements")),
        "ehr_txt": any(t in tables for t in ("discharge", "radiology", "machine_measurements")),
        "im": "cxr_metadata" in tables,
    }
    active_check_mods = [m for m in requested_mods if mod_available.get(m, False)]

    def _needs_work(sid: str) -> bool:
        if overwrite or not active_check_mods:
            return True
        return any(
            not is_modality_complete(get_subject_dir(dataset, "2_preprocessed", sid, m), mod_ext[m])  # type: ignore[arg-type]
            for m in active_check_mods
        )

    if "patients" in tables:
        for row in open_csv_rows(tables["patients"]):
            sid = (row.get("subject_id") or "").strip()
            if not sid or (allowed_subjects is not None and sid not in allowed_subjects):
                continue
            if not _needs_work(sid):
                continue
            cohort[sid] = SubjectMeta(
                gender=(row.get("gender") or "U").strip() or "U",
                anchor_age=int(row["anchor_age"]) if (row.get("anchor_age") or "").strip().isdigit() else None,
                anchor_year=int(row["anchor_year"]) if (row.get("anchor_year") or "").strip().isdigit() else None,
                anchor_year_group=(row.get("anchor_year_group") or "").strip(),
                dod_iso=normalize_mimic_ts(row.get("dod")),
            )
            if len(cohort) >= max_subjects:
                break
    else:
        for fallback_tbl in ("admissions", "cxr_metadata", "machine_measurements", "discharge", "radiology"):
            if fallback_tbl not in tables or len(cohort) >= max_subjects:
                continue
            for row in open_csv_rows(tables[fallback_tbl]):
                sid = (row.get("subject_id") or "").strip()
                if not sid or sid in cohort or (allowed_subjects is not None and sid not in allowed_subjects):
                    continue
                if not _needs_work(sid):
                    continue
                cohort[sid] = SubjectMeta()
                if len(cohort) >= max_subjects:
                    break

    if "admissions" in tables and cohort:
        for row in open_csv_rows(tables["admissions"]):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort:
                continue
            meta = cohort[sid]
            meta.observe_time(normalize_mimic_ts(row.get("admittime")))
            death_iso = normalize_mimic_ts(row.get("deathtime"))
            if death_iso and (
                meta.deathtime_iso is None
                or parse_iso_timestamp(death_iso) < parse_iso_timestamp(meta.deathtime_iso)
            ):
                meta.deathtime_iso = death_iso

    return cohort


def extract_notes_for_cohort(
    tables: dict[str, Path],
    cohort: dict[str, SubjectMeta],
) -> dict[str, list[dict[str, str]]]:
    notes_by_sid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for note_table in ("discharge", "radiology"):
        if note_table not in tables:
            continue
        print(f"[TXT] Streaming {tables[note_table].name} for {len(cohort)} subject(s)...")
        for row in open_csv_rows(tables[note_table]):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort:
                continue
            text = (row.get("text") or "").strip()
            ts_iso = normalize_mimic_ts(row.get("charttime")) or normalize_mimic_ts(row.get("storetime"))
            if not text or not ts_iso:
                continue
            cohort[sid].observe_time(ts_iso)
            cohort[sid].modalities.add("ehr_txt")
            note_id = (row.get("note_id") or f"{note_table}_{len(notes_by_sid[sid]) + 1}").strip()
            notes_by_sid[sid].append(
                {
                    "note_id": note_id,
                    "subject_id": sid,
                    "hadm_id": (row.get("hadm_id") or "").strip(),
                    "note_category": note_table,
                    "note_type": (row.get("note_type") or note_table).strip(),
                    "note_seq": (row.get("note_seq") or "0").strip(),
                    "charttime_iso": ts_iso,
                    "text": text,
                }
            )
    return notes_by_sid


def extract_tabular_events_for_cohort(
    tables: dict[str, Path],
    cohort: dict[str, SubjectMeta],
    max_events_per_table: int | None = None,
) -> tuple[
    dict[str, dict[str, list[tuple[str, str, float, str, str]]]],
    Counter[str],
    dict[str, RunningMoments],
]:
    events_by_sid: dict[str, dict[str, list[tuple[str, str, float, str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    item_freq: Counter[str] = Counter()
    item_moments: dict[str, RunningMoments] = defaultdict(RunningMoments)

    for tbl_name, prefix in (("labevents", "lab"), ("chartevents", "icu")):
        if tbl_name not in tables:
            continue
        print(f"[TAB] Streaming {tables[tbl_name].name} for {len(cohort)} subject(s)...")
        kept = 0
        for row in open_csv_rows(tables[tbl_name]):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort:
                continue
            raw_val = (row.get("valuenum") or "").strip()
            if not raw_val:
                continue
            try:
                val = float(raw_val)
            except ValueError:
                continue
            if not math.isfinite(val):
                continue

            ts_iso = normalize_mimic_ts(row.get("charttime"))
            iid = (row.get("itemid") or "").strip()
            if not ts_iso or not iid:
                continue

            feat_key = f"{prefix}:{iid}"
            hadm_id = (row.get("hadm_id") or "").strip()
            enc_key = f"hadm-{hadm_id}" if hadm_id else f"outpt-{ts_iso[:10]}"
            uom = (row.get("valueuom") or "").strip()
            flag = (row.get("flag") or row.get("warning") or "").strip()

            cohort[sid].observe_time(ts_iso)
            cohort[sid].modalities.add("ehr_tab")
            events_by_sid[sid][enc_key].append((ts_iso, feat_key, val, uom, flag))

            item_freq[feat_key] += 1
            item_moments[feat_key].update(val)
            kept += 1
            if max_events_per_table is not None and kept >= max_events_per_table:
                break

    return events_by_sid, item_freq, item_moments


def fold_ecg_machine_measurements(
    tables: dict[str, Path],
    cohort: dict[str, SubjectMeta],
    want_txt: bool,
    want_tab: bool,
    notes_by_sid: dict[str, list[dict[str, str]]],
    events_by_sid: dict[str, dict[str, list[tuple[str, str, float, str, str]]]],
    item_freq: Counter[str],
    item_moments: dict[str, RunningMoments],
) -> None:
    """
    Fold MIMIC-IV-ECG `machine_measurements.csv` into existing modalities:
      - report_0..report_17 -> `ehr_txt` (note_category='ecg')
      - RR/P/QRS/T intervals & axes -> `ehr_tab` (`ecg:<col>`)
    """
    if "machine_measurements" not in tables or not (want_txt or want_tab):
        return

    mm_path = tables["machine_measurements"]
    print(f"[ECG->TXT/TAB] Streaming {mm_path.name} into ehr_txt / ehr_tab...")
    report_cols = [f"report_{i}" for i in range(18)]

    for row in open_csv_rows(mm_path):
        sid = (row.get("subject_id") or "").strip()
        if sid not in cohort:
            continue
        ts_iso = normalize_mimic_ts(row.get("ecg_time"))
        study_id = (row.get("study_id") or "").strip()
        if not ts_iso or not study_id:
            continue

        if want_txt:
            phrases = [
                (row.get(c) or "").strip()
                for c in report_cols
                if (row.get(c) or "").strip()
            ]
            if phrases:
                cohort[sid].observe_time(ts_iso)
                cohort[sid].modalities.add("ehr_txt")
                notes_by_sid[sid].append(
                    {
                        "note_id": f"ecg-{study_id}",
                        "subject_id": sid,
                        "hadm_id": "",
                        "note_category": "ecg",
                        "note_type": "ECG Machine Report",
                        "note_seq": "0",
                        "charttime_iso": ts_iso,
                        "text": "; ".join(phrases),
                    }
                )

        if want_tab:
            enc_key = f"outpt-{ts_iso[:10]}"
            for col_name, _, uom in ECG_NUMERIC_COLS:
                raw_v = (row.get(col_name) or "").strip()
                if not raw_v:
                    continue
                try:
                    val = float(raw_v)
                except ValueError:
                    continue
                if not math.isfinite(val) or abs(val) >= ECG_SENTINEL_ABS_MAX:
                    continue
                feat_key = f"ecg:{col_name}"
                cohort[sid].observe_time(ts_iso)
                cohort[sid].modalities.add("ehr_tab")
                events_by_sid[sid][enc_key].append((ts_iso, feat_key, val, uom, ""))
                item_freq[feat_key] += 1
                item_moments[feat_key].update(val)


def extract_cxr_for_cohort(
    tables: dict[str, Path],
    raw_root: Path,
    cohort: dict[str, SubjectMeta],
) -> dict[str, list[dict[str, Any]]]:
    """Resolve MIMIC-CXR-JPG radiographs into `im`."""
    cxr_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if "cxr_metadata" not in tables:
        return cxr_by_sid

    meta_csv = tables["cxr_metadata"]
    cxr_base = meta_csv.parent
    print(f"[CXR->IM] Streaming {meta_csv.name} for {len(cohort)} subject(s)...")

    for row in open_csv_rows(meta_csv):
        sid = (row.get("subject_id") or "").strip()
        if sid not in cohort:
            continue
        study_id = (row.get("study_id") or "").strip()
        dicom_id = (row.get("dicom_id") or "").strip()
        ts_iso = normalize_cxr_study_dt(row.get("StudyDate"), row.get("StudyTime"))
        if not study_id or not dicom_id or not ts_iso:
            continue

        rel_jpg = Path("files") / f"p{sid[:2]}" / f"p{sid}" / f"s{study_id}" / f"{dicom_id}.jpg"
        jpg_path = cxr_base / rel_jpg
        if not jpg_path.is_file():
            alt = raw_root / rel_jpg
            if alt.is_file():
                jpg_path = alt
            else:
                continue

        view = (row.get("ViewPosition") or "UNK").strip().upper() or "UNK"
        cohort[sid].observe_time(ts_iso)
        cohort[sid].modalities.add("im")
        cxr_by_sid[sid].append(
            {
                "subject_id": sid,
                "study_id": study_id,
                "dicom_id": dicom_id,
                "view_position": view,
                "acq_date_iso": ts_iso,
                "src_jpg": jpg_path,
            }
        )
    return cxr_by_sid


def write_feature_spec(
    tier2_root: Path,
    top_k_items: int,
    item_freq: Counter[str],
    item_moments: dict[str, RunningMoments],
    item_labels: dict[str, str],
) -> Path:
    selected = [k for k, _ in item_freq.most_common(top_k_items)]
    features = [
        {
            "index": idx,
            "feature_key": feat_key,
            "label": item_labels.get(feat_key, feat_key),
            "count": item_moments[feat_key].count,
            "mean": round(item_moments[feat_key].mean, 6),
            "std": round(item_moments[feat_key].std, 6),
        }
        for idx, feat_key in enumerate(selected)
    ]
    spec_path = tier2_root / "ehr_tab_feature_spec.json"
    tmp_path = tier2_root / ".tmp_ehr_tab_feature_spec.json"
    tmp_path.write_text(
        json.dumps({"dataset": DATASET_NAME, "num_features": len(features), "features": features}, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(spec_path)
    return spec_path


def persist_subject_tier2(
    dataset: str,
    sid: str,
    meta: SubjectMeta,
    notes: list[dict[str, str]],
    encounters: dict[str, list[tuple[str, str, float, str, str]]],
    cxr_records: list[dict[str, Any]],
    min_free_gb: float,
) -> dict[str, int]:
    counts = {"ehr_txt": 0, "ehr_tab": 0, "im": 0}
    existing_tl = read_subject_timeline(dataset, "2_preprocessed", sid) or {}
    candidates = [s for s in (meta.earliest_iso, existing_tl.get("t0_iso")) if isinstance(s, str) and s]
    if not candidates:
        return counts

    best_t0 = min(candidates, key=lambda s: parse_iso_timestamp(s))
    t0_iso = rebase_subject_t0_if_earlier(dataset, "2_preprocessed", sid, best_t0)

    if notes:
        txt_dir = get_subject_dir(dataset, "2_preprocessed", sid, "ehr_txt")
        ensure_free_space(txt_dir.parent, extra_bytes=16 * (1024**2), min_free_gb=min_free_gb)
        with atomic_subject_dir(txt_dir) as staging_txt:
            used_txt: set[str] = set()
            for idx, note in enumerate(sorted(notes, key=lambda d: (d["charttime_iso"], d["note_id"])), start=1):
                acq_iso = note["charttime_iso"]
                clean_id = re.sub(r"[^A-Za-z0-9_-]+", "-", note["note_id"]).strip("-")
                desc = f"{note['note_category']}_{clean_id}"
                fname = format_temporal_filename(acq_iso, t0_iso, desc, ".json", include_time_hm=("T" in acq_iso))
                if fname in used_txt:
                    fname = format_temporal_filename(
                        acq_iso, t0_iso, f"{desc}_{idx:02d}", ".json", include_time_hm=("T" in acq_iso)
                    )
                used_txt.add(fname)
                record = {**note, "t0_iso": t0_iso, "days_from_t0": round(compute_days_from_t0(acq_iso, t0_iso), 6)}
                (staging_txt / fname).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                counts["ehr_txt"] += 1

    if encounters:
        tab_dir = get_subject_dir(dataset, "2_preprocessed", sid, "ehr_tab")
        ensure_free_space(tab_dir.parent, extra_bytes=32 * (1024**2), min_free_gb=min_free_gb)
        with atomic_subject_dir(tab_dir) as staging_tab:
            used_tab: set[str] = set()
            for enc_idx, (enc_key, rows) in enumerate(sorted(encounters.items()), start=1):
                if not rows:
                    continue
                rows_sorted = sorted(rows, key=lambda r: (r[0], r[1]))
                start_iso = rows_sorted[0][0]
                desc = f"{enc_key}_events"
                fname = format_temporal_filename(start_iso, t0_iso, desc, ".csv", include_time_hm=("T" in start_iso))
                if fname in used_tab:
                    fname = format_temporal_filename(
                        start_iso, t0_iso, f"{desc}_{enc_idx:02d}", ".csv", include_time_hm=("T" in start_iso)
                    )
                used_tab.add(fname)
                with open(staging_tab / fname, "w", newline="", encoding="utf-8") as f_csv:
                    writer = csv.writer(f_csv)
                    writer.writerow(["charttime_iso", "days_from_t0", "feature_key", "valuenum", "valueuom", "flag"])
                    for ts_iso, feat_key, val, uom, flag in rows_sorted:
                        d_rel = round(compute_days_from_t0(ts_iso, t0_iso), 6)
                        writer.writerow([ts_iso, f"{d_rel:.6f}", feat_key, f"{val:.6g}", uom, flag])
                counts["ehr_tab"] += 1

    if cxr_records:
        im_dir = get_subject_dir(dataset, "2_preprocessed", sid, "im")
        ensure_free_space(im_dir.parent, extra_bytes=64 * (1024**2), min_free_gb=min_free_gb)
        with atomic_subject_dir(im_dir) as staging_im:
            used_im: set[str] = set()
            for idx, cxr in enumerate(sorted(cxr_records, key=lambda d: (d["acq_date_iso"], d["dicom_id"])), start=1):
                acq_iso = str(cxr["acq_date_iso"])
                desc = f"cxr-{cxr['view_position']}-{cxr['dicom_id'][:12]}"
                fname = format_temporal_filename(acq_iso, t0_iso, desc, ".jpg", include_time_hm=("T" in acq_iso))
                if fname in used_im:
                    fname = format_temporal_filename(
                        acq_iso, t0_iso, f"{desc}_{idx:02d}", ".jpg", include_time_hm=("T" in acq_iso)
                    )
                used_im.add(fname)
                shutil.copy2(cxr["src_jpg"], staging_im / fname)
                sidecar = {
                    "subject_id": sid,
                    "study_id": cxr["study_id"],
                    "dicom_id": cxr["dicom_id"],
                    "view_position": cxr["view_position"],
                    "modality_subtype": "CXR",
                    "mulbio_acq_date_iso": acq_iso,
                    "mulbio_t0_iso": t0_iso,
                    "mulbio_days_from_t0": round(compute_days_from_t0(acq_iso, t0_iso), 6),
                }
                (staging_im / (Path(fname).stem + ".json")).write_text(
                    json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
                )
                counts["im"] += 1

    if sum(counts.values()) == 0:
        return counts

    death_iso = meta.deathtime_iso or meta.dod_iso
    censoring: dict[str, object] = dict(existing_tl.get("censoring", {}))
    if death_iso is not None or "deceased" not in censoring:
        censoring["deceased"] = death_iso is not None
    if death_iso is not None:
        censoring["death_days_from_t0"] = round(compute_days_from_t0(death_iso, t0_iso), 6)

    prev_cov = existing_tl.get("static_covariates", {})
    static_cov = {
        **prev_cov,
        "gender": meta.gender if meta.gender != "U" else prev_cov.get("gender", "U"),
        "anchor_age": meta.anchor_age if meta.anchor_age is not None else prev_cov.get("anchor_age"),
        "anchor_year_group": meta.anchor_year_group or prev_cov.get("anchor_year_group", ""),
    }
    written_mods = {m for m, c in counts.items() if c > 0}
    all_mods = sorted(set(existing_tl.get("modalities_present", [])) | written_mods)

    write_subject_timeline(
        dataset=dataset,
        tier="2_preprocessed",
        subject_id=sid,
        t0_iso=t0_iso,
        t0_source="earliest_mimic_clinical_event",
        date_shift_note=(
            "Shared MIMIC-IV / Note / CXR-JPG / ECG per-subject shifted years; "
            "cross-modal intra-subject days_from_t0 intervals are exact."
        ),
        static_covariates=static_cov,
        censoring=censoring,
        modalities_present=all_mods,
    )
    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MIMIC-IV Step 2 (1_raw -> 2_preprocessed/<sid>/{ehr_txt,ehr_tab,im})."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--modalities", nargs="+", choices=MIMIC_MODALITIES, default=list(MIMIC_MODALITIES))
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=200)
    parser.add_argument("--top-k-items", type=int, default=128)
    parser.add_argument("--max-events-per-table", type=int, default=None)
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source = args.source.resolve()
    if not source.is_dir():
        sys.exit(f"Error: MIMIC raw source directory does not exist: {source}")

    tables = discover_mimic_tables(source)
    if not tables:
        sys.exit(f"Error: No MIMIC CSV/CSV.GZ tables found under {source}.")

    print(f"[DISCOVER] Found {len(tables)} MIMIC table(s): {', '.join(sorted(tables))}")
    requested_mods = set(args.modalities)
    allowed = {str(s) for s in args.subjects} if args.subjects else None

    cohort = select_cohort_and_metadata(
        tables=tables,
        requested_mods=requested_mods,
        allowed_subjects=allowed,
        max_subjects=args.max_subjects,
        overwrite=args.overwrite,
        dataset=args.dataset,
    )
    if not cohort:
        print("[SUMMARY] 0 eligible new MIMIC subjects to preprocess (use --overwrite to rebuild).")
        return 0

    if args.dry_run:
        out_root = get_tier_dir(args.dataset, "2_preprocessed")
        sample_sids = list(cohort.keys())[:5]
        print(
            f"[DRY-RUN] Selected {len(cohort)} MIMIC subject(s) (e.g. {sample_sids}) -> "
            f"{out_root}/<subject_id>/{{{','.join(sorted(requested_mods))}}}/"
        )
        return 0

    try:
        want_txt = "ehr_txt" in requested_mods
        want_tab = "ehr_tab" in requested_mods
        want_im = "im" in requested_mods

        notes_by_sid = extract_notes_for_cohort(tables, cohort) if want_txt else defaultdict(list)
        if want_tab:
            events_by_sid, item_freq, item_moments = extract_tabular_events_for_cohort(
                tables, cohort, max_events_per_table=args.max_events_per_table
            )
        else:
            events_by_sid, item_freq, item_moments = defaultdict(lambda: defaultdict(list)), Counter(), defaultdict(RunningMoments)

        fold_ecg_machine_measurements(
            tables=tables,
            cohort=cohort,
            want_txt=want_txt,
            want_tab=want_tab,
            notes_by_sid=notes_by_sid,
            events_by_sid=events_by_sid,
            item_freq=item_freq,
            item_moments=item_moments,
        )
        cxr_by_sid = extract_cxr_for_cohort(tables, source, cohort) if want_im else {}

        tier2_root = get_tier_dir(args.dataset, "2_preprocessed")
        if item_freq:
            labels = load_item_labels(tables)
            spec_path = write_feature_spec(tier2_root, args.top_k_items, item_freq, item_moments, labels)
            print(f"[SPEC] Wrote {len(item_freq.most_common(args.top_k_items))}-feature spec to {spec_path}")

        totals = Counter[str]()
        written_subjects = 0
        for sid, meta in sorted(cohort.items()):
            c_map = persist_subject_tier2(
                dataset=args.dataset,
                sid=sid,
                meta=meta,
                notes=notes_by_sid.get(sid, []),
                encounters=events_by_sid.get(sid, {}),
                cxr_records=cxr_by_sid.get(sid, []),
                min_free_gb=args.min_free_gb,
            )
            if sum(c_map.values()) > 0:
                written_subjects += 1
                totals.update(c_map)

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    print(
        f"\n[SUMMARY] Preprocessed {written_subjects} MIMIC subject(s): "
        f"ehr_txt={totals['ehr_txt']}, ehr_tab={totals['ehr_tab']}, im(CXR)={totals['im']}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())