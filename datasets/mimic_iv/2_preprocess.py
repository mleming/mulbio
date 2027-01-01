#!/usr/bin/env python3
"""
datasets/mimic_iv/2_preprocess.py

Step 2 (1_raw -> 2_preprocessed):
Memory-bounded, single-pass external-spill preprocessor for full MIMIC-IV
(~365k subjects, 400M+ lab/ICU rows), MIMIC-IV-Note, MIMIC-CXR-JPG, and
MIMIC-IV-ECG (`machine_measurements.csv`).

Outputs:
  - `2_preprocessed/<sid>/ehr_txt/*.json`
  - `2_preprocessed/<sid>/ehr_tab/*.csv`
  - `2_preprocessed/<sid>/im/chest/*.jpg` (+ `.json` sidecars with view & CheXpert labels)
  - `2_preprocessed/<sid>/subject_timeline.json`

Run from repo root:
    python3 datasets/mimic_iv/2_preprocess.py --max-subjects 50 --require-cxr --dry-run
    python3 datasets/mimic_iv/2_preprocess.py --max-subjects 0
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import resource
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from mulbio.data.ehr_tab_vocab import normalize_icd_to_icd10_cat3

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if __package__ in (None, ""):
    for p_entry in (SRC_DIR, REPO_ROOT):
        if p_entry.is_dir() and str(p_entry) not in sys.path:
            sys.path.insert(0, str(p_entry))

from mulbio.data.utils import (  # noqa: E402
    TEMPORAL_PREFIX_RE,
    DiskSpaceError,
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
CXR_BODY_PART = "chest"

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

MOD_BIT_TXT = 1
MOD_BIT_TAB = 2
MOD_BIT_IM = 4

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
ECG_SENTINEL_ABS_MAX = 25000.0

_DECOMPRESS_BIN: str | None = shutil.which("pigz") or shutil.which("gzip")


def current_rss_mb() -> float:
    """Return current resident set size (RSS) in MiB on Linux/macOS."""
    try:
        status = Path("/proc/self/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru / 1024.0)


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


@dataclass(slots=True)
class SubjectMeta:
    """Compact slots dataclass (~96 bytes/subject -> ~35 MB for 365k subjects)."""

    gender: str = "U"
    anchor_age: int | None = None
    anchor_year: int | None = None
    anchor_year_group: str = ""
    dod_iso: str | None = None
    deathtime_iso: str | None = None
    earliest_iso: str | None = None
    latest_iso: str | None = None
    mod_mask: int = 0

    def observe_time(self, iso_str: str | None) -> None:
        if not iso_str:
            return
        if self.earliest_iso is None or iso_str < self.earliest_iso:
            self.earliest_iso = iso_str
        # The last time we saw this subject is the end of their follow-up. Without
        # it, a survivor has no censoring time at all and survival code has to fall
        # back to their last tensorized event, which understates follow-up.
        if self.latest_iso is None or iso_str > self.latest_iso:
            self.latest_iso = iso_str

    def modalities_set(self) -> set[str]:
        out: set[str] = set()
        if self.mod_mask & MOD_BIT_TXT:
            out.add("ehr_txt")
        if self.mod_mask & MOD_BIT_TAB:
            out.add("ehr_tab")
        if self.mod_mask & MOD_BIT_IM:
            out.add("im")
        return out


class HashBucketSpiller:
    """Manages `num_buckets` buffered disk-spill partitions for `ehr_tab`, `ehr_txt`, and `im`."""

    def __init__(self, spill_dir: Path, num_buckets: int = 256) -> None:
        self.spill_dir = spill_dir
        self.num_buckets = num_buckets
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir)
        self.spill_dir.mkdir(parents=True, exist_ok=True)

        self._tab_handles: dict[int, TextIO] = {}
        self._txt_handles: dict[int, TextIO] = {}
        self._im_handles: dict[int, TextIO] = {}

    def bucket_for(self, sid: str) -> int:
        h = hashlib.md5(
            sid.encode("ascii", errors="ignore"), usedforsecurity=False
        ).digest()
        return ((h[0] << 8) | h[1]) % self.num_buckets

    def tab_path(self, b_idx: int) -> Path:
        return self.spill_dir / f"tab_{b_idx:03d}.tsv"

    def txt_path(self, b_idx: int) -> Path:
        return self.spill_dir / f"txt_{b_idx:03d}.jsonl"

    def im_path(self, b_idx: int) -> Path:
        return self.spill_dir / f"im_{b_idx:03d}.jsonl"

    def write_tab(
        self,
        sid: str,
        enc_key: str,
        ts_iso: str,
        feat_key: str,
        val: float,
        uom: str,
        flag: str,
    ) -> None:
        b = self.bucket_for(sid)
        fh = self._tab_handles.get(b)
        if fh is None:
            fh = open(self.tab_path(b), "a", encoding="utf-8", buffering=256 * 1024)
            self._tab_handles[b] = fh
        clean_uom = uom.replace("\t", " ").replace("\n", " ")
        clean_flag = flag.replace("\t", " ").replace("\n", " ")
        fh.write(
            f"{sid}\t{enc_key}\t{ts_iso}\t{feat_key}\t{val:.6g}\t{clean_uom}\t{clean_flag}\n"
        )

    def write_txt(self, sid: str, record: dict[str, str]) -> None:
        b = self.bucket_for(sid)
        fh = self._txt_handles.get(b)
        if fh is None:
            fh = open(self.txt_path(b), "a", encoding="utf-8", buffering=256 * 1024)
            self._txt_handles[b] = fh
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def write_im(self, sid: str, record: dict[str, Any]) -> None:
        b = self.bucket_for(sid)
        fh = self._im_handles.get(b)
        if fh is None:
            fh = open(self.im_path(b), "a", encoding="utf-8", buffering=128 * 1024)
            self._im_handles[b] = fh
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close_all(self) -> None:
        for mapping in (self._tab_handles, self._txt_handles, self._im_handles):
            for fh in mapping.values():
                try:
                    fh.flush()
                    fh.close()
                except OSError:
                    pass
            mapping.clear()

    def cleanup_dir(self) -> None:
        self.close_all()
        if self.spill_dir.exists():
            shutil.rmtree(self.spill_dir, ignore_errors=True)


def discover_mimic_tables(raw_root: Path) -> dict[str, Path]:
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
        "machine_measurements",
        # Extended MIMIC-IV v3.1 clinical tables (hosp/ + icu/)
        "diagnoses_icd",
        "omr",
        "emar",
        "prescriptions",
        "procedures_icd",
        "hcpcsevents",
        "microbiologyevents",
        "drgcodes",
        "services",
        "transfers",
        "inputevents",
        "outputevents",
        "procedureevents",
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
        elif "cxr" in stem and stem.endswith("chexpert"):
            key = "cxr_chexpert"

        if key is not None and (key not in found or lower.endswith(".csv.gz")):
            found[key] = p
    return found


def open_csv_reader(path: Path) -> Iterator[tuple[list[str], Iterator[list[str]]]]:
    is_gz = path.name.lower().endswith(".gz")
    proc: subprocess.Popen[str] | None = None
    fh: TextIO | None = None

    try:
        if is_gz and _DECOMPRESS_BIN is not None:
            proc = subprocess.Popen(
                [_DECOMPRESS_BIN, "-dc", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1024 * 1024,
            )
            assert proc.stdout is not None
            reader = csv.reader(proc.stdout)
        elif is_gz:
            fh = gzip.open(
                path, mode="rt", encoding="utf-8", errors="replace", newline=""
            )
            reader = csv.reader(fh)
        else:
            fh = open(path, encoding="utf-8", errors="replace", newline="")
            reader = csv.reader(fh)

        header = next(reader, [])
        yield header, reader
    finally:
        if fh is not None:
            fh.close()
        if proc is not None:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


def open_csv_dicts(path: Path) -> Iterator[dict[str, str]]:
    for header, rows in open_csv_reader(path):
        if not header:
            return
        n_cols = len(header)
        for r in rows:
            if len(r) == n_cols:
                yield dict(zip(header, r, strict=False))
            else:
                yield {header[i]: (r[i] if i < len(r) else "") for i in range(n_cols)}


_FAST_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?$")


def normalize_mimic_ts(raw_ts: str | None) -> str | None:
    if not raw_ts:
        return None
    s = raw_ts.strip()
    if not s:
        return None
    if len(s) == 19 and s[10] == " " and _FAST_TS_RE.match(s):
        if s[11:] == "00:00:00":
            return f"{s[:10]}T00:00:00"
        return f"{s[:10]}T{s[11:]}"
    if len(s) == 10 and _FAST_TS_RE.match(s):
        return s

    s = s.replace(" ", "T", 1)
    try:
        dt = parse_iso_timestamp(s)
    except ValueError:
        return None
    if (dt.hour, dt.minute, dt.second) == (0, 0, 0) and "T" not in s:
        return dt.strftime("%Y-%m-%d")
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def normalize_cxr_study_dt(
    study_date: str | None, study_time: str | None
) -> str | None:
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


def resolve_cxr_jpg_path(
    cxr_base: Path, raw_root: Path, sid: str, study_id: str, dicom_id: str
) -> Path | None:
    rel_jpg = (
        Path("files") / f"p{sid[:2]}" / f"p{sid}" / f"s{study_id}" / f"{dicom_id}.jpg"
    )
    for base in (cxr_base, raw_root, raw_root / "mimic_cxr_jpg"):
        cand = base / rel_jpg
        if cand.is_file():
            return cand
    return None


def discover_downloaded_cxr_subjects(
    tables: dict[str, Path], raw_root: Path
) -> set[str]:
    """Return subject IDs that have at least one downloaded MIMIC-CXR-JPG `.jpg` file on disk."""
    if "cxr_metadata" not in tables:
        return set()
    meta_csv = tables["cxr_metadata"]
    cxr_base = meta_csv.parent
    available: set[str] = set()
    for row in open_csv_dicts(meta_csv):
        sid = (row.get("subject_id") or "").strip()
        if not sid or sid in available:
            continue
        study_id = (row.get("study_id") or "").strip()
        dicom_id = (row.get("dicom_id") or "").strip()
        if (
            study_id
            and dicom_id
            and resolve_cxr_jpg_path(cxr_base, raw_root, sid, study_id, dicom_id)
            is not None
        ):
            available.add(sid)
    return available


def is_modality_complete(subj_dir: Path, mod: str, ext: str) -> bool:
    mod_dir = (subj_dir / "im" / CXR_BODY_PART) if mod == "im" else (subj_dir / mod)
    if not mod_dir.is_dir():
        return False
    files = list(mod_dir.glob(f"*{ext}"))
    return bool(files) and all(TEMPORAL_PREFIX_RE.match(f.name) for f in files)


def load_item_labels(tables: dict[str, Path]) -> dict[str, str]:
    labels: dict[str, str] = {f"ecg:{col}": desc for col, desc, _ in ECG_NUMERIC_COLS}
    if "d_labitems" in tables:
        for row in open_csv_dicts(tables["d_labitems"]):
            iid = (row.get("itemid") or "").strip()
            lbl = (row.get("label") or "").strip()
            if iid and lbl:
                labels[f"lab:{iid}"] = lbl
    if "d_items" in tables:
        for row in open_csv_dicts(tables["d_items"]):
            iid = (row.get("itemid") or "").strip()
            lbl = (row.get("label") or "").strip()
            if iid and lbl:
                labels[f"icu:{iid}"] = lbl
    return labels


def select_cohort_and_metadata(
    tables: dict[str, Path],
    raw_root: Path,
    requested_mods: set[str],
    allowed_subjects: set[str] | None,
    max_subjects: int | None,
    require_cxr: bool,
    overwrite: bool,
    dataset: str,
) -> dict[str, SubjectMeta]:
    cohort: dict[str, SubjectMeta] = {}
    mod_ext = {"ehr_tab": ".csv", "ehr_txt": ".json", "im": ".jpg"}
    mod_available = {
        "ehr_tab": any(
            t in tables for t in ("labevents", "chartevents", "machine_measurements")
        ),
        "ehr_txt": any(
            t in tables for t in ("discharge", "radiology", "machine_measurements")
        ),
        "im": "cxr_metadata" in tables,
    }
    active_check_mods = [m for m in requested_mods if mod_available.get(m, False)]
    tier2_root = get_tier_dir(dataset, "2_preprocessed")
    has_existing_tier2 = tier2_root.is_dir() and any(
        p.is_dir() and not p.name.startswith(".") for p in tier2_root.iterdir()
    )

    # When running CXR-only (`--modalities im`) or `--require-cxr`, restrict candidate subjects
    # to those with downloaded CXR JPEGs on disk so `--max-subjects N` doesn't pick CXR-empty rows.
    if require_cxr or requested_mods == {"im"}:
        cxr_on_disk = discover_downloaded_cxr_subjects(tables, raw_root)
        print(
            f"[COHORT] Discovered {len(cxr_on_disk):,} subject(s) with downloaded CXR JPEGs on disk."
        )
        allowed_subjects = (
            (allowed_subjects & cxr_on_disk)
            if allowed_subjects is not None
            else cxr_on_disk
        )

    def _needs_work(sid: str) -> bool:
        if overwrite or not active_check_mods or not has_existing_tier2:
            return True
        subj_dir = tier2_root / sid
        if not subj_dir.is_dir():
            return True
        return any(
            not is_modality_complete(subj_dir, m, mod_ext[m]) for m in active_check_mods
        )

    if "patients" in tables:
        print(
            f"[COHORT] Scanning {tables['patients'].name} (RSS={current_rss_mb():.0f} MB)..."
        )
        for row in open_csv_dicts(tables["patients"]):
            sid = (row.get("subject_id") or "").strip()
            if not sid or (
                allowed_subjects is not None and sid not in allowed_subjects
            ):
                continue
            if not _needs_work(sid):
                continue
            age_s = (row.get("anchor_age") or "").strip()
            yr_s = (row.get("anchor_year") or "").strip()
            cohort[sid] = SubjectMeta(
                gender=(row.get("gender") or "U").strip() or "U",
                anchor_age=int(age_s) if age_s.isdigit() else None,
                anchor_year=int(yr_s) if yr_s.isdigit() else None,
                anchor_year_group=(row.get("anchor_year_group") or "").strip(),
                dod_iso=normalize_mimic_ts(row.get("dod")),
            )
            if max_subjects is not None and len(cohort) >= max_subjects:
                break
    else:
        for fallback_tbl in (
            "admissions",
            "cxr_metadata",
            "machine_measurements",
            "discharge",
            "radiology",
        ):
            if fallback_tbl not in tables:
                continue
            if max_subjects is not None and len(cohort) >= max_subjects:
                break
            for row in open_csv_dicts(tables[fallback_tbl]):
                sid = (row.get("subject_id") or "").strip()
                if (
                    not sid
                    or sid in cohort
                    or (allowed_subjects is not None and sid not in allowed_subjects)
                ):
                    continue
                if not _needs_work(sid):
                    continue
                cohort[sid] = SubjectMeta()
                if max_subjects is not None and len(cohort) >= max_subjects:
                    break

    if "admissions" in tables and cohort:
        print(
            f"[COHORT] Indexing admission/death anchors across {len(cohort):,} subject(s)..."
        )
        for header, rows in open_csv_reader(tables["admissions"]):
            col = {name: i for i, name in enumerate(header)}
            i_sid = col.get("subject_id", -1)
            i_adm = col.get("admittime", -1)
            i_dth = col.get("deathtime", -1)
            if i_sid < 0:
                break
            for r in rows:
                sid = r[i_sid].strip()
                meta = cohort.get(sid)
                if meta is None:
                    continue
                if i_adm >= 0 and i_adm < len(r):
                    meta.observe_time(normalize_mimic_ts(r[i_adm]))
                if i_dth >= 0 and i_dth < len(r) and r[i_dth]:
                    d_iso = normalize_mimic_ts(r[i_dth])
                    if d_iso and (
                        meta.deathtime_iso is None or d_iso < meta.deathtime_iso
                    ):
                        meta.deathtime_iso = d_iso

    print(
        f"[COHORT] Ready with {len(cohort):,} target subject(s) (RSS={current_rss_mb():.0f} MB)."
    )
    return cohort


def spill_notes_for_cohort(
    tables: dict[str, Path],
    cohort: dict[str, SubjectMeta],
    spiller: HashBucketSpiller,
    log_every_rows: int,
) -> int:
    total_spilled = 0
    for note_table in ("discharge", "radiology"):
        if note_table not in tables:
            continue
        path = tables[note_table]
        print(f"[TXT] Streaming {path.name} for {len(cohort):,} subject(s)...")
        t_start = time.monotonic()
        scanned = 0
        kept = 0
        for row in open_csv_dicts(path):
            scanned += 1
            if log_every_rows > 0 and scanned % log_every_rows == 0:
                dt_s = max(1e-3, time.monotonic() - t_start)
                print(
                    f"  [PROGRESS:{note_table}] scanned={scanned:,} rows | kept={kept:,} | "
                    f"rate={scanned / dt_s:,.0f} rows/s | elapsed={dt_s:.1f}s | RSS={current_rss_mb():.0f} MB"
                )
            sid = (row.get("subject_id") or "").strip()
            meta = cohort.get(sid)
            if meta is None:
                continue
            text = (row.get("text") or "").strip()
            ts_iso = normalize_mimic_ts(row.get("charttime")) or normalize_mimic_ts(
                row.get("storetime")
            )
            if not text or not ts_iso:
                continue

            meta.observe_time(ts_iso)
            meta.mod_mask |= MOD_BIT_TXT
            kept += 1
            note_id = (row.get("note_id") or f"{note_table}_{kept}").strip()
            spiller.write_txt(
                sid,
                {
                    "note_id": note_id,
                    "subject_id": sid,
                    "hadm_id": (row.get("hadm_id") or "").strip(),
                    "note_category": note_table,
                    "note_type": (row.get("note_type") or note_table).strip(),
                    "note_seq": (row.get("note_seq") or "0").strip(),
                    "charttime_iso": ts_iso,
                    "text": text,
                },
            )
        dt_s = max(1e-3, time.monotonic() - t_start)
        print(
            f"[TXT] Finished {path.name}: scanned={scanned:,}, spilled={kept:,} notes in {dt_s:.1f}s "
            f"(RSS={current_rss_mb():.0f} MB)."
        )
        total_spilled += kept
    return total_spilled


def spill_tabular_events_for_cohort(
    tables: dict[str, Path],
    cohort: dict[str, SubjectMeta],
    spiller: HashBucketSpiller,
    log_every_rows: int,
    max_events_per_table: int | None = None,
) -> tuple[Counter[str], dict[str, RunningMoments], int]:
    item_freq: Counter[str] = Counter()
    item_moments: dict[str, RunningMoments] = defaultdict(RunningMoments)
    total_spilled = 0

    decomp_label = Path(_DECOMPRESS_BIN).name if _DECOMPRESS_BIN else "python-gzip"

    for tbl_name, prefix in (("labevents", "lab"), ("chartevents", "icu")):
        if tbl_name not in tables:
            continue
        path = tables[tbl_name]
        print(
            f"[TAB] Streaming {path.name} ({decomp_label}) for {len(cohort):,} subject(s) "
            f"(heartbeat every {log_every_rows:,} rows)..."
        )
        t_start = time.monotonic()
        scanned = 0
        kept = 0

        for header, rows in open_csv_reader(path):
            col = {name: i for i, name in enumerate(header)}
            i_sid = col.get("subject_id", -1)
            i_hadm = col.get("hadm_id", -1)
            i_item = col.get("itemid", -1)
            i_time = col.get("charttime", -1)
            i_val = col.get("valuenum", -1)
            i_uom = col.get("valueuom", -1)
            i_flag = col.get("flag", col.get("warning", -1))

            if min(i_sid, i_item, i_time, i_val) < 0:
                print(
                    f"  [WARN] Skipping {path.name}: missing required columns in {header}",
                    file=sys.stderr,
                )
                break

            req_len = max(i_sid, i_item, i_time, i_val) + 1

            for r in rows:
                scanned += 1
                if log_every_rows > 0 and scanned % log_every_rows == 0:
                    dt_s = max(1e-3, time.monotonic() - t_start)
                    print(
                        f"  [PROGRESS:{tbl_name}] scanned={scanned:,} rows | kept={kept:,} | "
                        f"rate={scanned / dt_s:,.0f} rows/s | elapsed={dt_s / 60.0:.1f}m | "
                        f"RSS={current_rss_mb():.0f} MB"
                    )

                if len(r) < req_len:
                    continue
                raw_val = r[i_val]
                if not raw_val:
                    continue
                sid = r[i_sid]
                meta = cohort.get(sid)
                if meta is None:
                    continue

                try:
                    val = float(raw_val)
                except ValueError:
                    continue
                if not math.isfinite(val):
                    continue

                iid = r[i_item]
                ts_iso = normalize_mimic_ts(r[i_time])
                if not iid or not ts_iso:
                    continue

                feat_key = f"{prefix}:{iid}"
                hadm_id = r[i_hadm].strip() if (0 <= i_hadm < len(r)) else ""
                enc_key = f"hadm-{hadm_id}" if hadm_id else f"outpt-{ts_iso[:10]}"
                uom = r[i_uom].strip() if (0 <= i_uom < len(r)) else ""
                flag = r[i_flag].strip() if (0 <= i_flag < len(r)) else ""

                meta.observe_time(ts_iso)
                meta.mod_mask |= MOD_BIT_TAB
                spiller.write_tab(sid, enc_key, ts_iso, feat_key, val, uom, flag)

                item_freq[feat_key] += 1
                item_moments[feat_key].update(val)
                kept += 1
                if max_events_per_table is not None and kept >= max_events_per_table:
                    break

        dt_s = max(1e-3, time.monotonic() - t_start)
        print(
            f"[TAB] Finished {path.name}: scanned={scanned:,} rows, spilled={kept:,} numeric events "
            f"in {dt_s / 60.0:.1f}m ({scanned / dt_s:,.0f} rows/s, RSS={current_rss_mb():.0f} MB)."
        )
        total_spilled += kept

    return item_freq, item_moments, total_spilled


def spill_ecg_machine_measurements(
    tables: dict[str, Path],
    cohort: dict[str, SubjectMeta],
    want_txt: bool,
    want_tab: bool,
    spiller: HashBucketSpiller,
    item_freq: Counter[str],
    item_moments: dict[str, RunningMoments],
    log_every_rows: int,
) -> tuple[int, int]:
    if "machine_measurements" not in tables or not (want_txt or want_tab):
        return 0, 0

    mm_path = tables["machine_measurements"]
    print(f"[ECG->TXT/TAB] Streaming {mm_path.name} into ehr_txt / ehr_tab...")
    report_cols = [f"report_{i}" for i in range(18)]
    t_start = time.monotonic()
    scanned = 0
    txt_kept = 0
    tab_kept = 0

    for row in open_csv_dicts(mm_path):
        scanned += 1
        if log_every_rows > 0 and scanned % log_every_rows == 0:
            dt_s = max(1e-3, time.monotonic() - t_start)
            print(
                f"  [PROGRESS:ecg_mm] scanned={scanned:,} | txt={txt_kept:,} | tab={tab_kept:,} | "
                f"rate={scanned / dt_s:,.0f} rows/s | RSS={current_rss_mb():.0f} MB"
            )
        sid = (row.get("subject_id") or "").strip()
        meta = cohort.get(sid)
        if meta is None:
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
                meta.observe_time(ts_iso)
                meta.mod_mask |= MOD_BIT_TXT
                spiller.write_txt(
                    sid,
                    {
                        "note_id": f"ecg-{study_id}",
                        "subject_id": sid,
                        "hadm_id": "",
                        "note_category": "ecg",
                        "note_type": "ECG Machine Report",
                        "note_seq": "0",
                        "charttime_iso": ts_iso,
                        "text": "; ".join(phrases),
                    },
                )
                txt_kept += 1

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
                meta.observe_time(ts_iso)
                meta.mod_mask |= MOD_BIT_TAB
                spiller.write_tab(sid, enc_key, ts_iso, feat_key, val, uom, "")
                item_freq[feat_key] += 1
                item_moments[feat_key].update(val)
                tab_kept += 1

    print(
        f"[ECG->TXT/TAB] Finished {mm_path.name}: txt={txt_kept:,}, tab={tab_kept:,} "
        f"(RSS={current_rss_mb():.0f} MB)."
    )
    return txt_kept, tab_kept


def spill_diagnoses_icd_for_cohort(
    tables: dict[str, Path],
    cohort_sids: set[str],
    hadm_dischtime: dict[str, str],
    spiller: Any,
    *,
    log_every_rows: int = 5_000_000,
) -> int:
    """Stream `hosp/diagnoses_icd.csv.gz`, map ICD-9 -> ICD-10 3-char categories via `pyhealth.medcode`,
    and spill binary indicator events (`valuenum=1.0`) anchored at `dischtime` to avoid admission-time leakage."""
    diag_path = tables.get("diagnoses_icd")
    if diag_path is None or not diag_path.is_file():
        return 0

    spilled = 0
    seen_per_hadm: set[tuple[str, str, str]] = set()
    for row_i, row in enumerate(open_csv_dicts(diag_path), 1):
        sid = (row.get("subject_id") or "").strip()
        if sid not in cohort_sids:
            continue
        hadm_id = (row.get("hadm_id") or "").strip()
        disch_iso = normalize_mimic_ts(hadm_dischtime.get(hadm_id))
        if not disch_iso:
            continue
        icd_code = (row.get("icd_code") or "").strip()
        icd_ver = (row.get("icd_version") or "10").strip()
        for fkey in normalize_icd_to_icd10_cat3(icd_code, icd_ver):
            dedup_k = (sid, hadm_id, fkey)
            if dedup_k in seen_per_hadm:
                continue
            seen_per_hadm.add(dedup_k)
            spiller.write_tab(sid, hadm_id, disch_iso, fkey, 1.0, "", "")
            spilled += 1
        if log_every_rows and row_i % log_every_rows == 0:
            print(f"  [PROGRESS:diagnoses_icd] scanned={row_i:,} rows | spilled={spilled:,} icd10 cat3 events")
    print(f"[TAB] Finished diagnoses_icd.csv.gz: spilled={spilled:,} unique icd10:<cat3> discharge events.")
    return spilled


# ---------------------------------------------------------------------------
# Extended MIMIC-IV v3.1 tabular tokenizers (OMR, meds, procedures, micro,
# admin/routing, ICU inputs/outputs/procedures, and diagnoses_icd)
# ---------------------------------------------------------------------------

def _norm_token_slug(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:max_len]


def _try_float(val: str | None, default: float = 1.0) -> float:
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


def spill_omr_for_cohort(
    tables: dict[str, Path],
    cohort_sids: set[str],
    spiller: Any,
    feature_stats: dict[str, Any] | None = None,
) -> int:
    """Stream `hosp/omr.csv.gz` (outpatient BMI, height, weight, BP, eGFR) into canonical tokens."""
    omr_path = tables.get("omr")
    if omr_path is None or not omr_path.is_file():
        return 0

    spilled = 0
    for row in open_csv_dicts(omr_path):
        sid = (row.get("subject_id") or "").strip()
        if sid not in cohort_sids:
            continue
        ts_iso = normalize_mimic_ts(row.get("chartdate"))
        if not ts_iso:
            continue
        rname = (row.get("result_name") or "").strip().lower()
        rval = (row.get("result_value") or "").strip()
        if not rname or not rval:
            continue

        enc_id = f"outpt-{ts_iso[:10]}"
        if "blood pressure" in rname and "/" in rval:
            parts = rval.split("/", 1)
            sbp = _try_float(parts[0], -1.0)
            dbp = _try_float(parts[1], -1.0)
            if 30.0 <= sbp <= 350.0:
                spiller.write_tab(sid, enc_id, ts_iso, "vital_sbp_noninvasive", sbp, "mmHg", "")
                spilled += 1
            if 15.0 <= dbp <= 250.0:
                spiller.write_tab(sid, enc_id, ts_iso, "vital_dbp_noninvasive", dbp, "mmHg", "")
                spilled += 1
            continue

        val = _try_float(rval, float("nan"))
        if val != val:
            continue
        if "bmi" in rname:
            if 8.0 <= val <= 120.0:
                spiller.write_tab(sid, enc_id, ts_iso, "bmi_kg_m2", val, "kg/m2", "")
                spilled += 1
        elif "height" in rname:
            cm = val * 2.54 if "inch" in rname or val < 100.0 else val
            if 40.0 <= cm <= 250.0:
                spiller.write_tab(sid, enc_id, ts_iso, "admission_height_cm", cm, "cm", "")
                spilled += 1
        elif "weight" in rname:
            kg = val * 0.45359237 if "lbs" in rname or "pound" in rname else val
            if 10.0 <= kg <= 400.0:
                spiller.write_tab(sid, enc_id, ts_iso, "admission_weight_kg", kg, "kg", "")
                spilled += 1
        elif "egfr" in rname:
            if 1.0 <= val <= 250.0:
                spiller.write_tab(sid, enc_id, ts_iso, "lab_egfr", val, "mL/min", "")
                spilled += 1

    print(f"[TAB] Finished omr.csv.gz: spilled={spilled:,} outpatient anthropometric/vital events.")
    return spilled


def spill_medications_for_cohort(
    tables: dict[str, Path],
    cohort_sids: set[str],
    spiller: Any,
    *,
    log_every_rows: int = 5_000_000,
) -> int:
    """Stream `hosp/emar.csv.gz` and `hosp/prescriptions.csv.gz` into `med:<slug>` / `rx:<slug>` tokens."""
    spilled = 0

    emar_path = tables.get("emar")
    if emar_path is not None and emar_path.is_file():
        for row_i, row in enumerate(open_csv_dicts(emar_path), 1):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            ts_iso = normalize_mimic_ts(row.get("charttime"))
            if not ts_iso:
                continue
            med = _norm_token_slug(row.get("medication") or "")
            if not med:
                continue
            hadm_id = (row.get("hadm_id") or "").strip() or f"outpt-{ts_iso[:10]}"
            spiller.write_tab(sid, hadm_id, ts_iso, f"med:{med}", 1.0, "", "")
            spilled += 1
            if log_every_rows and row_i % log_every_rows == 0:
                print(f"  [PROGRESS:emar] scanned={row_i:,} rows | spilled={spilled:,} med events")
        print(f"[TAB] Finished emar.csv.gz: cumulative med events spilled={spilled:,}.")

    rx_path = tables.get("prescriptions")
    if rx_path is not None and rx_path.is_file():
        rx_spilled = 0
        for row_i, row in enumerate(open_csv_dicts(rx_path), 1):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            ts_iso = normalize_mimic_ts(row.get("starttime"))
            if not ts_iso:
                continue
            drug = _norm_token_slug(row.get("drug") or "")
            if not drug:
                continue
            hadm_id = (row.get("hadm_id") or "").strip() or f"outpt-{ts_iso[:10]}"
            dose = _try_float(row.get("dose_val_rx"), 1.0)
            uom = (row.get("dose_unit_rx") or "").strip()
            spiller.write_tab(sid, hadm_id, ts_iso, f"rx:{drug}", dose, uom, "")
            rx_spilled += 1
            if log_every_rows and row_i % log_every_rows == 0:
                print(f"  [PROGRESS:prescriptions] scanned={row_i:,} rows | spilled={rx_spilled:,} rx events")
        spilled += rx_spilled
        print(f"[TAB] Finished prescriptions.csv.gz: spilled={rx_spilled:,} rx events.")

    return spilled


def spill_procedures_for_cohort(
    tables: dict[str, Path],
    cohort_sids: set[str],
    hadm_dischtime: dict[str, str],
    spiller: Any,
) -> int:
    """Stream `hosp/procedures_icd.csv.gz` and `hosp/hcpcsevents.csv.gz` into `proc_icd*` and `hcpcs:*` tokens."""
    spilled = 0

    proc_path = tables.get("procedures_icd")
    if proc_path is not None and proc_path.is_file():
        for row in open_csv_dicts(proc_path):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            hadm_id = (row.get("hadm_id") or "").strip()
            ts_iso = normalize_mimic_ts(row.get("chartdate")) or normalize_mimic_ts(hadm_dischtime.get(hadm_id))
            if not ts_iso:
                continue
            code = re.sub(r"[^A-Za-z0-9]", "", (row.get("icd_code") or "").strip().upper())
            ver = (row.get("icd_version") or "10").strip()
            if not code:
                continue
            prefix = code[:4] if ver == "10" else code[:3]
            spiller.write_tab(sid, hadm_id or f"outpt-{ts_iso[:10]}", ts_iso, f"proc_icd{ver}:{prefix}", 1.0, "", "")
            spilled += 1
        print(f"[TAB] Finished procedures_icd.csv.gz: spilled={spilled:,} procedure events.")

    hcpcs_path = tables.get("hcpcsevents")
    if hcpcs_path is not None and hcpcs_path.is_file():
        h_spilled = 0
        for row in open_csv_dicts(hcpcs_path):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            hadm_id = (row.get("hadm_id") or "").strip()
            ts_iso = normalize_mimic_ts(row.get("chartdate")) or normalize_mimic_ts(hadm_dischtime.get(hadm_id))
            if not ts_iso:
                continue
            code = re.sub(r"[^A-Za-z0-9]", "", (row.get("hcpcs_cd") or "").strip().upper())
            if not code:
                continue
            spiller.write_tab(sid, hadm_id or f"outpt-{ts_iso[:10]}", ts_iso, f"hcpcs:{code}", 1.0, "", "")
            h_spilled += 1
        spilled += h_spilled
        print(f"[TAB] Finished hcpcsevents.csv.gz: spilled={h_spilled:,} HCPCS events.")

    return spilled


def spill_microbiology_for_cohort(
    tables: dict[str, Path],
    cohort_sids: set[str],
    spiller: Any,
) -> int:
    """Stream `hosp/microbiologyevents.csv.gz` into `micro_org:*` and `micro_ab:*` tokens."""
    micro_path = tables.get("microbiologyevents")
    if micro_path is None or not micro_path.is_file():
        return 0

    spilled = 0
    for row in open_csv_dicts(micro_path):
        sid = (row.get("subject_id") or "").strip()
        if sid not in cohort_sids:
            continue
        ts_iso = normalize_mimic_ts(row.get("charttime")) or normalize_mimic_ts(row.get("chartdate"))
        if not ts_iso:
            continue
        hadm_id = (row.get("hadm_id") or "").strip() or f"outpt-{ts_iso[:10]}"
        org = _norm_token_slug(row.get("org_name") or "")
        if org:
            spiller.write_tab(sid, hadm_id, ts_iso, f"micro_org:{org}", 1.0, "", "")
            spilled += 1
        ab = _norm_token_slug(row.get("ab_name") or "")
        interp = (row.get("interpretation") or "").strip().upper()
        if ab and interp in {"S", "I", "R"}:
            val = 1.0 if interp == "R" else (0.5 if interp == "I" else 0.0)
            spiller.write_tab(sid, hadm_id, ts_iso, f"micro_ab:{ab}", val, "", interp)
            spilled += 1

    print(f"[TAB] Finished microbiologyevents.csv.gz: spilled={spilled:,} microbiology events.")
    return spilled


def spill_admin_for_cohort(
    tables: dict[str, Path],
    cohort_sids: set[str],
    hadm_dischtime: dict[str, str],
    spiller: Any,
) -> int:
    """Stream `hosp/drgcodes.csv.gz`, `hosp/services.csv.gz`, and `hosp/transfers.csv.gz`."""
    spilled = 0

    drg_path = tables.get("drgcodes")
    if drg_path is not None and drg_path.is_file():
        for row in open_csv_dicts(drg_path):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            hadm_id = (row.get("hadm_id") or "").strip()
            ts_iso = normalize_mimic_ts(hadm_dischtime.get(hadm_id))
            if not ts_iso:
                continue
            drg = re.sub(r"[^A-Za-z0-9]", "", (row.get("drg_code") or "").strip().upper())
            if not drg:
                continue
            spiller.write_tab(sid, hadm_id, ts_iso, f"drg:{drg}", 1.0, "", "")
            spilled += 1

    svc_path = tables.get("services")
    if svc_path is not None and svc_path.is_file():
        for row in open_csv_dicts(svc_path):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            ts_iso = normalize_mimic_ts(row.get("transfertime"))
            if not ts_iso:
                continue
            svc = _norm_token_slug(row.get("curr_service") or "")
            if not svc:
                continue
            hadm_id = (row.get("hadm_id") or "").strip() or f"outpt-{ts_iso[:10]}"
            spiller.write_tab(sid, hadm_id, ts_iso, f"svc:{svc}", 1.0, "", "")
            spilled += 1

    tr_path = tables.get("transfers")
    if tr_path is not None and tr_path.is_file():
        for row in open_csv_dicts(tr_path):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            ts_iso = normalize_mimic_ts(row.get("intime"))
            if not ts_iso:
                continue
            cu = _norm_token_slug(row.get("careunit") or "")
            if not cu:
                continue
            hadm_id = (row.get("hadm_id") or "").strip() or f"outpt-{ts_iso[:10]}"
            spiller.write_tab(sid, hadm_id, ts_iso, f"careunit:{cu}", 1.0, "", "")
            spilled += 1

    print(f"[TAB] Finished admin/routing tables (drgcodes, services, transfers): spilled={spilled:,} events.")
    return spilled


def spill_icu_inputs_outputs_procs_for_cohort(
    tables: dict[str, Path],
    cohort_sids: set[str],
    spiller: Any,
    *,
    log_every_rows: int = 5_000_000,
) -> int:
    """Stream `icu/inputevents.csv.gz`, `icu/outputevents.csv.gz`, and `icu/procedureevents.csv.gz`."""
    spilled = 0

    in_path = tables.get("inputevents")
    if in_path is not None and in_path.is_file():
        in_spilled = 0
        for row_i, row in enumerate(open_csv_dicts(in_path), 1):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            ts_iso = normalize_mimic_ts(row.get("starttime"))
            if not ts_iso:
                continue
            itemid = (row.get("itemid") or "").strip()
            if not itemid:
                continue
            hadm_id = (row.get("hadm_id") or "").strip() or f"icu-{ts_iso[:10]}"
            val = _try_float(row.get("rate") or row.get("amount"), 1.0)
            uom = (row.get("rateuom") or row.get("amountuom") or "").strip()
            spiller.write_tab(sid, hadm_id, ts_iso, f"icu_in:{itemid}", val, uom, "")
            in_spilled += 1
            if log_every_rows and row_i % log_every_rows == 0:
                print(f"  [PROGRESS:inputevents] scanned={row_i:,} rows | spilled={in_spilled:,} events")
        spilled += in_spilled
        print(f"[TAB] Finished inputevents.csv.gz: spilled={in_spilled:,} infusion events.")

    out_path = tables.get("outputevents")
    if out_path is not None and out_path.is_file():
        out_spilled = 0
        for row in open_csv_dicts(out_path):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            ts_iso = normalize_mimic_ts(row.get("charttime"))
            if not ts_iso:
                continue
            itemid = (row.get("itemid") or "").strip()
            if not itemid:
                continue
            hadm_id = (row.get("hadm_id") or "").strip() or f"icu-{ts_iso[:10]}"
            val = _try_float(row.get("value"), 1.0)
            uom = (row.get("valueuom") or "").strip()
            spiller.write_tab(sid, hadm_id, ts_iso, f"icu_out:{itemid}", val, uom, "")
            out_spilled += 1
        spilled += out_spilled
        print(f"[TAB] Finished outputevents.csv.gz: spilled={out_spilled:,} output events.")

    iproc_path = tables.get("procedureevents")
    if iproc_path is not None and iproc_path.is_file():
        ip_spilled = 0
        for row in open_csv_dicts(iproc_path):
            sid = (row.get("subject_id") or "").strip()
            if sid not in cohort_sids:
                continue
            ts_iso = normalize_mimic_ts(row.get("starttime"))
            if not ts_iso:
                continue
            itemid = (row.get("itemid") or "").strip()
            if not itemid:
                continue
            hadm_id = (row.get("hadm_id") or "").strip() or f"icu-{ts_iso[:10]}"
            val = _try_float(row.get("value"), 1.0)
            uom = (row.get("valueuom") or "").strip()
            spiller.write_tab(sid, hadm_id, ts_iso, f"icu_proc:{itemid}", val, uom, "")
            ip_spilled += 1
        spilled += ip_spilled
        print(f"[TAB] Finished procedureevents.csv.gz: spilled={ip_spilled:,} ICU procedure events.")

    return spilled


def load_hadm_dischtimes(
    tables: dict[str, Path], cohort_sids: set[str]
) -> dict[str, str]:
    """Map `hadm_id -> dischtime` from `admissions` for cohort subjects."""
    adm_path = tables.get("admissions")
    if adm_path is None or not adm_path.is_file() or not cohort_sids:
        return {}
    out: dict[str, str] = {}
    for header, rows in open_csv_reader(adm_path):
        col = {name: i for i, name in enumerate(header)}
        i_sid = col.get("subject_id", -1)
        i_hadm = col.get("hadm_id", -1)
        i_disch = col.get("dischtime", -1)
        if i_sid < 0 or i_hadm < 0 or i_disch < 0:
            break
        for r in rows:
            if len(r) <= max(i_sid, i_hadm, i_disch):
                continue
            sid = r[i_sid].strip()
            if sid not in cohort_sids:
                continue
            hadm_id = r[i_hadm].strip()
            disch = r[i_disch].strip()
            if hadm_id and disch:
                out[hadm_id] = disch
    return out


def spill_extended_mimic_tables_for_cohort(
    tables: dict[str, Path],
    cohort_sids: set[str],
    hadm_dischtime: dict[str, str],
    spiller: Any,
) -> int:
    """Run all non-ECG extended MIMIC-IV v3.1 tabular spillers into the shared Tier-2 spiller."""
    total = 0
    if "spill_diagnoses_icd_for_cohort" in globals():
        total += spill_diagnoses_icd_for_cohort(tables, cohort_sids, hadm_dischtime, spiller)
    total += spill_omr_for_cohort(tables, cohort_sids, spiller)
    total += spill_medications_for_cohort(tables, cohort_sids, spiller)
    total += spill_procedures_for_cohort(tables, cohort_sids, hadm_dischtime, spiller)
    total += spill_microbiology_for_cohort(tables, cohort_sids, spiller)
    total += spill_admin_for_cohort(tables, cohort_sids, hadm_dischtime, spiller)
    total += spill_icu_inputs_outputs_procs_for_cohort(tables, cohort_sids, spiller)
    return total


def load_chexpert_for_cohort(
    tables: dict[str, Path],
    cohort: dict[str, SubjectMeta],
) -> dict[str, dict[str, float]]:
    """Load 14 CheXpert structured labels keyed by `study_id` for subjects in `cohort`."""
    if "cxr_chexpert" not in tables:
        return {}
    by_study: dict[str, dict[str, float]] = {}
    for row in open_csv_dicts(tables["cxr_chexpert"]):
        sid = (row.get("subject_id") or "").strip()
        if sid not in cohort:
            continue
        study_id = (row.get("study_id") or "").strip()
        if not study_id:
            continue
        labels: dict[str, float] = {}
        for col in CHEXPERT_PATHOLOGIES:
            raw_v = (row.get(col) or "").strip()
            if not raw_v:
                continue
            try:
                labels[col] = float(raw_v)
            except ValueError:
                continue
        if labels:
            by_study[study_id] = labels
    return by_study


def spill_cxr_for_cohort(
    tables: dict[str, Path],
    raw_root: Path,
    cohort: dict[str, SubjectMeta],
    spiller: HashBucketSpiller,
) -> int:
    if "cxr_metadata" not in tables:
        return 0
    meta_csv = tables["cxr_metadata"]
    cxr_base = meta_csv.parent
    chexpert_by_study = load_chexpert_for_cohort(tables, cohort)
    print(
        f"[CXR->IM/CHEST] Streaming {meta_csv.name} for {len(cohort):,} subject(s)..."
    )
    kept = 0

    for row in open_csv_dicts(meta_csv):
        sid = (row.get("subject_id") or "").strip()
        meta = cohort.get(sid)
        if meta is None:
            continue
        study_id = (row.get("study_id") or "").strip()
        dicom_id = (row.get("dicom_id") or "").strip()
        ts_iso = normalize_cxr_study_dt(row.get("StudyDate"), row.get("StudyTime"))
        if not study_id or not dicom_id or not ts_iso:
            continue

        jpg_path = resolve_cxr_jpg_path(cxr_base, raw_root, sid, study_id, dicom_id)
        if jpg_path is None:
            continue

        view = (row.get("ViewPosition") or "UNK").strip().upper() or "UNK"
        meta.observe_time(ts_iso)
        meta.mod_mask |= MOD_BIT_IM
        rec: dict[str, Any] = {
            "subject_id": sid,
            "study_id": study_id,
            "dicom_id": dicom_id,
            "body_part": CXR_BODY_PART,
            "view_position": view,
            "acq_date_iso": ts_iso,
            "src_jpg": str(jpg_path),
        }
        if study_id in chexpert_by_study:
            rec["chexpert_labels"] = chexpert_by_study[study_id]
        spiller.write_im(sid, rec)
        kept += 1

    print(
        f"[CXR->IM/CHEST] Spilled {kept:,} chest radiograph record(s) (RSS={current_rss_mb():.0f} MB)."
    )
    return kept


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
        json.dumps(
            {
                "dataset": DATASET_NAME,
                "num_features": len(features),
                "features": features,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(spec_path)
    return spec_path


def persist_subject_tier2(
    dataset: str,
    sid: str,
    meta: SubjectMeta,
    notes: list[dict[str, str]],
    encounters: dict[str, list[tuple[str, str, str, str, str]]],
    cxr_records: list[dict[str, Any]],
) -> dict[str, int]:
    counts = {"ehr_txt": 0, "ehr_tab": 0, "im": 0}
    existing_tl = read_subject_timeline(dataset, "2_preprocessed", sid) or {}
    candidates = [
        s
        for s in (meta.earliest_iso, existing_tl.get("t0_iso"))
        if isinstance(s, str) and s
    ]
    if not candidates:
        return counts

    best_t0 = min(candidates, key=lambda s: parse_iso_timestamp(s))
    t0_iso = rebase_subject_t0_if_earlier(dataset, "2_preprocessed", sid, best_t0)

    if notes:
        txt_dir = get_subject_dir(dataset, "2_preprocessed", sid, "ehr_txt")
        with atomic_subject_dir(txt_dir) as staging_txt:
            used_txt: set[str] = set()
            for idx, note in enumerate(
                sorted(notes, key=lambda d: (d["charttime_iso"], d["note_id"])), start=1
            ):
                acq_iso = note["charttime_iso"]
                clean_id = re.sub(r"[^A-Za-z0-9_-]+", "-", note["note_id"]).strip("-")
                desc = f"{note['note_category']}_{clean_id}"
                fname = format_temporal_filename(
                    acq_iso, t0_iso, desc, ".json", include_time_hm=("T" in acq_iso)
                )
                if fname in used_txt:
                    fname = format_temporal_filename(
                        acq_iso,
                        t0_iso,
                        f"{desc}_{idx:02d}",
                        ".json",
                        include_time_hm=("T" in acq_iso),
                    )
                used_txt.add(fname)
                record = {
                    **note,
                    "t0_iso": t0_iso,
                    "days_from_t0": round(compute_days_from_t0(acq_iso, t0_iso), 6),
                }
                (staging_txt / fname).write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8"
                )
                counts["ehr_txt"] += 1

    if encounters:
        tab_dir = get_subject_dir(dataset, "2_preprocessed", sid, "ehr_tab")
        with atomic_subject_dir(tab_dir) as staging_tab:
            used_tab: set[str] = set()
            for enc_idx, (enc_key, rows) in enumerate(
                sorted(encounters.items()), start=1
            ):
                if not rows:
                    continue
                rows_sorted = sorted(rows, key=lambda r: (r[0], r[1]))
                start_iso = rows_sorted[0][0]
                desc = f"{enc_key}_events"
                fname = format_temporal_filename(
                    start_iso, t0_iso, desc, ".csv", include_time_hm=("T" in start_iso)
                )
                if fname in used_tab:
                    fname = format_temporal_filename(
                        start_iso,
                        t0_iso,
                        f"{desc}_{enc_idx:02d}",
                        ".csv",
                        include_time_hm=("T" in start_iso),
                    )
                used_tab.add(fname)
                with open(
                    staging_tab / fname, "w", newline="", encoding="utf-8"
                ) as f_csv:
                    writer = csv.writer(f_csv)
                    writer.writerow(
                        [
                            "charttime_iso",
                            "days_from_t0",
                            "feature_key",
                            "valuenum",
                            "valueuom",
                            "flag",
                        ]
                    )
                    for ts_iso, feat_key, val_str, uom, flag in rows_sorted:
                        d_rel = round(compute_days_from_t0(ts_iso, t0_iso), 6)
                        writer.writerow(
                            [ts_iso, f"{d_rel:.6f}", feat_key, val_str, uom, flag]
                        )
                counts["ehr_tab"] += 1

    if cxr_records:
        im_chest_dir = (
            get_subject_dir(dataset, "2_preprocessed", sid, "im") / CXR_BODY_PART
        )
        with atomic_subject_dir(im_chest_dir) as staging_im:
            used_im: set[str] = set()
            for idx, cxr in enumerate(
                sorted(cxr_records, key=lambda d: (d["acq_date_iso"], d["dicom_id"])),
                start=1,
            ):
                acq_iso = str(cxr["acq_date_iso"])
                desc = f"cxr-{cxr['view_position']}-{cxr['dicom_id'][:12]}"
                fname = format_temporal_filename(
                    acq_iso, t0_iso, desc, ".jpg", include_time_hm=("T" in acq_iso)
                )
                if fname in used_im:
                    fname = format_temporal_filename(
                        acq_iso,
                        t0_iso,
                        f"{desc}_{idx:02d}",
                        ".jpg",
                        include_time_hm=("T" in acq_iso),
                    )
                used_im.add(fname)
                shutil.copy2(cxr["src_jpg"], staging_im / fname)
                sidecar: dict[str, Any] = {
                    "subject_id": sid,
                    "study_id": cxr["study_id"],
                    "dicom_id": cxr["dicom_id"],
                    "body_part": CXR_BODY_PART,
                    "view_position": cxr["view_position"],
                    "modality_subtype": "CXR",
                    "mulbio_acq_date_iso": acq_iso,
                    "mulbio_t0_iso": t0_iso,
                    "mulbio_days_from_t0": round(
                        compute_days_from_t0(acq_iso, t0_iso), 6
                    ),
                }
                if "chexpert_labels" in cxr:
                    sidecar["chexpert_labels"] = cxr["chexpert_labels"]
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
        censoring["death_days_from_t0"] = round(
            compute_days_from_t0(death_iso, t0_iso), 6
        )
    # Follow-up end for everyone, so a survivor is right-censored at a real time
    # rather than at whatever their last tensorized event happened to be.
    followup_iso = meta.latest_iso or death_iso
    if followup_iso is not None:
        censoring["censor_days_from_t0"] = round(
            compute_days_from_t0(followup_iso, t0_iso), 6
        )

    prev_cov = existing_tl.get("static_covariates", {})
    static_cov = {
        **prev_cov,
        "gender": meta.gender if meta.gender != "U" else prev_cov.get("gender", "U"),
        "anchor_age": (
            meta.anchor_age
            if meta.anchor_age is not None
            else prev_cov.get("anchor_age")
        ),
        "anchor_year_group": meta.anchor_year_group
        or prev_cov.get("anchor_year_group", ""),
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


def commit_spill_buckets_to_tier2(
    dataset: str,
    cohort: dict[str, SubjectMeta],
    spiller: HashBucketSpiller,
    tier2_root: Path,
    min_free_gb: float,
) -> tuple[int, Counter[str]]:
    spiller.close_all()
    totals = Counter[str]()
    written_subjects = 0
    t_commit_start = time.monotonic()

    print(
        f"[COMMIT] Assembling Tier-2 subject directories across {spiller.num_buckets} "
        f"hash buckets (RSS={current_rss_mb():.0f} MB)..."
    )

    for b_idx in range(spiller.num_buckets):
        ensure_free_space(
            tier2_root, extra_bytes=128 * (1024**2), min_free_gb=min_free_gb
        )

        tab_file = spiller.tab_path(b_idx)
        txt_file = spiller.txt_path(b_idx)
        im_file = spiller.im_path(b_idx)

        if not tab_file.is_file() and not txt_file.is_file() and not im_file.is_file():
            continue

        b_notes: dict[str, list[dict[str, str]]] = defaultdict(list)
        b_encounters: dict[str, dict[str, list[tuple[str, str, str, str, str]]]] = (
            defaultdict(lambda: defaultdict(list))
        )
        b_cxr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        active_sids: set[str] = set()

        if txt_file.is_file():
            with open(txt_file, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    sid = rec["subject_id"]
                    b_notes[sid].append(rec)
                    active_sids.add(sid)

        if tab_file.is_file():
            with open(tab_file, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 5:
                        continue
                    sid, enc_key, ts_iso, feat_key, val_str = (
                        parts[0],
                        parts[1],
                        parts[2],
                        parts[3],
                        parts[4],
                    )
                    uom = parts[5] if len(parts) > 5 else ""
                    flag = parts[6] if len(parts) > 6 else ""
                    b_encounters[sid][enc_key].append(
                        (ts_iso, feat_key, val_str, uom, flag)
                    )
                    active_sids.add(sid)

        if im_file.is_file():
            with open(im_file, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    sid = rec["subject_id"]
                    b_cxr[sid].append(rec)
                    active_sids.add(sid)

        for sid in sorted(active_sids):
            meta = cohort.get(sid)
            if meta is None:
                continue
            c_map = persist_subject_tier2(
                dataset=dataset,
                sid=sid,
                meta=meta,
                notes=b_notes.get(sid, []),
                encounters=b_encounters.get(sid, {}),
                cxr_records=b_cxr.get(sid, []),
            )
            if sum(c_map.values()) > 0:
                written_subjects += 1
                totals.update(c_map)

        for p in (tab_file, txt_file, im_file):
            if p.is_file():
                p.unlink()

        if (b_idx + 1) % 16 == 0 or (b_idx + 1) == spiller.num_buckets:
            dt_s = max(1e-3, time.monotonic() - t_commit_start)
            print(
                f"  [COMMIT-PROGRESS] bucket={b_idx + 1}/{spiller.num_buckets} | "
                f"subjects_written={written_subjects:,} | elapsed={dt_s / 60.0:.1f}m | "
                f"RSS={current_rss_mb():.0f} MB"
            )

    return written_subjects, totals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MIMIC-IV Step 2 (Memory-bounded 1_raw -> 2_preprocessed/<sid>/{ehr_txt,ehr_tab,im/chest})."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=MIMIC_MODALITIES,
        default=list(MIMIC_MODALITIES),
    )
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=0,
        help="Max subjects to preprocess (default: 0 = ALL subjects).",
    )
    parser.add_argument(
        "--require-cxr",
        action="store_true",
        help="Restrict cohort selection to subjects with at least one downloaded chest X-ray JPEG on disk.",
    )
    parser.add_argument("--top-k-items", type=int, default=512)
    parser.add_argument(
        "--num-buckets",
        type=int,
        default=256,
        help="Number of disk spill hash partitions.",
    )
    parser.add_argument(
        "--log-every-rows",
        type=int,
        default=5_000_000,
        help="Print heartbeat progress + RSS memory every N streamed rows (default: 5,000,000).",
    )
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

    print(
        f"[DISCOVER] Found {len(tables)} MIMIC table(s): {', '.join(sorted(tables))} | "
        f"decompressor={Path(_DECOMPRESS_BIN).name if _DECOMPRESS_BIN else 'python-gzip'}"
    )
    requested_mods = set(args.modalities)
    allowed = {str(s) for s in args.subjects} if args.subjects else None
    max_subj: int | None = args.max_subjects if args.max_subjects > 0 else None

    cohort = select_cohort_and_metadata(
        tables=tables,
        raw_root=source,
        requested_mods=requested_mods,
        allowed_subjects=allowed,
        max_subjects=max_subj,
        require_cxr=args.require_cxr,
        overwrite=args.overwrite,
        dataset=args.dataset,
    )
    if not cohort:
        print(
            "[SUMMARY] 0 eligible new MIMIC subjects to preprocess (use --overwrite to rebuild)."
        )
        return 0

    tier2_root = get_tier_dir(args.dataset, "2_preprocessed")
    if args.dry_run:
        sample_sids = list(cohort.keys())[:5]
        print(
            f"[DRY-RUN] Selected {len(cohort):,} MIMIC subject(s) (e.g. {sample_sids}) -> "
            f"{tier2_root}/<subject_id>/{{{','.join(sorted(requested_mods))}}}/ "
            f"using {args.num_buckets} disk spill buckets."
        )
        return 0

    tier2_root.mkdir(parents=True, exist_ok=True)
    ensure_free_space(
        tier2_root, extra_bytes=512 * (1024**2), min_free_gb=args.min_free_gb
    )
    spiller = HashBucketSpiller(
        tier2_root / ".tmp_spill_buckets", num_buckets=args.num_buckets
    )

    try:
        want_txt = "ehr_txt" in requested_mods
        want_tab = "ehr_tab" in requested_mods
        want_im = "im" in requested_mods

        if want_txt:
            spill_notes_for_cohort(
                tables, cohort, spiller, log_every_rows=args.log_every_rows
            )

        if want_tab:
            item_freq, item_moments, _ = spill_tabular_events_for_cohort(
                tables=tables,
                cohort=cohort,
                spiller=spiller,
                log_every_rows=args.log_every_rows,
                max_events_per_table=args.max_events_per_table,
            )
            cohort_sids = set(cohort.keys())
            hadm_dischtime = load_hadm_dischtimes(tables, cohort_sids)
            ext_total = spill_extended_mimic_tables_for_cohort(
                tables=tables,
                cohort_sids=cohort_sids,
                hadm_dischtime=hadm_dischtime,
                spiller=spiller,
            )
            if ext_total:
                print(
                    f"[TAB-EXT] Spilled {ext_total:,} extended MIMIC-IV event(s) "
                    f"(RSS={current_rss_mb():.0f} MB)."
                )
        else:
            item_freq, item_moments = Counter(), defaultdict(RunningMoments)

        spill_ecg_machine_measurements(
            tables=tables,
            cohort=cohort,
            want_txt=want_txt,
            want_tab=want_tab,
            spiller=spiller,
            item_freq=item_freq,
            item_moments=item_moments,
            log_every_rows=args.log_every_rows,
        )

        if want_im:
            spill_cxr_for_cohort(tables, source, cohort, spiller)

        if item_freq:
            labels = load_item_labels(tables)
            spec_path = write_feature_spec(
                tier2_root, args.top_k_items, item_freq, item_moments, labels
            )
            print(
                f"[SPEC] Wrote {len(item_freq.most_common(args.top_k_items))}-feature spec to {spec_path}"
            )

        written_subjects, totals = commit_spill_buckets_to_tier2(
            dataset=args.dataset,
            cohort=cohort,
            spiller=spiller,
            tier2_root=tier2_root,
            min_free_gb=args.min_free_gb,
        )

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2
    finally:
        spiller.cleanup_dir()

    print(
        f"\n[SUMMARY] Preprocessed {written_subjects:,} MIMIC subject(s): "
        f"ehr_txt={totals['ehr_txt']:,}, ehr_tab={totals['ehr_tab']:,}, im/chest(CXR)={totals['im']:,} "
        f"(final RSS={current_rss_mb():.0f} MB)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
