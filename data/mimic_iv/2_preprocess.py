"""
Converts raw MIMIC-IV tables in data/raw/mimic_iv/data/{hosp,icu}/ into
per-subject longitudinal PyTorch event tensors stored at:
    data/preprocessed/ehr/mimic_iv/<subject_id>/trajectory.pt

Streams compressed CSVs line-by-line (stdlib csv + gzip) so multi-GB labevents
tables do not exhaust VM RAM.

Usage:
    python data/raw/mimic_iv/data/preprocess.py --max-subjects 500
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import os
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch

MODALITY = "ehr"
RAW_DATA_DIR = Path(__file__).resolve().parent
DATASET_NAME = RAW_DATA_DIR.parent.name                         # mimic_iv
DATA_ROOT = RAW_DATA_DIR.parents[2]
PREPROCESSED_ROOT = DATA_ROOT / "preprocessed" / MODALITY / DATASET_NAME

VOCAB_SIZE = 4096
MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))


def ensure_local_space() -> None:
    PREPROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(PREPROCESSED_ROOT).free / (1024**3)
    if free_gb < MIN_LOCAL_FREE_GB:
        raise RuntimeError(f"Disk guardrail triggered: {free_gb:.2f} GB free < {MIN_LOCAL_FREE_GB:.1f} GB.")


def open_table(rel_stem: str):
    """Opens <rel_stem>.csv.gz or <rel_stem>.csv from RAW_DATA_DIR (or nested demo subfolder)."""
    for candidate in (
        RAW_DATA_DIR / f"{rel_stem}.csv.gz",
        RAW_DATA_DIR / f"{rel_stem}.csv",
        *RAW_DATA_DIR.glob(f"*/{rel_stem}.csv.gz"),
        *RAW_DATA_DIR.glob(f"*/{rel_stem}.csv"),
    ):
        if candidate.is_file():
            if candidate.suffix == ".gz":
                return gzip.open(candidate, mode="rt", encoding="utf-8", newline="")
            return candidate.open(mode="r", encoding="utf-8", newline="")
    raise FileNotFoundError(
        f"Could not find {rel_stem}.csv[.gz] under {RAW_DATA_DIR}. Run download.py first."
    )


def stable_code_id(namespace: str, raw_code: str) -> int:
    digest = hashlib.blake2b(f"{namespace}:{raw_code}".encode(), digest_size=4).digest()
    return 1 + (int.from_bytes(digest, "little") % (VOCAB_SIZE - 1))


def parse_ts(ts_str: str) -> datetime | None:
    if not ts_str:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d"):
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            continue
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess MIMIC-IV into per-subject EHR tensors.")
    parser.add_argument("--max-subjects", type=int, default=500, help="Max subjects to extract (0 = all).")
    parser.add_argument("--max-events-per-subject", type=int, default=256, help="Cap events stored per patient.")
    args = parser.parse_args()

    ensure_local_space()

    # 1. Index anchor admission time and mortality outcome per subject
    anchor_time: dict[str, datetime] = {}
    mortality_flag: dict[str, int] = defaultdict(int)

    with open_table("hosp/admissions") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sid = row["subject_id"].strip()
            if args.max_subjects > 0 and sid not in anchor_time and len(anchor_time) >= args.max_subjects:
                continue
            admit_dt = parse_ts(row.get("admittime", ""))
            if admit_dt is not None:
                if sid not in anchor_time or admit_dt < anchor_time[sid]:
                    anchor_time[sid] = admit_dt
            if row.get("hospital_expire_flag", "0").strip() == "1":
                mortality_flag[sid] = 1

    print(f"[{MODALITY}/{DATASET_NAME}] Indexed {len(anchor_time)} subjects from hosp/admissions.")

    # 2. Collect timestamped clinical events (labs + diagnoses)
    events_by_sid: dict[str, list[tuple[float, int, float]]] = defaultdict(list)

    try:
        with open_table("hosp/diagnoses_icd") as fh:
            for row in csv.DictReader(fh):
                sid = row["subject_id"].strip()
                if sid not in anchor_time:
                    continue
                code = stable_code_id("ICD", row.get("icd_code", ""))
                seq_num = float(row.get("seq_num") or 1.0)
                events_by_sid[sid].append((0.0, code, 1.0 / seq_num))
    except FileNotFoundError:
        print("[WARN] hosp/diagnoses_icd not found; skipping diagnosis tokens.")

    try:
        with open_table("hosp/labevents") as fh:
            for row in csv.DictReader(fh):
                sid = row["subject_id"].strip()
                if sid not in anchor_time or len(events_by_sid[sid]) >= args.max_events_per_subject * 2:
                    continue
                val_str = row.get("valuenum", "").strip()
                if not val_str:
                    continue
                dt = parse_ts(row.get("charttime", ""))
                if dt is None:
                    continue
                hrs = max(0.0, (dt - anchor_time[sid]).total_seconds() / 3600.0)
                code = stable_code_id("LAB", row.get("itemid", ""))
                try:
                    val = max(-25.0, min(25.0, float(val_str)))
                except ValueError:
                    continue
                events_by_sid[sid].append((hrs, code, val))
    except FileNotFoundError:
        print("[WARN] hosp/labevents not found; continuing with available tables.")

    # 3. Write per-subject trajectory.pt under data/preprocessed/ehr/mimic_iv/<subject_id>/
    written = 0
    for sid, ev_list in events_by_sid.items():
        if not ev_list:
            continue
        ensure_local_space()
        ev_list.sort(key=lambda x: x[0])
        ev_list = ev_list[: args.max_events_per_subject]

        subj_dir = PREPROCESSED_ROOT / sid
        subj_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "subject_id": sid,
            "timestamps": torch.tensor([e[0] for e in ev_list], dtype=torch.float32),
            "code_ids": torch.tensor([e[1] for e in ev_list], dtype=torch.long),
            "values": torch.tensor([e[2] for e in ev_list], dtype=torch.float32),
            "event_observed": torch.tensor(mortality_flag[sid], dtype=torch.long),
        }
        tmp_pt = subj_dir / "trajectory.pt.tmp"
        torch.save(payload, tmp_pt)
        tmp_pt.replace(subj_dir / "trajectory.pt")
        written += 1

    print(f"[DONE] Wrote {written} subjects to {PREPROCESSED_ROOT}/<subject_id>/trajectory.pt")


if __name__ == "__main__":
    main()
