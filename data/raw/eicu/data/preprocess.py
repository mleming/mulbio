"""
Converts raw eICU tables (patient.csv.gz, lab.csv.gz, diagnosis.csv.gz) in
data/raw/eicu/data/ into per-subject PyTorch event tensors stored at:
    data/preprocessed/ehr/eicu/<subject_id>/trajectory.pt

Note: eICU records offsets in minutes from ICU admission (`labresultoffset`,
`diagnosisoffset`); this script converts offsets into hours >= 0.

Usage:
    python data/raw/eicu/data/preprocess.py --max-subjects 500
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import os
import shutil
from collections import defaultdict
from pathlib import Path

import torch

MODALITY = "ehr"
RAW_DATA_DIR = Path(__file__).resolve().parent
DATASET_NAME = RAW_DATA_DIR.parent.name                         # eicu
DATA_ROOT = RAW_DATA_DIR.parents[2]
PREPROCESSED_ROOT = DATA_ROOT / "preprocessed" / MODALITY / DATASET_NAME

VOCAB_SIZE = 4096
MIN_LOCAL_FREE_GB = float(os.environ.get("MULBIO_MIN_FREE_GB", "25.0"))


def open_table(stem: str):
    for candidate in (
        RAW_DATA_DIR / f"{stem}.csv.gz",
        RAW_DATA_DIR / f"{stem}.csv",
        *RAW_DATA_DIR.glob(f"*/{stem}.csv.gz"),
        *RAW_DATA_DIR.glob(f"*/{stem}.csv"),
    ):
        if candidate.is_file():
            if candidate.suffix == ".gz":
                return gzip.open(candidate, mode="rt", encoding="utf-8", newline="")
            return candidate.open(mode="r", encoding="utf-8", newline="")
    raise FileNotFoundError(f"Missing {stem}.csv[.gz] in {RAW_DATA_DIR}. Run download.py first.")


def stable_code_id(namespace: str, name: str) -> int:
    digest = hashlib.blake2b(f"{namespace}:{name.lower().strip()}".encode(), digest_size=4).digest()
    return 1 + (int.from_bytes(digest, "little") % (VOCAB_SIZE - 1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess eICU-CRD into per-subject EHR tensors.")
    parser.add_argument("--max-subjects", type=int, default=500, help="Max subjects (0 = all).")
    parser.add_argument("--max-events-per-subject", type=int, default=256)
    args = parser.parse_args()

    PREPROCESSED_ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(PREPROCESSED_ROOT).free / (1024**3) < MIN_LOCAL_FREE_GB:
        raise RuntimeError("Disk guardrail triggered before eICU preprocessing.")

    stay_to_sid: dict[str, str] = {}
    mortality_by_sid: dict[str, int] = defaultdict(int)
    selected_sids: set[str] = set()

    with open_table("patient") as fh:
        for row in csv.DictReader(fh):
            stay_id = row["patientunitstayid"].strip()
            sid = (row.get("uniquepid") or stay_id).strip().replace("/", "_")
            if args.max_subjects > 0 and sid not in selected_sids and len(selected_sids) >= args.max_subjects:
                continue
            selected_sids.add(sid)
            stay_to_sid[stay_id] = sid
            if row.get("unitdischargestatus", "").strip().lower() == "expired":
                mortality_by_sid[sid] = 1

    events_by_sid: dict[str, list[tuple[float, int, float]]] = defaultdict(list)

    try:
        with open_table("diagnosis") as fh:
            for row in csv.DictReader(fh):
                sid = stay_to_sid.get(row.get("patientunitstayid", "").strip())
                if not sid:
                    continue
                hrs = max(0.0, float(row.get("diagnosisoffset") or 0.0) / 60.0)
                code = stable_code_id("DX", row.get("diagnosisstring", ""))
                events_by_sid[sid].append((hrs, code, 1.0))
    except FileNotFoundError:
        pass

    try:
        with open_table("lab") as fh:
            for row in csv.DictReader(fh):
                sid = stay_to_sid.get(row.get("patientunitstayid", "").strip())
                if not sid or len(events_by_sid[sid]) >= args.max_events_per_subject * 2:
                    continue
                res_str = row.get("labresult", "").strip()
                if not res_str:
                    continue
                try:
                    val = max(-25.0, min(25.0, float(res_str)))
                    hrs = max(0.0, float(row.get("labresultoffset") or 0.0) / 60.0)
                except ValueError:
                    continue
                code = stable_code_id("LAB", row.get("labname", ""))
                events_by_sid[sid].append((hrs, code, val))
    except FileNotFoundError:
        pass

    written = 0
    for sid, evs in events_by_sid.items():
        if not evs:
            continue
        evs.sort(key=lambda x: x[0])
        evs = evs[: args.max_events_per_subject]
        subj_dir = PREPROCESSED_ROOT / sid
        subj_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "subject_id": sid,
            "timestamps": torch.tensor([e[0] for e in evs], dtype=torch.float32),
            "code_ids": torch.tensor([e[1] for e in evs], dtype=torch.long),
            "values": torch.tensor([e[2] for e in evs], dtype=torch.float32),
            "event_observed": torch.tensor(mortality_by_sid[sid], dtype=torch.long),
        }
        tmp = subj_dir / "trajectory.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(subj_dir / "trajectory.pt")
        written += 1

    print(f"[DONE] Wrote {written} eICU subjects to {PREPROCESSED_ROOT}/<subject_id>/trajectory.pt")


if __name__ == "__main__":
    main()
