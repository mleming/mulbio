"""
mulbio/data/dataset.py

Longitudinal multimodal PyTorch Datasets for Tier-3 `.pt` tensors:
    data/<dataset>/3_tensor/<subject_id>/<modality>/*.pt

Supports three interchangeable indexing backends via `index_source`:
  - "auto"    : tries manifest.parquet -> manifest.csv -> live directory scan
  - "parquet" : requires manifest.parquet (and pandas + pyarrow/fastparquet)
  - "csv"     : reads manifest.csv via stdlib `csv` (no pandas needed)
  - "scan"    : walks 3_tensor/<subject_id>/<modality>/*.pt directly on init
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

import torch
from torch.utils.data import Dataset

from mulbio.data.utils import (
    SPAN_PREFIX_RE,
    TEMPORAL_PREFIX_RE,
    VALID_MODALITIES,
    compute_days_from_t0,
    get_tier_dir,
    read_subject_timeline,
)

IndexSource = Literal["auto", "parquet", "csv", "scan"]


@dataclass(frozen=True)
class TensorEventRecord:
    """Lightweight in-memory pointer to a single Tier-3 `.pt` file."""

    dataset: str
    subject_id: str
    modality: str
    t0_iso: str | None
    acq_date_iso: str | None
    days_from_t0: float
    is_static: bool
    rel_path: str
    abs_path: Path


# ---------------------------------------------------------------------------
# Interchangeable Index Loaders (Parquet / Stdlib CSV / Live Directory Scan)
# ---------------------------------------------------------------------------

def _load_records_from_parquet(tier_root: Path, dataset: str) -> list[TensorEventRecord]:
    parquet_path = tier_root / "manifest.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet manifest not found: {parquet_path}")

    import pandas as pd  # Optional dependency; only imported if parquet is used

    df = pd.read_parquet(parquet_path)
    records: list[TensorEventRecord] = []
    for row in df.to_dict(orient="records"):
        rel_path = str(row["rel_path"])
        days_raw = row.get("days_from_t0")
        days_val = 0.0 if days_raw is None or (days_raw != days_raw) else float(days_raw)
        t0_val = row.get("t0_iso")
        acq_val = row.get("acq_date_iso")
        records.append(
            TensorEventRecord(
                dataset=str(row.get("dataset") or dataset),
                subject_id=str(row["subject_id"]),
                modality=str(row["modality"]),
                t0_iso=str(t0_val) if isinstance(t0_val, str) and t0_val else None,
                acq_date_iso=str(acq_val) if isinstance(acq_val, str) and acq_val else None,
                days_from_t0=days_val,
                is_static=bool(row.get("is_static", False)),
                rel_path=rel_path,
                abs_path=tier_root / rel_path,
            )
        )
    return records


def _load_records_from_csv(tier_root: Path, dataset: str) -> list[TensorEventRecord]:
    csv_path = tier_root / "manifest.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV manifest not found: {csv_path}")

    records: list[TensorEventRecord] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_path = row["rel_path"].strip()
            raw_days = (row.get("days_from_t0") or "").strip()
            days_val = float(raw_days) if raw_days else 0.0
            raw_static = (row.get("is_static") or "").strip().lower()
            is_static = raw_static in {"true", "1", "yes"}
            records.append(
                TensorEventRecord(
                    dataset=(row.get("dataset") or dataset).strip(),
                    subject_id=row["subject_id"].strip(),
                    modality=row["modality"].strip(),
                    t0_iso=(row.get("t0_iso") or "").strip() or None,
                    acq_date_iso=(row.get("acq_date_iso") or "").strip() or None,
                    days_from_t0=days_val,
                    is_static=is_static,
                    rel_path=rel_path,
                    abs_path=tier_root / rel_path,
                )
            )
    return records


def _scan_records_from_dirs(tier_root: Path, dataset: str) -> list[TensorEventRecord]:
    """Walk `3_tensor/<subject_id>/<modality>/*.pt` directly with zero manifest files."""
    records: list[TensorEventRecord] = []
    if not tier_root.is_dir():
        return records

    for subj_dir in sorted(tier_root.iterdir()):
        if not subj_dir.is_dir() or subj_dir.name.startswith("."):
            continue
        sid = subj_dir.name
        tl = read_subject_timeline(dataset, "3_tensor", sid) or {}
        t0_iso = tl.get("t0_iso") if isinstance(tl.get("t0_iso"), str) else None

        for mod in sorted(VALID_MODALITIES):
            mod_dir = subj_dir / mod
            if not mod_dir.is_dir():
                continue
            for pt_file in sorted(mod_dir.glob("*.pt")):
                acq_iso: str | None = None
                days_val = 0.0
                is_static = pt_file.name.startswith("static_")

                m_temp = TEMPORAL_PREFIX_RE.match(pt_file.name)
                m_span = SPAN_PREFIX_RE.match(pt_file.name)
                if m_temp:
                    raw_d = m_temp.group("date")
                    acq_iso = (
                        f"{raw_d[:10]}T{raw_d[11:13]}:{raw_d[13:15]}:00"
                        if "T" in raw_d and len(raw_d) == 15
                        else raw_d
                    )
                    if t0_iso:
                        days_val = round(compute_days_from_t0(acq_iso, t0_iso), 6)
                    else:
                        days_val = float(int(m_temp.group("days")))
                elif m_span:
                    acq_iso = m_span.group("start")
                    days_val = round(compute_days_from_t0(acq_iso, t0_iso), 6) if t0_iso else 0.0

                records.append(
                    TensorEventRecord(
                        dataset=dataset,
                        subject_id=sid,
                        modality=mod,
                        t0_iso=t0_iso,
                        acq_date_iso=acq_iso,
                        days_from_t0=days_val,
                        is_static=is_static,
                        rel_path=str(pt_file.relative_to(tier_root)),
                        abs_path=pt_file,
                    )
                )
    return records


def resolve_tensor_records(
    dataset: str,
    tier_root: Path | None = None,
    index_source: IndexSource = "auto",
) -> tuple[list[TensorEventRecord], str]:
    """
    Load Tier-3 tensor index records using the requested backend, returning
    `(records, resolved_backend_name)`.
    """
    root = tier_root.resolve() if tier_root is not None else get_tier_dir(dataset, "3_tensor")

    if index_source == "parquet":
        return _load_records_from_parquet(root, dataset), "parquet"
    if index_source == "csv":
        return _load_records_from_csv(root, dataset), "csv"
    if index_source == "scan":
        return _scan_records_from_dirs(root, dataset), "scan"
    if index_source != "auto":
        raise ValueError(f"Invalid index_source={index_source!r}; expected auto/parquet/csv/scan.")

    # Auto mode: try parquet -> csv -> live directory scan
    parquet_path = root / "manifest.parquet"
    if parquet_path.is_file():
        try:
            return _load_records_from_parquet(root, dataset), "parquet"
        except ImportError:
            pass  # pandas/pyarrow unavailable; gracefully try csv or directory scan

    csv_path = root / "manifest.csv"
    if csv_path.is_file():
        return _load_records_from_csv(root, dataset), "csv"

    return _scan_records_from_dirs(root, dataset), "scan"


# ---------------------------------------------------------------------------
# PyTorch Longitudinal Datasets
# ---------------------------------------------------------------------------

class LongitudinalSubjectDataset(Dataset[dict[str, Any]]):
    """
    Subject-level longitudinal Dataset. Each item corresponds to one `subject_id`
    and loads their chronologically sorted `.pt` events across requested modalities.
    """

    def __init__(
        self,
        dataset: str,
        tier_root: Path | None = None,
        index_source: IndexSource = "auto",
        modalities: Iterable[str] | None = None,
        subject_ids: Iterable[str] | None = None,
        min_dynamic_events: int = 1,
        max_events_per_subject: int | None = None,
        weights_only: bool = True,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.dataset = dataset
        self.tier_root = (
            tier_root.resolve() if tier_root is not None else get_tier_dir(dataset, "3_tensor")
        )
        self.max_events_per_subject = max_events_per_subject
        self.weights_only = weights_only
        self.transform = transform

        allowed_mods = set(modalities) if modalities is not None else set(VALID_MODALITIES)
        allowed_sids = {str(s) for s in subject_ids} if subject_ids is not None else None

        all_records, self.resolved_index_source = resolve_tensor_records(
            dataset=dataset,
            tier_root=self.tier_root,
            index_source=index_source,
        )

        by_subject: dict[str, list[TensorEventRecord]] = {}
        for rec in all_records:
            if rec.modality not in allowed_mods:
                continue
            if allowed_sids is not None and rec.subject_id not in allowed_sids:
                continue
            by_subject.setdefault(rec.subject_id, []).append(rec)

        self.subjects: list[str] = []
        self.subject_events: dict[str, list[TensorEventRecord]] = {}

        for sid in sorted(by_subject):
            events = sorted(
                by_subject[sid],
                key=lambda r: (0 if r.is_static else 1, r.days_from_t0, r.modality, r.rel_path),
            )
            n_dyn = sum(1 for r in events if not r.is_static)
            if n_dyn < min_dynamic_events:
                continue
            self.subjects.append(sid)
            self.subject_events[sid] = events

    def __len__(self) -> int:
        return len(self.subjects)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sid = self.subjects[idx]
        records = self.subject_events[sid]
        if self.max_events_per_subject is not None:
            records = records[: self.max_events_per_subject]

        loaded_events: list[dict[str, Any]] = []
        for rec in records:
            payload = torch.load(rec.abs_path, map_location="cpu", weights_only=self.weights_only)
            days_tensor = (
                payload["days_from_t0"]
                if isinstance(payload, dict) and isinstance(payload.get("days_from_t0"), torch.Tensor)
                else torch.tensor(rec.days_from_t0, dtype=torch.float32)
            )
            loaded_events.append(
                {
                    "modality": rec.modality,
                    "is_static": rec.is_static,
                    "acq_date_iso": rec.acq_date_iso,
                    "days_from_t0": days_tensor,
                    "rel_path": rec.rel_path,
                    "payload": payload,
                }
            )

        timeline = read_subject_timeline(self.dataset, "3_tensor", sid) or {}
        sample: dict[str, Any] = {
            "dataset": self.dataset,
            "subject_id": sid,
            "t0_iso": timeline.get("t0_iso") or (records[0].t0_iso if records else None),
            "static_covariates": timeline.get("static_covariates", {}),
            "censoring": timeline.get("censoring", {}),
            "events": loaded_events,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


class LongitudinalPairDataset(Dataset[dict[str, Any]]):
    """
    Temporal pair Dataset for JEPA world-model training: yields `(context_event,
    target_event, delta_days)` pairs within the same subject satisfying
    `min_delta_days <= (t_target - t_context) <= max_delta_days`.
    """

    def __init__(
        self,
        dataset: str,
        tier_root: Path | None = None,
        index_source: IndexSource = "auto",
        context_modalities: Sequence[str] = ("im", "ehr_txt", "ehr_tab"),
        target_modalities: Sequence[str] = ("im", "ehr_txt", "ehr_tab"),
        subject_ids: Iterable[str] | None = None,
        min_delta_days: float = 0.0,
        max_delta_days: float = 3650.0,
        allow_same_event: bool = False,
        weights_only: bool = True,
    ) -> None:
        self.dataset = dataset
        self.tier_root = (
            tier_root.resolve() if tier_root is not None else get_tier_dir(dataset, "3_tensor")
        )
        self.weights_only = weights_only

        ctx_mods = set(context_modalities)
        tgt_mods = set(target_modalities)
        allowed_sids = {str(s) for s in subject_ids} if subject_ids is not None else None

        all_records, self.resolved_index_source = resolve_tensor_records(
            dataset=dataset,
            tier_root=self.tier_root,
            index_source=index_source,
        )

        by_subject: dict[str, list[TensorEventRecord]] = {}
        static_by_subject: dict[str, list[TensorEventRecord]] = {}
        for rec in all_records:
            if allowed_sids is not None and rec.subject_id not in allowed_sids:
                continue
            if rec.is_static:
                static_by_subject.setdefault(rec.subject_id, []).append(rec)
            elif rec.modality in (ctx_mods | tgt_mods):
                by_subject.setdefault(rec.subject_id, []).append(rec)

        self.static_by_subject = static_by_subject
        self.pairs: list[tuple[TensorEventRecord, TensorEventRecord, float]] = []

        for sid in sorted(by_subject):
            events = sorted(by_subject[sid], key=lambda r: (r.days_from_t0, r.rel_path))
            for i, ctx in enumerate(events):
                if ctx.modality not in ctx_mods:
                    continue
                for j, tgt in enumerate(events):
                    if tgt.modality not in tgt_mods:
                        continue
                    if i == j and not allow_same_event:
                        continue
                    delta = tgt.days_from_t0 - ctx.days_from_t0
                    if min_delta_days <= delta <= max_delta_days:
                        self.pairs.append((ctx, tgt, delta))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ctx_rec, tgt_rec, delta_days = self.pairs[idx]
        ctx_payload = torch.load(ctx_rec.abs_path, map_location="cpu", weights_only=self.weights_only)
        tgt_payload = torch.load(tgt_rec.abs_path, map_location="cpu", weights_only=self.weights_only)

        static_payloads: dict[str, Any] = {}
        for s_rec in self.static_by_subject.get(ctx_rec.subject_id, []):
            static_payloads[s_rec.modality] = torch.load(
                s_rec.abs_path, map_location="cpu", weights_only=self.weights_only
            )

        return {
            "dataset": self.dataset,
            "subject_id": ctx_rec.subject_id,
            "context_modality": ctx_rec.modality,
            "target_modality": tgt_rec.modality,
            "t_context_days": torch.tensor(ctx_rec.days_from_t0, dtype=torch.float32),
            "t_target_days": torch.tensor(tgt_rec.days_from_t0, dtype=torch.float32),
            "delta_days": torch.tensor(delta_days, dtype=torch.float32),
            "context": ctx_payload,
            "target": tgt_payload,
            "static": static_payloads,
        }