"""
mulbio/data/dataset.py

Longitudinal multimodal PyTorch Datasets for Tier-3 `.pt` tensors:
    datasets/<dataset>/3_tensor/<subject_id>/<modality>/*.pt
    datasets/<dataset>/3_tensor/<subject_id>/im/<body_part>/*.pt

Supports both single-cohort (`dataset="oasis"`) and multi-cohort pooled training
(`dataset=["adni", "oasis", "abide", "openneuro"]` or `"adni+oasis+abide+openneuro"`),
with interchangeable indexing backends (`"auto"`, `"parquet"`, `"csv"`, `"scan"`).
"""

from __future__ import annotations

import contextlib as _contextlib
import csv
import json
import os as _os
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from pathlib import Path as _Path
from typing import Any, Literal

import torch
from torch.utils.data import Dataset

from mulbio.data.imaging import (
    DEFAULT_IMAGING_BODY_PART,
    extract_im_body_part,
)
from mulbio.data.utils import (
    SPAN_PREFIX_RE,
    TEMPORAL_PREFIX_RE,
    VALID_MODALITIES,
    compute_days_from_t0,
    format_dataset_label,
    get_tier_dir,
    parse_dataset_list,
    read_subject_timeline,
)


def _iter_files_recursive(root_dir: _Path) -> list[_Path]:
    """Recursively list files inside a modality directory (supporting `im/<body_part>/*`)."""
    if not root_dir.is_dir():
        return []
    return sorted(
        p
        for p in root_dir.rglob("*")
        if p.is_file() and not p.name.startswith((".", ".tmp_"))
    )


@_contextlib.contextmanager
def _scandir_recursive_files(root_dir: _os.PathLike[str] | str):
    """Recursive `os.scandir` file iterator preserving `os.DirEntry` objects across `im/<body_part>/`."""

    def _walk(d: _os.PathLike[str] | str):
        with _os.scandir(d) as scan_it:
            entries = sorted(scan_it, key=lambda e: e.name)
        for ent in entries:
            if ent.name.startswith((".", ".tmp_")):
                continue
            if ent.is_dir(follow_symlinks=False):
                yield from _walk(ent.path)
            else:
                yield ent

    yield _walk(root_dir)


def _matches_modality_filter(modality: str, rel_path: str, allowed: object) -> bool:
    if not allowed:
        return True
    allowed_set = {str(m) for m in allowed}  # type: ignore[attr-defined]
    if modality in allowed_set:
        return True
    if modality == "im":
        bp = extract_im_body_part(rel_path, default=DEFAULT_IMAGING_BODY_PART)
        return f"im/{bp}" in allowed_set
    return False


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

    def __post_init__(self) -> None:
        if (
            getattr(self, "modality", None) == "im"
            and hasattr(self, "abs_path")
            and hasattr(self, "rel_path")
        ):
            ap = _Path(self.abs_path)
            if not ap.exists() and ap.parent.name == "im":
                cand = ap.parent / DEFAULT_IMAGING_BODY_PART / ap.name
                if cand.exists():
                    object.__setattr__(self, "abs_path", cand)
                    ap = cand
            if ap.parent.parent.name == "im":
                bp = ap.parent.name
                rp_parts = [
                    x for x in str(self.rel_path).replace("\\\\", "/").split("/") if x
                ]
                if len(rp_parts) == 2 and rp_parts[0] == "im":
                    object.__setattr__(self, "rel_path", f"im/{bp}/{ap.name}")
                elif len(rp_parts) == 3 and rp_parts[1] == "im":
                    object.__setattr__(
                        self, "rel_path", f"{rp_parts[0]}/im/{bp}/{ap.name}"
                    )

    @property
    def body_part(self) -> str | None:
        if self.modality != "im":
            return None
        return extract_im_body_part(self.rel_path, default=DEFAULT_IMAGING_BODY_PART)

    @property
    def sub_modality(self) -> str:
        bp = self.body_part
        return f"im/{bp}" if bp else self.modality


# ---------------------------------------------------------------------------
# Interchangeable Index Loaders (Parquet / Stdlib CSV / Live Directory Scan)
# ---------------------------------------------------------------------------


def _load_records_from_parquet(
    tier_root: Path, dataset: str
) -> list[TensorEventRecord]:
    parquet_path = tier_root / "manifest.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet manifest not found: {parquet_path}")

    import pandas as pd

    df = pd.read_parquet(parquet_path)
    records: list[TensorEventRecord] = []
    for row in df.to_dict(orient="records"):
        rel_path = str(row["rel_path"])
        days_raw = row.get("days_from_t0")
        days_val = (
            0.0 if days_raw is None or (days_raw != days_raw) else float(days_raw)
        )
        t0_val = row.get("t0_iso")
        acq_val = row.get("acq_date_iso")
        records.append(
            TensorEventRecord(
                dataset=str(row.get("dataset") or dataset),
                subject_id=str(row["subject_id"]),
                modality=str(row["modality"]),
                t0_iso=str(t0_val) if isinstance(t0_val, str) and t0_val else None,
                acq_date_iso=(
                    str(acq_val) if isinstance(acq_val, str) and acq_val else None
                ),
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
    with open(csv_path, newline="", encoding="utf-8") as f:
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


def _read_local_or_tier_timeline(
    dataset: str, sid: str, subj_dir: Path | None = None
) -> dict[str, Any]:
    if subj_dir is not None:
        local_tl = subj_dir / "subject_timeline.json"
        if local_tl.is_file():
            try:
                data = json.loads(local_tl.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return read_subject_timeline(dataset, "3_tensor", sid) or {}


def _scan_records_from_dirs(tier_root: Path, dataset: str) -> list[TensorEventRecord]:
    """Walk `3_tensor/<subject_id>/<modality>/**/*.pt` directly with zero manifest files."""
    records: list[TensorEventRecord] = []
    if not tier_root.is_dir():
        return records

    for subj_dir in sorted(tier_root.iterdir()):
        if not subj_dir.is_dir() or subj_dir.name.startswith("."):
            continue
        sid = subj_dir.name
        tl = _read_local_or_tier_timeline(dataset, sid, subj_dir)
        t0_iso = tl.get("t0_iso") if isinstance(tl.get("t0_iso"), str) else None

        for mod in sorted(VALID_MODALITIES):
            mod_dir = subj_dir / mod
            if not mod_dir.is_dir():
                continue
            for pt_file in sorted(mod_dir.rglob("*.pt")):
                if pt_file.name.startswith((".", ".tmp_")):
                    continue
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
                    days_val = (
                        round(compute_days_from_t0(acq_iso, t0_iso), 6)
                        if t0_iso
                        else 0.0
                    )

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


def _resolve_single_cohort_tier_root(
    cohort: str,
    tier_root: Path | Mapping[str, Path] | None,
    is_multi: bool,
) -> Path:
    if isinstance(tier_root, Mapping):
        if cohort in tier_root:
            return Path(tier_root[cohort]).resolve()
        return get_tier_dir(cohort, "3_tensor").resolve()
    if isinstance(tier_root, Path):
        tr = tier_root.resolve()
        if not is_multi:
            return tr
        if (tr / cohort / "3_tensor").is_dir():
            return (tr / cohort / "3_tensor").resolve()
        if (tr / cohort).is_dir():
            return (tr / cohort).resolve()
        if tr.name == "3_tensor" and len(tr.parents) >= 2:
            return (tr.parents[1] / cohort / "3_tensor").resolve()
        return (tr / cohort).resolve()
    return get_tier_dir(cohort, "3_tensor").resolve()


def _resolve_single_cohort_records(
    cohort: str,
    root: Path,
    index_source: IndexSource,
) -> tuple[list[TensorEventRecord], str]:
    if index_source == "parquet":
        return _load_records_from_parquet(root, cohort), "parquet"
    if index_source == "csv":
        return _load_records_from_csv(root, cohort), "csv"
    if index_source == "scan":
        return _scan_records_from_dirs(root, cohort), "scan"
    if index_source != "auto":
        raise ValueError(
            f"Invalid index_source={index_source!r}; expected auto/parquet/csv/scan."
        )

    parquet_path = root / "manifest.parquet"
    if parquet_path.is_file():
        try:
            return _load_records_from_parquet(root, cohort), "parquet"
        except ImportError:
            pass

    csv_path = root / "manifest.csv"
    if csv_path.is_file():
        return _load_records_from_csv(root, cohort), "csv"

    return _scan_records_from_dirs(root, cohort), "scan"


def resolve_tensor_records(
    dataset: str | Sequence[str],
    tier_root: Path | Mapping[str, Path] | None = None,
    index_source: IndexSource = "auto",
) -> tuple[list[TensorEventRecord], str]:
    """
    Load Tier-3 tensor index records for one cohort or a multi-cohort pool,
    returning `(records, resolved_backend_name)`. When pooling >= 2 cohorts,
    `record.subject_id` is namespaced as `<cohort>:<subject_id>`.
    """
    cohorts = parse_dataset_list(dataset)
    if len(cohorts) == 1:
        c = cohorts[0]
        root = _resolve_single_cohort_tier_root(c, tier_root, is_multi=False)
        return _resolve_single_cohort_records(c, root, index_source)

    pooled_records: list[TensorEventRecord] = []
    backends: list[str] = []
    for c in cohorts:
        c_root = _resolve_single_cohort_tier_root(c, tier_root, is_multi=True)
        if not c_root.is_dir() and index_source in ("auto", "scan"):
            continue
        c_recs, b_name = _resolve_single_cohort_records(c, c_root, index_source)
        if c_recs:
            backends.append(b_name)
        prefix = f"{c}:"
        for rec in c_recs:
            ns_sid = (
                rec.subject_id
                if rec.subject_id.startswith(prefix)
                else f"{prefix}{rec.subject_id}"
            )
            pooled_records.append(replace(rec, dataset=c, subject_id=ns_sid))

    resolved_backend = "+".join(dict.fromkeys(backends)) if backends else "scan"
    return pooled_records, resolved_backend


def _subject_matches_whitelist(
    rec: TensorEventRecord, allowed_sids: set[str], has_prefixed: bool
) -> bool:
    if rec.subject_id in allowed_sids:
        return True
    raw_sid = (
        rec.subject_id.split(":", 1)[1] if ":" in rec.subject_id else rec.subject_id
    )
    if f"{rec.dataset}:{raw_sid}" in allowed_sids:
        return True
    if not has_prefixed and raw_sid in allowed_sids:
        return True
    return False


def _find_subject_dir_from_record(rec: TensorEventRecord) -> Path | None:
    p = rec.abs_path.parent
    if p.parent.name == "im":
        return p.parent.parent
    return p.parent


# ---------------------------------------------------------------------------
# PyTorch Longitudinal Datasets
# ---------------------------------------------------------------------------


class LongitudinalSubjectDataset(Dataset[dict[str, Any]]):
    """
    Subject-level longitudinal Dataset supporting single or pooled cohorts.
    Each item corresponds to one `subject_id` and loads chronologically sorted `.pt` events.
    """

    def __init__(
        self,
        dataset: str | Sequence[str],
        tier_root: Path | Mapping[str, Path] | None = None,
        index_source: IndexSource = "auto",
        modalities: Iterable[str] | None = None,
        subject_ids: Iterable[str] | None = None,
        min_dynamic_events: int = 1,
        max_events_per_subject: int | None = None,
        weights_only: bool = True,
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        _preloaded_events: dict[str, list[TensorEventRecord]] | None = None,
        _resolved_source: str | None = None,
    ) -> None:
        self.cohorts = parse_dataset_list(dataset)
        self.is_multi_cohort = len(self.cohorts) > 1
        self.dataset = format_dataset_label(self.cohorts)
        if isinstance(tier_root, Path):
            self.tier_root = tier_root.resolve()
        elif self.is_multi_cohort:
            self.tier_root = get_tier_dir(self.cohorts[0], "3_tensor").parents[1]
        else:
            self.tier_root = get_tier_dir(self.cohorts[0], "3_tensor")

        self.max_events_per_subject = max_events_per_subject
        self.weights_only = weights_only
        self.transform = transform

        self.subjects: list[str] = []
        self.subject_events: dict[str, list[TensorEventRecord]] = {}
        if _preloaded_events is not None:
            self.resolved_index_source = _resolved_source or "scan"
            self.subjects = sorted(_preloaded_events.keys())
            self.subject_events = {
                sid: list(_preloaded_events[sid]) for sid in self.subjects
            }
            return

        allowed_mods = (
            set(modalities) if modalities is not None else set(VALID_MODALITIES)
        )
        allowed_sids = (
            {str(s) for s in subject_ids} if subject_ids is not None else None
        )
        has_prefixed = bool(allowed_sids and any(":" in s for s in allowed_sids))

        all_records, self.resolved_index_source = resolve_tensor_records(
            dataset=self.cohorts if self.is_multi_cohort else self.cohorts[0],
            tier_root=tier_root,
            index_source=index_source,
        )

        by_subject: dict[str, list[TensorEventRecord]] = {}
        for rec in all_records:
            if not _matches_modality_filter(rec.modality, rec.rel_path, allowed_mods):
                continue
            if allowed_sids is not None and not _subject_matches_whitelist(
                rec, allowed_sids, has_prefixed
            ):
                continue
            by_subject.setdefault(rec.subject_id, []).append(rec)

        self.subjects = []
        self.subject_events = {}

        for sid in sorted(by_subject):
            events = sorted(
                by_subject[sid],
                key=lambda r: (
                    0 if r.is_static else 1,
                    r.days_from_t0,
                    r.modality,
                    r.rel_path,
                ),
            )
            n_dyn = sum(1 for r in events if not r.is_static)
            if n_dyn < min_dynamic_events:
                continue
            self.subjects.append(sid)
            self.subject_events[sid] = events

    @property
    def cohort_subject_counts(self) -> dict[str, int]:
        counts = Counter(
            recs[0].dataset for recs in self.subject_events.values() if recs
        )
        return dict(sorted(counts.items()))

    def __len__(self) -> int:
        return len(self.subjects)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sid = self.subjects[idx]
        records = self.subject_events[sid]
        if (
            self.max_events_per_subject is not None
            and len(records) > self.max_events_per_subject
        ):
            if getattr(self, "is_train", True):
                static_recs = [r for r in records if r.is_static]
                dyn_recs = [r for r in records if not r.is_static]
                quota = max(0, self.max_events_per_subject - len(static_recs))
                by_day: dict[float, list[TensorEventRecord]] = {}
                for r in dyn_recs:
                    by_day.setdefault(round(r.days_from_t0, 2), []).append(r)
                chosen_days = random.sample(
                    list(by_day.keys()), k=min(quota, len(by_day))
                )
                sampled_dyn = [random.choice(by_day[d]) for d in sorted(chosen_days)]
                records = static_recs + sampled_dyn
            else:
                records = records[: self.max_events_per_subject]

        loaded_events: list[dict[str, Any]] = []
        for rec in records:
            payload = torch.load(
                rec.abs_path, map_location="cpu", weights_only=self.weights_only
            )
            days_tensor = (
                payload["days_from_t0"]
                if isinstance(payload, dict)
                and isinstance(payload.get("days_from_t0"), torch.Tensor)
                else torch.tensor(rec.days_from_t0, dtype=torch.float32)
            )
            loaded_events.append(
                {
                    "modality": rec.modality,
                    "body_part": rec.body_part,
                    "is_static": rec.is_static,
                    "acq_date_iso": rec.acq_date_iso,
                    "days_from_t0": days_tensor,
                    "rel_path": rec.rel_path,
                    "payload": payload,
                }
            )

        rec_dataset = records[0].dataset if records else self.cohorts[0]
        raw_sid = sid.split(":", 1)[1] if (self.is_multi_cohort and ":" in sid) else sid
        subj_dir = _find_subject_dir_from_record(records[0]) if records else None
        timeline = _read_local_or_tier_timeline(rec_dataset, raw_sid, subj_dir)

        sample: dict[str, Any] = {
            "dataset": rec_dataset,
            "subject_id": sid,
            "t0_iso": timeline.get("t0_iso")
            or (records[0].t0_iso if records else None),
            "static_covariates": timeline.get("static_covariates", {}),
            "censoring": timeline.get("censoring", {}),
            "events": loaded_events,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


class LongitudinalPairDataset(Dataset[dict[str, Any]]):
    """
    Temporal pair Dataset for JEPA world-model training across one or multiple cohorts:
    yields intra-subject `(context_event, target_event, delta_days)` pairs satisfying
    `min_delta_days <= (t_target - t_context) <= max_delta_days`.
    """

    def __init__(
        self,
        dataset: str | Sequence[str],
        tier_root: Path | Mapping[str, Path] | None = None,
        index_source: IndexSource = "auto",
        context_modalities: Sequence[str] = ("im", "ehr_txt", "ehr_tab"),
        target_modalities: Sequence[str] = ("im", "ehr_txt", "ehr_tab"),
        subject_ids: Iterable[str] | None = None,
        min_delta_days: float = 0.0,
        max_delta_days: float = 3650.0,
        allow_same_event: bool = False,
        weights_only: bool = True,
    ) -> None:
        self.cohorts = parse_dataset_list(dataset)
        self.is_multi_cohort = len(self.cohorts) > 1
        self.dataset = format_dataset_label(self.cohorts)
        if isinstance(tier_root, Path):
            self.tier_root = tier_root.resolve()
        elif self.is_multi_cohort:
            self.tier_root = get_tier_dir(self.cohorts[0], "3_tensor").parents[1]
        else:
            self.tier_root = get_tier_dir(self.cohorts[0], "3_tensor")
        self.weights_only = weights_only

        ctx_mods = set(context_modalities)
        tgt_mods = set(target_modalities)
        allowed_sids = (
            {str(s) for s in subject_ids} if subject_ids is not None else None
        )
        has_prefixed = bool(allowed_sids and any(":" in s for s in allowed_sids))

        all_records, self.resolved_index_source = resolve_tensor_records(
            dataset=self.cohorts if self.is_multi_cohort else self.cohorts[0],
            tier_root=tier_root,
            index_source=index_source,
        )

        by_subject: dict[str, list[TensorEventRecord]] = {}
        static_by_subject: dict[str, list[TensorEventRecord]] = {}
        for rec in all_records:
            if allowed_sids is not None and not _subject_matches_whitelist(
                rec, allowed_sids, has_prefixed
            ):
                continue
            if rec.is_static:
                static_by_subject.setdefault(rec.subject_id, []).append(rec)
            elif _matches_modality_filter(
                rec.modality, rec.rel_path, ctx_mods | tgt_mods
            ):
                by_subject.setdefault(rec.subject_id, []).append(rec)

        self.static_by_subject = static_by_subject
        self.pairs: list[tuple[TensorEventRecord, TensorEventRecord, float]] = []

        for sid in sorted(by_subject):
            events = sorted(by_subject[sid], key=lambda r: (r.days_from_t0, r.rel_path))
            for i, ctx in enumerate(events):
                if not _matches_modality_filter(ctx.modality, ctx.rel_path, ctx_mods):
                    continue
                for j, tgt in enumerate(events):
                    if not _matches_modality_filter(
                        tgt.modality, tgt.rel_path, tgt_mods
                    ):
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
        ctx_payload = torch.load(
            ctx_rec.abs_path, map_location="cpu", weights_only=self.weights_only
        )
        tgt_payload = torch.load(
            tgt_rec.abs_path, map_location="cpu", weights_only=self.weights_only
        )

        static_payloads: dict[str, Any] = {}
        for s_rec in self.static_by_subject.get(ctx_rec.subject_id, []):
            static_payloads[s_rec.modality] = torch.load(
                s_rec.abs_path, map_location="cpu", weights_only=self.weights_only
            )

        return {
            "dataset": ctx_rec.dataset,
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


class VisitViewDataset(Dataset[dict[str, Any]]):
    """
    Groups dynamic subject records per `(subject_id, modality, body_part)` into visit windows
    (`visit_window_days`). Supports three `sample_unit` modes:
      - `"visit"`   : uniform marginal weight per clinical visit bucket.
      - `"subject"` : uniform marginal weight per subject (balances dense vs. sparse longitudinal subjects).
      - `"cohort"`  : during training, draws uniformly across active cohorts first, then subjects -> visits
                      (prevents large cohorts from drowning out smaller cohorts in multi-cohort pools).
    """

    def __init__(
        self,
        dataset: str | Sequence[str],
        subject_events: dict[str, list[TensorEventRecord]],
        *,
        visit_window_days: float = 7.0,
        sample_unit: Literal["visit", "subject", "cohort"] = "visit",
        is_train: bool = True,
        weights_only: bool = True,
        resolved_index_source: str = "auto",
        transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.dataset = format_dataset_label(dataset)
        self.visit_window_days = float(visit_window_days)
        self.sample_unit = sample_unit
        self.is_train = is_train
        self.weights_only = weights_only
        self.resolved_index_source = resolved_index_source
        self.transform = transform

        self.visit_buckets: list[
            tuple[str, str, float, tuple[TensorEventRecord, ...]]
        ] = []
        self.buckets_by_subject: dict[str, list[int]] = {}
        self.subjects_by_cohort: dict[str, list[str]] = {}

        for sid in sorted(subject_events):
            by_mod: dict[tuple[str, str | None], list[TensorEventRecord]] = {}
            for rec in subject_events[sid]:
                if not rec.is_static:
                    by_mod.setdefault((rec.modality, rec.body_part), []).append(rec)

            for mod_key in sorted(by_mod, key=lambda k: (k[0], k[1] or "")):
                mod = mod_key[0]
                evs = sorted(
                    by_mod[mod_key], key=lambda r: (r.days_from_t0, r.rel_path)
                )
                cur_bucket: list[TensorEventRecord] = []
                anchor_day = 0.0
                for rec in evs:
                    if not cur_bucket:
                        cur_bucket = [rec]
                        anchor_day = rec.days_from_t0
                    elif (rec.days_from_t0 - anchor_day) <= self.visit_window_days:
                        cur_bucket.append(rec)
                    else:
                        b_idx = len(self.visit_buckets)
                        self.visit_buckets.append(
                            (sid, mod, anchor_day, tuple(cur_bucket))
                        )
                        self.buckets_by_subject.setdefault(sid, []).append(b_idx)
                        cur_bucket = [rec]
                        anchor_day = rec.days_from_t0
                if cur_bucket:
                    b_idx = len(self.visit_buckets)
                    self.visit_buckets.append((sid, mod, anchor_day, tuple(cur_bucket)))
                    self.buckets_by_subject.setdefault(sid, []).append(b_idx)

            if sid in self.buckets_by_subject and subject_events[sid]:
                c_name = subject_events[sid][0].dataset
                self.subjects_by_cohort.setdefault(c_name, []).append(sid)

        self.subjects = sorted(self.buckets_by_subject)
        self.active_cohorts = sorted(self.subjects_by_cohort)
        self.num_good_view_visits = sum(
            1 for _, _, _, recs in self.visit_buckets if len(recs) >= 2
        )
        total_v = len(self.visit_buckets)
        self.good_view_fraction = (
            (self.num_good_view_visits / total_v) if total_v > 0 else 0.0
        )

    @classmethod
    def from_subject_dataset(
        cls,
        subj_ds: LongitudinalSubjectDataset,
        *,
        visit_window_days: float = 7.0,
        sample_unit: Literal["visit", "subject", "cohort"] = "visit",
        is_train: bool = True,
    ) -> VisitViewDataset:
        filtered = {sid: subj_ds.subject_events[sid] for sid in subj_ds.subjects}
        return cls(
            dataset=subj_ds.dataset,
            subject_events=filtered,
            visit_window_days=visit_window_days,
            sample_unit=sample_unit,
            is_train=is_train,
            weights_only=subj_ds.weights_only,
            resolved_index_source=subj_ds.resolved_index_source,
        )

    def __len__(self) -> int:
        if self.sample_unit in ("subject", "cohort"):
            return len(self.subjects)
        return len(self.visit_buckets)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.sample_unit == "cohort" and self.is_train and self.active_cohorts:
            chosen_cohort = random.choice(self.active_cohorts)
            sid = random.choice(self.subjects_by_cohort[chosen_cohort])
            b_idx = random.choice(self.buckets_by_subject[sid])
        elif self.sample_unit in ("subject", "cohort"):
            sid = self.subjects[idx]
            cand_indices = self.buckets_by_subject[sid]
            b_idx = random.choice(cand_indices) if self.is_train else cand_indices[0]
        else:
            b_idx = idx

        sid, mod, visit_day, recs = self.visit_buckets[b_idx]
        is_good = len(recs) >= 2

        if is_good:
            if self.is_train:
                rec1, rec2 = random.sample(recs, 2)
            else:
                rec1, rec2 = recs[0], recs[1]
            payload1 = torch.load(
                rec1.abs_path, map_location="cpu", weights_only=self.weights_only
            )
            payload2 = torch.load(
                rec2.abs_path, map_location="cpu", weights_only=self.weights_only
            )
        else:
            rec1 = recs[0]
            payload1 = torch.load(
                rec1.abs_path, map_location="cpu", weights_only=self.weights_only
            )
            payload2 = payload1

        item: dict[str, Any] = {
            "dataset": recs[0].dataset if recs else self.dataset,
            "subject_id": sid,
            "modality": mod,
            "visit_day": torch.tensor(visit_day, dtype=torch.float32),
            "is_good_view": torch.tensor(is_good, dtype=torch.bool),
            "view1": payload1,
            "view2": payload2,
        }
        if self.transform is not None:
            item = self.transform(item)
        return item
