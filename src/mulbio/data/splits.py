"""
mulbio/data/splits.py

Deterministic, leak-free subject-level train/val/test splitting stratified by
modality coverage (and longitudinal multi-visit status) for MulBio Tier-3 tensors.

Guarantees:
- Every dynamic visit, static tensor, and temporal pair for a given `subject_id`
  is assigned to exactly one split (`train`, `val`, or `test`).
- Stratification buckets subjects by their exact observed modality signature
  (e.g., `ehr_tab+ehr_txt+im` vs. `im`) and multi-visit status (`1` vs. `2+` dynamic
  events) so rare cross-modal or longitudinal cohorts remain proportionally
  represented in validation and test splits.
- Ordering within each stratum uses SHA-256(`seed:dataset:subject_id`), making
  splits reproducible across OSes, Python sessions, and DDP ranks without
  external dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from mulbio.data.dataset import (
    IndexSource,
    LongitudinalPairDataset,
    LongitudinalSubjectDataset,
    TensorEventRecord,
    resolve_tensor_records,
)


@dataclass(frozen=True)
class SubjectSplitAssignment:
    """Subject-level split mapping with stratum diagnostics and persistence."""

    dataset: str
    seed: int
    ratios: tuple[float, float, float]
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]
    stratum_counts: dict[str, dict[str, int]]

    def verify_disjoint(self) -> None:
        """Raise RuntimeError if any subject_id appears in more than one split."""
        s_tr, s_va, s_te = set(self.train), set(self.val), set(self.test)
        overlap = (s_tr & s_va) | (s_tr & s_te) | (s_va & s_te)
        if overlap:
            raise RuntimeError(f"Subject leakage detected across splits: {sorted(overlap)[:10]}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "seed": self.seed,
            "ratios": list(self.ratios),
            "counts": {
                "train": len(self.train),
                "val": len(self.val),
                "test": len(self.test),
                "total": len(self.train) + len(self.val) + len(self.test),
            },
            "stratum_counts": self.stratum_counts,
            "splits": {
                "train": list(self.train),
                "val": list(self.val),
                "test": list(self.test),
            },
        }

    def save_json(self, path: Path) -> Path:
        """Persist exact subject ID lists to JSON so future data additions cannot shift splits."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.parent / f".tmp_{path.name}"
        tmp_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(path)
        return path

    @classmethod
    def load_json(cls, path: Path) -> SubjectSplitAssignment:
        raw = json.loads(path.read_text(encoding="utf-8"))
        ratios_raw = raw.get("ratios", [0.8, 0.1, 0.1])
        splits = raw["splits"]
        inst = cls(
            dataset=str(raw["dataset"]),
            seed=int(raw.get("seed", 0)),
            ratios=(float(ratios_raw[0]), float(ratios_raw[1]), float(ratios_raw[2])),
            train=tuple(str(s) for s in splits["train"]),
            val=tuple(str(s) for s in splits["val"]),
            test=tuple(str(s) for s in splits["test"]),
            stratum_counts=dict(raw.get("stratum_counts", {})),
        )
        inst.verify_disjoint()
        return inst


def _subject_hash_key(seed: int, dataset: str, subject_id: str) -> str:
    digest = hashlib.sha256(f"{seed}:{dataset}:{subject_id}".encode("utf-8")).hexdigest()
    return f"{digest}:{subject_id}"


def _allocate_stratum_counts(
    n: int,
    ratios: tuple[float, float, float],
) -> tuple[int, int, int]:
    """
    Compute integer `(n_train, n_val, n_test)` summing to `n` via largest-remainder
    rounding while prioritizing non-empty `train` for tiny strata (`n == 1` or `2`).
    """
    if n <= 0:
        return (0, 0, 0)
    if n == 1:
        return (1, 0, 0)
    if n == 2:
        if ratios[1] >= ratios[2] and ratios[1] > 0:
            return (1, 1, 0)
        if ratios[2] > 0:
            return (1, 0, 1)
        return (2, 0, 0)

    exact = [n * r for r in ratios]
    floors = [int(math.floor(x)) for x in exact]
    remainder = n - sum(floors)

    # Distribute remaining items to splits with largest fractional parts
    # Tie-break priority: val (1), test (2), train (0) so held-out sets stay populated on small strata
    priority = {1: 0, 2: 1, 0: 2}
    frac_order = sorted(
        range(3),
        key=lambda i: (-(exact[i] - floors[i]), priority[i]),
    )
    for idx in frac_order[:remainder]:
        floors[idx] += 1

    return (floors[0], floors[1], floors[2])


def build_stratified_subject_splits(
    dataset: str,
    tier_root: Path | None = None,
    index_source: IndexSource = "auto",
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    modalities: Iterable[str] | None = None,
    subject_ids: Iterable[str] | None = None,
    min_dynamic_events: int = 1,
    stratify_by_multivisit: bool = True,
    records: Sequence[TensorEventRecord] | None = None,
) -> SubjectSplitAssignment:
    """
    Partition subjects into disjoint `(train, val, test)` ID tuples stratified by
    observed modality combination (e.g. `ehr_txt+im`) and optionally longitudinal
    multi-visit depth (`1_visit` vs. `2+_visits`).
    """
    if len(ratios) != 3 or any(r < 0.0 for r in ratios):
        raise ValueError(f"ratios must be 3 non-negative floats, got {ratios!r}")
    total_r = sum(ratios)
    if total_r <= 0.0:
        raise ValueError("Sum of split ratios must be positive.")
    norm_ratios = (ratios[0] / total_r, ratios[1] / total_r, ratios[2] / total_r)

    if records is None:
        all_records, _ = resolve_tensor_records(
            dataset=dataset,
            tier_root=tier_root,
            index_source=index_source,
        )
    else:
        all_records = list(records)

    allowed_mods = set(modalities) if modalities is not None else None
    allowed_sids = {str(s) for s in subject_ids} if subject_ids is not None else None

    subj_mods: dict[str, set[str]] = {}
    subj_dyn_counts: dict[str, int] = {}

    for rec in all_records:
        if allowed_mods is not None and rec.modality not in allowed_mods:
            continue
        if allowed_sids is not None and rec.subject_id not in allowed_sids:
            continue
        subj_mods.setdefault(rec.subject_id, set()).add(rec.modality)
        if not rec.is_static:
            subj_dyn_counts[rec.subject_id] = subj_dyn_counts.get(rec.subject_id, 0) + 1
        else:
            subj_dyn_counts.setdefault(rec.subject_id, 0)

    # Group eligible subjects into deterministic modality (+ multi-visit) strata
    strata: dict[str, list[str]] = {}
    for sid, mods in subj_mods.items():
        n_dyn = subj_dyn_counts.get(sid, 0)
        if n_dyn < min_dynamic_events:
            continue
        mod_sig = "+".join(sorted(mods))
        if stratify_by_multivisit:
            visit_tag = "multi" if n_dyn >= 2 else "single"
            stratum_key = f"{mod_sig}|visits:{visit_tag}"
        else:
            stratum_key = mod_sig
        strata.setdefault(stratum_key, []).append(sid)

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []
    stratum_counts: dict[str, dict[str, int]] = {}

    for stratum_key in sorted(strata):
        ordered = sorted(
            strata[stratum_key],
            key=lambda sid: _subject_hash_key(seed, dataset, sid),
        )
        n_tr, n_va, n_te = _allocate_stratum_counts(len(ordered), norm_ratios)

        tr_slice = ordered[:n_tr]
        va_slice = ordered[n_tr : n_tr + n_va]
        te_slice = ordered[n_tr + n_va :]

        train_ids.extend(tr_slice)
        val_ids.extend(va_slice)
        test_ids.extend(te_slice)

        stratum_counts[stratum_key] = {
            "total": len(ordered),
            "train": len(tr_slice),
            "val": len(va_slice),
            "test": len(te_slice),
        }

    assignment = SubjectSplitAssignment(
        dataset=dataset,
        seed=seed,
        ratios=norm_ratios,
        train=tuple(sorted(train_ids)),
        val=tuple(sorted(val_ids)),
        test=tuple(sorted(test_ids)),
        stratum_counts=stratum_counts,
    )
    assignment.verify_disjoint()
    return assignment


# ---------------------------------------------------------------------------
# Factory Builders for LongitudinalSubjectDataset & LongitudinalPairDataset
# ---------------------------------------------------------------------------

def build_subject_dataset_splits(
    dataset: str,
    tier_root: Path | None = None,
    index_source: IndexSource = "auto",
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    split_file: Path | None = None,
    modalities: Iterable[str] | None = None,
    min_dynamic_events: int = 1,
    **dataset_kwargs: Any,
) -> tuple[dict[str, LongitudinalSubjectDataset], SubjectSplitAssignment]:
    """
    Build `{"train": ..., "val": ..., "test": ...}` `LongitudinalSubjectDataset`
    instances strictly partitioned by `subject_id`.

    If `split_file` exists, loads frozen subject IDs from disk; if `split_file`
    does not exist yet, computes the stratified split and writes it atomically.
    """
    mod_list = list(modalities) if modalities is not None else None

    if split_file is not None and split_file.is_file():
        assignment = SubjectSplitAssignment.load_json(split_file)
    else:
        assignment = build_stratified_subject_splits(
            dataset=dataset,
            tier_root=tier_root,
            index_source=index_source,
            ratios=ratios,
            seed=seed,
            modalities=mod_list,
            min_dynamic_events=min_dynamic_events,
        )
        if split_file is not None:
            assignment.save_json(split_file)

    split_map = {
        "train": assignment.train,
        "val": assignment.val,
        "test": assignment.test,
    }
    datasets = {
        split_name: LongitudinalSubjectDataset(
            dataset=dataset,
            tier_root=tier_root,
            index_source=index_source,
            modalities=mod_list,
            subject_ids=sids,
            min_dynamic_events=min_dynamic_events,
            **dataset_kwargs,
        )
        for split_name, sids in split_map.items()
    }
    return datasets, assignment


def build_pair_dataset_splits(
    dataset: str,
    tier_root: Path | None = None,
    index_source: IndexSource = "auto",
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    split_file: Path | None = None,
    context_modalities: Sequence[str] = ("im", "ehr_txt", "ehr_tab"),
    target_modalities: Sequence[str] = ("im", "ehr_txt", "ehr_tab"),
    **pair_kwargs: Any,
) -> tuple[dict[str, LongitudinalPairDataset], SubjectSplitAssignment]:
    """
    Build `{"train": ..., "val": ..., "test": ...}` `LongitudinalPairDataset`
    instances using the exact same subject-level partition so temporal pairs
    from a single patient cannot cross train/val/test boundaries.
    """
    active_mods = sorted(set(context_modalities) | set(target_modalities))

    if split_file is not None and split_file.is_file():
        assignment = SubjectSplitAssignment.load_json(split_file)
    else:
        assignment = build_stratified_subject_splits(
            dataset=dataset,
            tier_root=tier_root,
            index_source=index_source,
            ratios=ratios,
            seed=seed,
            modalities=active_mods,
            min_dynamic_events=1,
        )
        if split_file is not None:
            assignment.save_json(split_file)

    split_map = {
        "train": assignment.train,
        "val": assignment.val,
        "test": assignment.test,
    }
    datasets = {
        split_name: LongitudinalPairDataset(
            dataset=dataset,
            tier_root=tier_root,
            index_source=index_source,
            context_modalities=context_modalities,
            target_modalities=target_modalities,
            subject_ids=sids,
            **pair_kwargs,
        )
        for split_name, sids in split_map.items()
    }
    return datasets, assignment


# --- Compound `im/<body_part>` modality filter support ---
import inspect as _sp_inspect
from pathlib import Path as _sp_Path
from mulbio.data.dataset import _matches_modality_filter as _sp_matches_modality_filter
from mulbio.data.utils import get_tier_dir as _sp_get_tier_dir

if not getattr(build_subject_dataset_splits, "_body_part_splits_wrapped_v2", False):
    _orig_build_subject_dataset_splits = build_subject_dataset_splits
    _orig_splits_sig = _sp_inspect.signature(_orig_build_subject_dataset_splits)

    def build_subject_dataset_splits(*args, **kwargs):  # type: ignore[no-redef]
        bound = _orig_splits_sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()

        # Keep custom `tier_root` split files isolated from `datasets/<dataset>/3_tensor/`
        t_root = bound.arguments.get("tier_root")
        s_file = bound.arguments.get("split_file")
        ds_name = bound.arguments.get("dataset")
        if t_root is not None and s_file is None and "split_file" in _orig_splits_sig.parameters:
            t_root_resolved = _sp_Path(t_root).resolve()
            default_t3 = _sp_get_tier_dir(str(ds_name), "3_tensor").resolve()
            if t_root_resolved != default_t3:
                seed_val = bound.arguments.get("seed", 42)
                bound.arguments["split_file"] = t_root_resolved / f"splits_seed{seed_val}.json"

        req_mods = bound.arguments.get("modalities")
        if req_mods is not None and any("/" in str(m) for m in req_mods):
            req_list = [str(m) for m in req_mods]
            base_mods = list(dict.fromkeys(m.split("/", 1)[0] for m in req_list))
            bound.arguments["modalities"] = base_mods
            splits, assignment = _orig_build_subject_dataset_splits(*bound.args, **bound.kwargs)
            min_dyn = int(bound.arguments.get("min_dynamic_events", 1))
            for sp_name, ds in splits.items():
                for sid in list(ds.subject_events.keys()):
                    kept = [
                        r for r in ds.subject_events[sid]
                        if _sp_matches_modality_filter(r.modality, r.rel_path, req_list)
                    ]
                    dyn_n = sum(1 for r in kept if not getattr(r, "is_static", False))
                    if kept and dyn_n >= min_dyn:
                        ds.subject_events[sid] = kept
                    else:
                        del ds.subject_events[sid]
                ds.subjects = [s for s in ds.subjects if s in ds.subject_events]
                if isinstance(assignment, dict) and sp_name in assignment and isinstance(assignment[sp_name], list):
                    assignment[sp_name] = [s for s in assignment[sp_name] if s in ds.subject_events]
            return splits, assignment

        return _orig_build_subject_dataset_splits(*bound.args, **bound.kwargs)

    build_subject_dataset_splits._body_part_splits_wrapped_v2 = True  # type: ignore[attr-defined]
