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

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    digest = hashlib.sha256(f"{seed}:{dataset}:{subject_id}".encode()).hexdigest()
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


# --- Compound `im/<body_part>` & Multi-Cohort Stratified Split Support ---
# Imported here rather than at module scope to avoid a circular import with
# `mulbio.data.dataset`, which imports helpers from this module.
import inspect as _sp_inspect  # noqa: E402
import json as _sp_json  # noqa: E402
from collections.abc import Mapping as _sp_Mapping  # noqa: E402
from dataclasses import replace as _sp_replace  # noqa: E402
from pathlib import Path as _sp_Path  # noqa: E402

from mulbio.data.dataset import (  # noqa: E402
    LongitudinalSubjectDataset as _sp_LongitudinalSubjectDataset,
)
from mulbio.data.dataset import (  # noqa: E402
    TensorEventRecord as _sp_TensorEventRecord,
)
from mulbio.data.dataset import (  # noqa: E402
    _matches_modality_filter as _sp_matches_modality_filter,
)
from mulbio.data.dataset import (  # noqa: E402
    _resolve_single_cohort_tier_root as _sp_resolve_cohort_root,
)
from mulbio.data.utils import (  # noqa: E402
    get_tier_dir as _sp_get_tier_dir,
)
from mulbio.data.utils import (  # noqa: E402
    parse_dataset_list as _sp_parse_dataset_list,
)

if not getattr(build_subject_dataset_splits, "_multi_cohort_splits_wrapped", False):
    _orig_build_subject_dataset_splits = build_subject_dataset_splits
    _orig_splits_sig = _sp_inspect.signature(_orig_build_subject_dataset_splits)
    _HAS_VAR_KW = any(
        p.kind == _sp_inspect.Parameter.VAR_KEYWORD
        for p in _orig_splits_sig.parameters.values()
    )
    _VAR_KW_NAMES = {
        name for name, p in _orig_splits_sig.parameters.items()
        if p.kind == _sp_inspect.Parameter.VAR_KEYWORD
    }

    def _unpack_splits_call_args(*args, **kwargs) -> dict:
        bound = _orig_splits_sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        flat: dict = {}
        for name, param in _orig_splits_sig.parameters.items():
            if name not in bound.arguments:
                continue
            val = bound.arguments[name]
            if param.kind == _sp_inspect.Parameter.VAR_KEYWORD:
                if isinstance(val, dict):
                    flat.update(val)
            else:
                flat[name] = val
        return flat

    def _invoke_orig_splits(flat_args: dict):
        pos_args: list = []
        kw_args: dict = {}
        explicit_names: set[str] = set()
        for name, param in _orig_splits_sig.parameters.items():
            if param.kind == _sp_inspect.Parameter.POSITIONAL_ONLY:
                explicit_names.add(name)
                pos_args.append(flat_args[name])
            elif param.kind == _sp_inspect.Parameter.VAR_POSITIONAL:
                explicit_names.add(name)
                pos_args.extend(flat_args.get(name, ()))
            elif param.kind == _sp_inspect.Parameter.VAR_KEYWORD:
                continue
            else:
                explicit_names.add(name)
                if name in flat_args:
                    kw_args[name] = flat_args[name]
        if _HAS_VAR_KW:
            for k, v in flat_args.items():
                if k not in explicit_names and k not in _VAR_KW_NAMES:
                    kw_args[k] = v
        return _orig_build_subject_dataset_splits(*pos_args, **kw_args)

    def _run_single_cohort_splits(cohort: str, c_root: _sp_Path | None, bound_args: dict):
        call_args = dict(bound_args)
        call_args["dataset"] = cohort
        call_args["tier_root"] = c_root

        if c_root is not None and call_args.get("split_file") is None and "split_file" in _orig_splits_sig.parameters:
            default_t3 = _sp_get_tier_dir(cohort, "3_tensor").resolve()
            if c_root.resolve() != default_t3:
                seed_val = call_args.get("seed", 42)
                call_args["split_file"] = c_root.resolve() / f"splits_seed{seed_val}.json"

        req_mods = call_args.get("modalities")
        has_sub_mod = req_mods is not None and any("/" in str(m) for m in req_mods)
        req_list = [str(m) for m in req_mods] if req_mods is not None else None
        if has_sub_mod and req_list is not None:
            call_args["modalities"] = list(dict.fromkeys(m.split("/", 1)[0] for m in req_list))

        splits, assignment = _invoke_orig_splits(call_args)

        if has_sub_mod and req_list is not None:
            min_dyn = int(call_args.get("min_dynamic_events", 1))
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

    def _fallback_small_cohort_splits(cohort: str, c_root: _sp_Path, bound_args: dict):
        # Gracefully split a 1- or 2-subject smoke cohort without failing pooled pretraining
        full_ds = _sp_LongitudinalSubjectDataset(
            dataset=cohort,
            tier_root=c_root,
            index_source=bound_args.get("index_source", "auto"),
            modalities=bound_args.get("modalities"),
            min_dynamic_events=int(bound_args.get("min_dynamic_events", 1)),
            max_events_per_subject=bound_args.get("max_events_per_subject"),
            weights_only=bool(bound_args.get("weights_only", True)),
            transform=bound_args.get("transform"),
        )
        sids = list(full_ds.subjects)
        assign = {"train": sids[:1], "val": sids[1:2], "test": sids[2:]}
        out_splits = {}
        for sp_name, sp_sids in assign.items():
            ev_map = {s: full_ds.subject_events[s] for s in sp_sids}
            ds_sp = _sp_LongitudinalSubjectDataset(
                dataset=cohort,
                tier_root=c_root,
                max_events_per_subject=full_ds.max_events_per_subject,
                weights_only=full_ds.weights_only,
                transform=full_ds.transform,
                _preloaded_events=ev_map,
                _resolved_source=full_ds.resolved_index_source,
            )
            ds_sp.is_train = (sp_name == "train")
            out_splits[sp_name] = ds_sp
        return out_splits, assign

    def build_subject_dataset_splits(*args, **kwargs):  # type: ignore[no-redef]
        b_args = _unpack_splits_call_args(*args, **kwargs)

        cohorts = _sp_parse_dataset_list(b_args["dataset"])
        if len(cohorts) == 1:
            t_root = b_args.get("tier_root")
            c_root = _sp_Path(t_root).resolve() if isinstance(t_root, (str, _sp_Path)) else None
            return _run_single_cohort_splits(cohorts[0], c_root, b_args)

        raw_tier_root = b_args.get("tier_root")
        pooled_split_file = _sp_Path(b_args["split_file"]) if b_args.get("split_file") is not None else None

        saved_lookup: dict[str, str] = {}
        if pooled_split_file is not None and pooled_split_file.is_file():
            try:
                saved_obj = _sp_json.loads(pooled_split_file.read_text(encoding="utf-8"))
                if isinstance(saved_obj, dict):
                    for sp_k in ("train", "val", "test"):
                        for sid_k in saved_obj.get(sp_k, []):
                            saved_lookup[str(sid_k)] = sp_k
            except Exception:
                saved_lookup = {}

        merged_events: dict[str, dict[str, list[_sp_TensorEventRecord]]] = {
            "train": {},
            "val": {},
            "test": {},
        }
        resolved_sources: list[str] = []

        for c in cohorts:
            c_root = _sp_resolve_cohort_root(c, raw_tier_root, is_multi=True)
            if not c_root.is_dir():
                continue
            per_cohort_args = dict(b_args)
            per_cohort_args["split_file"] = None
            try:
                c_splits, _ = _run_single_cohort_splits(c, c_root, per_cohort_args)
            except (ValueError, FileNotFoundError):
                c_splits, _ = _fallback_small_cohort_splits(c, c_root, per_cohort_args)

            for sp_name, ds in c_splits.items():
                if ds.subjects:
                    resolved_sources.append(ds.resolved_index_source)
                for raw_sid, evs in ds.subject_events.items():
                    ns_sid = raw_sid if raw_sid.startswith(f"{c}:") else f"{c}:{raw_sid}"
                    target_sp = saved_lookup.get(ns_sid, sp_name)
                    ns_evs = [_sp_replace(r, dataset=c, subject_id=ns_sid) for r in evs]
                    merged_events[target_sp][ns_sid] = ns_evs

        total_subjects = sum(len(m) for m in merged_events.values())
        if total_subjects == 0:
            raise FileNotFoundError(
                f"Pooled cohorts {cohorts} yielded 0 subjects matching modalities={b_args.get('modalities')!r}."
            )

        pooled_assignment = {
            "cohorts": cohorts,
            "train": sorted(merged_events["train"].keys()),
            "val": sorted(merged_events["val"].keys()),
            "test": sorted(merged_events["test"].keys()),
        }
        if pooled_split_file is not None:
            pooled_split_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_sf = pooled_split_file.parent / f".tmp_{pooled_split_file.name}"
            tmp_sf.write_text(_sp_json.dumps(pooled_assignment, indent=2) + "\n", encoding="utf-8")
            tmp_sf.replace(pooled_split_file)

        src_tag = "+".join(dict.fromkeys(resolved_sources)) if resolved_sources else "scan"
        pooled_splits = {}
        for sp_name in ("train", "val", "test"):
            ds_sp = _sp_LongitudinalSubjectDataset(
                dataset=cohorts,
                tier_root=raw_tier_root if isinstance(raw_tier_root, (_sp_Path, _sp_Mapping)) else None,
                max_events_per_subject=b_args.get("max_events_per_subject"),
                weights_only=bool(b_args.get("weights_only", True)),
                transform=b_args.get("transform"),
                _preloaded_events=merged_events[sp_name],
                _resolved_source=src_tag,
            )
            ds_sp.is_train = (sp_name == "train")
            pooled_splits[sp_name] = ds_sp
        return pooled_splits, pooled_assignment

    build_subject_dataset_splits._multi_cohort_splits_wrapped = True  # type: ignore[attr-defined]
