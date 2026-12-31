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
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mulbio.data.dataset import (
    IndexSource,
    LongitudinalPairDataset,
    LongitudinalSubjectDataset,
    TensorEventRecord,
    resolve_tensor_records,
)
from mulbio.data.official_splits import (
    find_official_split_file,
    has_official_split,
    load_official_assignment,
    official_split_source,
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
    #: `"hash"` for the stratified SHA-256 split, else the cohort's published-split tag
    #: (see `mulbio.data.official_splits.OFFICIAL_SPLIT_SOURCES`). Persisted and verified
    #: on load: a frozen file written under one source must never be silently reused
    #: under another, or a run reports comparable numbers from a private split.
    split_source: str = "hash"
    split_provenance: dict[str, Any] = field(default_factory=dict)

    def verify_disjoint(self) -> None:
        """Raise RuntimeError if any subject_id appears in more than one split."""
        s_tr, s_va, s_te = set(self.train), set(self.val), set(self.test)
        overlap = (s_tr & s_va) | (s_tr & s_te) | (s_va & s_te)
        if overlap:
            raise RuntimeError(
                f"Subject leakage detected across splits: {sorted(overlap)[:10]}"
            )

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
            "split_source": self.split_source,
            "split_provenance": self.split_provenance,
            "splits": {
                "train": list(self.train),
                "val": list(self.val),
                "test": list(self.test),
            },
        }

    def save_json(self, path: Path) -> Path:
        """Persist exact subject ID lists to JSON so future data additions cannot shift splits.

        Refuses to write an empty assignment: a run against a missing or not-yet-tensorized
        cohort would otherwise leave behind a split file that later loads cleanly and
        silently yields zero training subjects.
        """
        if not (self.train or self.val or self.test):
            raise ValueError(
                f"Refusing to write an empty split for dataset={self.dataset!r} to {path}. "
                "No eligible subjects were found -- run 2_preprocess.py and 3_tensorize.py first."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.parent / f".tmp_{path.name}"
        tmp_path.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        tmp_path.replace(path)
        return path

    @classmethod
    def load_json(
        cls,
        path: Path,
        expect_dataset: str | None = None,
        expect_seed: int | None = None,
        expect_ratios: tuple[float, float, float] | None = None,
        expect_source: str | None = None,
    ) -> SubjectSplitAssignment:
        """Load a frozen split, verifying it was produced for the requested configuration.

        A split file is reused verbatim when present, so without these checks a changed
        `seed` or `ratios` is silently ignored -- the filename is a literal in the config
        and does not track either value.
        """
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
            # Files written before split sourcing existed are hash splits by definition.
            split_source=str(raw.get("split_source", "hash")),
            split_provenance=dict(raw.get("split_provenance", {})),
        )
        inst.verify_disjoint()

        if not (inst.train or inst.val or inst.test):
            raise ValueError(
                f"Split file {path} contains no subjects. It was most likely written by a run "
                "against a cohort that had not been tensorized yet; delete it and re-run."
            )

        mismatches: list[str] = []
        if expect_dataset is not None and inst.dataset != expect_dataset:
            mismatches.append(
                f"dataset: file={inst.dataset!r} requested={expect_dataset!r}"
            )
        if expect_seed is not None and inst.seed != int(expect_seed):
            mismatches.append(f"seed: file={inst.seed} requested={int(expect_seed)}")
        if expect_ratios is not None and not all(
            abs(a - b) < 1e-6 for a, b in zip(inst.ratios, expect_ratios, strict=True)
        ):
            mismatches.append(
                f"ratios: file={inst.ratios} requested={tuple(expect_ratios)}"
            )
        if expect_source is not None and inst.split_source != expect_source:
            mismatches.append(
                f"split_source: file={inst.split_source!r} requested={expect_source!r}"
            )
        if mismatches:
            raise ValueError(
                f"Split file {path} does not match the requested configuration "
                f"({'; '.join(mismatches)}). Point `data.split_file` at a new path or delete "
                "this one to recompute the split."
            )
        return inst


def normalize_ratios(ratios: tuple[float, float, float]) -> tuple[float, float, float]:
    """Scale `ratios` to sum to 1.

    A split file stores the normalized form, so anything comparing a config's ratios
    against a stored split must normalize first: a config of `[8, 1, 1]` describes the
    same split as `[0.8, 0.1, 0.1]` and must not be reported as a mismatch.
    """
    if len(ratios) != 3 or any(r < 0.0 for r in ratios):
        raise ValueError(f"ratios must be 3 non-negative floats, got {ratios!r}")
    total = sum(ratios)
    if total <= 0.0:
        raise ValueError("Sum of split ratios must be positive.")
    return (ratios[0] / total, ratios[1] / total, ratios[2] / total)


def _subject_hash_key(seed: int, dataset: str, subject_id: str) -> str:
    digest = hashlib.sha256(f"{seed}:{dataset}:{subject_id}".encode()).hexdigest()
    return f"{digest}:{subject_id}"


FIT_MANIFEST_NAME = "preprocessing_fit_manifest.json"


def load_fit_manifest(tier_root: Path | None, dataset: str) -> set[str]:
    """Subjects already used to fit preprocessing artifacts (vocabularies, scalers, grammars).

    `2_preprocess.py` / `3_tensorize.py` fit these artifacts before any split exists, so the
    subjects they touched must land in `train`; otherwise the fitted vocabulary has seen the
    evaluation set. The ETL records them via `utils.write_fit_manifest`.
    """
    if tier_root is None:
        return set()
    path = Path(tier_root) / FIT_MANIFEST_NAME
    if not path.is_file():
        return set()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if str(raw.get("dataset", dataset)) != dataset:
        return set()
    return {str(s) for s in raw.get("fit_subject_ids", [])}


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
    external_assignment: Mapping[str, str] | None = None,
    split_source: str = "hash",
    split_provenance: Mapping[str, Any] | None = None,
) -> SubjectSplitAssignment:
    """
    Partition subjects into disjoint `(train, val, test)` ID tuples stratified by
    observed modality combination (e.g. `ehr_txt+im`) and optionally longitudinal
    multi-visit depth (`1_visit` vs. `2+_visits`).

    `external_assignment` maps `subject_id -> "train"|"val"|"test"` for subjects whose
    fold is dictated from outside (a cohort's published split). Those subjects are
    placed verbatim; `ratios` then applies to the remainder only, so cohorts that are
    partly covered -- MIMIC-IV has far more EHR subjects than MIMIC-CXR radiographs --
    stay balanced in the part that is still free to assign.
    """
    norm_ratios = normalize_ratios(ratios)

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
    fit_subjects = load_fit_manifest(tier_root, dataset)
    pinned_total = 0

    external = {str(k): str(v) for k, v in (external_assignment or {}).items()}
    bad_folds = sorted(set(external.values()) - {"train", "val", "test"})
    if bad_folds:
        raise ValueError(
            f"external_assignment for {dataset!r} contains unknown fold(s) {bad_folds}; "
            'expected "train", "val" or "test".'
        )
    external_used = 0

    for stratum_key in sorted(strata):
        # Subjects carrying a published fold are placed verbatim; only the remainder
        # is cut by `ratios`, so a partly-covered cohort keeps its balance locally.
        members = strata[stratum_key]
        ext_here: dict[str, str] = {s: external[s] for s in members if s in external}
        external_used += len(ext_here)
        ordered = sorted(
            (s for s in members if s not in ext_here),
            key=lambda sid: _subject_hash_key(seed, dataset, sid),
        )
        # Subjects that already shaped the preprocessing artifacts are pinned to the front
        # so the stratified cut can never place them in val/test.
        if fit_subjects:
            pinned = [s for s in ordered if s in fit_subjects]
            rest = [s for s in ordered if s not in fit_subjects]
            pinned_total += len(pinned)
            ordered = pinned + rest

        n_tr, n_va, n_te = _allocate_stratum_counts(len(ordered), norm_ratios)
        if fit_subjects:
            # A stratum whose fitted subjects outnumber its train quota would still leak.
            n_pinned_here = sum(1 for s in ordered if s in fit_subjects)
            if n_pinned_here > n_tr:
                deficit = n_pinned_here - n_tr
                n_tr = n_pinned_here
                take_from_test = min(deficit, n_te)
                n_te -= take_from_test
                n_va -= deficit - take_from_test

        tr_slice = ordered[:n_tr] + [s for s, f in ext_here.items() if f == "train"]
        va_slice = ordered[n_tr : n_tr + n_va] + [
            s for s, f in ext_here.items() if f == "val"
        ]
        te_slice = ordered[n_tr + n_va :] + [
            s for s, f in ext_here.items() if f == "test"
        ]

        train_ids.extend(tr_slice)
        val_ids.extend(va_slice)
        test_ids.extend(te_slice)

        stratum_counts[stratum_key] = {
            "total": len(ordered),
            "train": len(tr_slice),
            "val": len(va_slice),
            "test": len(te_slice),
        }

    if external and external_used == 0:
        sample_cohort = sorted({s for members in strata.values() for s in members})[:3]
        sample_published = sorted(external)[:3]
        raise ValueError(
            f"The published split for {dataset!r} lists {len(external)} subject(s), but none "
            f"of them match this cohort's {sum(len(m) for m in strata.values())} tensorized "
            f"subject(s). The two sides key on different identifier formats "
            f"(cohort e.g. {sample_cohort}; published e.g. {sample_published}), so honouring "
            "the published split is impossible. Without this check every subject would fall "
            "back to the local split and the run would look comparable but would not be."
        )

    if fit_subjects:
        requested_train = norm_ratios[0]
        total_n = len(train_ids) + len(val_ids) + len(test_ids)
        actual_train = len(train_ids) / total_n if total_n else 0.0
        if actual_train - requested_train > 0.02:
            warnings.warn(
                f"{dataset!r}: preprocessing fitted on {pinned_total} subject(s), which forces "
                f"train to {actual_train:.1%} against the requested {requested_train:.1%}. "
                "Re-run the ETL with a matching train_ratio to honour `data.ratios` exactly.",
                RuntimeWarning,
                stacklevel=2,
            )
        leaked = (set(val_ids) | set(test_ids)) & fit_subjects
        if leaked:
            if external:
                raise ValueError(
                    f"{len(leaked)} subject(s) used to fit preprocessing artifacts for "
                    f"{dataset!r} are placed in val/test by the published split "
                    f"(e.g. {sorted(leaked)[:3]}). The published folds cannot be moved "
                    "without breaking comparability, so the preprocessing artifacts must "
                    "be refit on published-train subjects only: delete the fit manifest "
                    "and re-run the ETL, or pass use_official_split=False."
                )
            raise ValueError(
                f"{len(leaked)} subject(s) used to fit preprocessing artifacts for {dataset!r} "
                f"landed in val/test (e.g. {sorted(leaked)[:3]}). Re-run the ETL with the same "
                "ratios, or delete the fit manifest and refit."
            )

    assignment = SubjectSplitAssignment(
        dataset=dataset,
        seed=seed,
        ratios=norm_ratios,
        train=tuple(sorted(train_ids)),
        val=tuple(sorted(val_ids)),
        test=tuple(sorted(test_ids)),
        stratum_counts=stratum_counts,
        split_source=split_source,
        split_provenance={
            **dict(split_provenance or {}),
            "external_subjects": external_used,
            "local_subjects": len(train_ids)
            + len(val_ids)
            + len(test_ids)
            - external_used,
        },
    )
    assignment.verify_disjoint()
    return assignment


# ---------------------------------------------------------------------------
# Factory Builders for LongitudinalSubjectDataset & LongitudinalPairDataset
# ---------------------------------------------------------------------------


def resolve_official_split(
    dataset: str,
    use_official_split: bool = True,
    raw_dir: Path | None = None,
) -> tuple[str, dict[str, str] | None, dict[str, Any]]:
    """`(split_source, external_assignment, provenance)` for a cohort.

    Returns the hash split unchanged for cohorts that publish none. For a cohort that
    does publish one, a missing file raises rather than falling back: a silent fallback
    is the failure mode this whole path exists to prevent.
    """
    if not use_official_split or not has_official_split(dataset):
        return "hash", None, {}
    path = find_official_split_file(dataset, raw_dir)
    assignment = load_official_assignment(dataset, raw_dir=raw_dir, split_path=path)
    folds: dict[str, int] = {}
    for fold in assignment.values():
        folds[fold] = folds.get(fold, 0) + 1
    provenance: dict[str, Any] = {
        "published_subjects": len(assignment),
        "published_folds": folds,
    }
    if path is not None:
        provenance["source_file"] = path.name
    return official_split_source(dataset) or "hash", assignment, provenance


def build_subject_dataset_splits(
    dataset: str,
    tier_root: Path | None = None,
    index_source: IndexSource = "auto",
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
    split_file: Path | None = None,
    modalities: Iterable[str] | None = None,
    min_dynamic_events: int = 1,
    use_official_split: bool = True,
    **dataset_kwargs: Any,
) -> tuple[dict[str, LongitudinalSubjectDataset], SubjectSplitAssignment]:
    """
    Build `{"train": ..., "val": ..., "test": ...}` `LongitudinalSubjectDataset`
    instances strictly partitioned by `subject_id`.

    If `split_file` exists, loads frozen subject IDs from disk; if `split_file`
    does not exist yet, computes the stratified split and writes it atomically.

    `use_official_split` (default True) honours a cohort's published split where one
    exists, so results are directly comparable to baselines evaluated on it. Cohorts
    that publish no split are unaffected. A frozen file written under a different
    source is rejected rather than reused.
    """
    mod_list = list(modalities) if modalities is not None else None
    source, external, provenance = resolve_official_split(dataset, use_official_split)

    if split_file is not None and split_file.is_file():
        assignment = SubjectSplitAssignment.load_json(
            split_file,
            expect_dataset=dataset,
            expect_seed=seed,
            expect_ratios=normalize_ratios(ratios),
            expect_source=source,
        )
    else:
        assignment = build_stratified_subject_splits(
            dataset=dataset,
            tier_root=tier_root,
            index_source=index_source,
            ratios=ratios,
            seed=seed,
            modalities=mod_list,
            min_dynamic_events=min_dynamic_events,
            external_assignment=external,
            split_source=source,
            split_provenance=provenance,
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
    use_official_split: bool = True,
    **pair_kwargs: Any,
) -> tuple[dict[str, LongitudinalPairDataset], SubjectSplitAssignment]:
    """
    Build `{"train": ..., "val": ..., "test": ...}` `LongitudinalPairDataset`
    instances using the exact same subject-level partition so temporal pairs
    from a single patient cannot cross train/val/test boundaries.
    """
    active_mods = sorted(set(context_modalities) | set(target_modalities))
    # Must match build_subject_dataset_splits, or pair-based and subject-based stages
    # would train against different partitions of the same cohort.
    source, external, provenance = resolve_official_split(dataset, use_official_split)

    if split_file is not None and split_file.is_file():
        assignment = SubjectSplitAssignment.load_json(
            split_file,
            expect_dataset=dataset,
            expect_seed=seed,
            expect_ratios=normalize_ratios(ratios),
            expect_source=source,
        )
    else:
        assignment = build_stratified_subject_splits(
            dataset=dataset,
            tier_root=tier_root,
            index_source=index_source,
            ratios=ratios,
            seed=seed,
            modalities=active_mods,
            min_dynamic_events=1,
            external_assignment=external,
            split_source=source,
            split_provenance=provenance,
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
        name
        for name, p in _orig_splits_sig.parameters.items()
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

    def _run_single_cohort_splits(
        cohort: str, c_root: _sp_Path | None, bound_args: dict
    ):
        call_args = dict(bound_args)
        call_args["dataset"] = cohort
        call_args["tier_root"] = c_root

        if (
            c_root is not None
            and call_args.get("split_file") is None
            and "split_file" in _orig_splits_sig.parameters
        ):
            default_t3 = _sp_get_tier_dir(cohort, "3_tensor").resolve()
            if c_root.resolve() != default_t3:
                seed_val = call_args.get("seed", 42)
                call_args["split_file"] = (
                    c_root.resolve() / f"splits_seed{seed_val}.json"
                )

        req_mods = call_args.get("modalities")
        has_sub_mod = req_mods is not None and any("/" in str(m) for m in req_mods)
        req_list = [str(m) for m in req_mods] if req_mods is not None else None
        if has_sub_mod and req_list is not None:
            call_args["modalities"] = list(
                dict.fromkeys(m.split("/", 1)[0] for m in req_list)
            )

        splits, assignment = _invoke_orig_splits(call_args)

        if has_sub_mod and req_list is not None:
            min_dyn = int(call_args.get("min_dynamic_events", 1))
            for sp_name, ds in splits.items():
                for sid in list(ds.subject_events.keys()):
                    kept = [
                        r
                        for r in ds.subject_events[sid]
                        if _sp_matches_modality_filter(r.modality, r.rel_path, req_list)
                    ]
                    dyn_n = sum(1 for r in kept if not getattr(r, "is_static", False))
                    if kept and dyn_n >= min_dyn:
                        ds.subject_events[sid] = kept
                    else:
                        del ds.subject_events[sid]
                ds.subjects = [s for s in ds.subjects if s in ds.subject_events]
                if (
                    isinstance(assignment, dict)
                    and sp_name in assignment
                    and isinstance(assignment[sp_name], list)
                ):
                    assignment[sp_name] = [
                        s for s in assignment[sp_name] if s in ds.subject_events
                    ]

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
            ds_sp.is_train = sp_name == "train"  # type: ignore[attr-defined]
            out_splits[sp_name] = ds_sp
        return out_splits, assign

    # Deliberate *args wrapper around the typed original; signatures cannot match.
    def build_subject_dataset_splits(*args, **kwargs):  # type: ignore[no-redef,misc]
        b_args = _unpack_splits_call_args(*args, **kwargs)

        cohorts = _sp_parse_dataset_list(b_args["dataset"])
        if len(cohorts) == 1:
            t_root = b_args.get("tier_root")
            c_root = (
                _sp_Path(t_root).resolve()
                if isinstance(t_root, (str, _sp_Path))
                else None
            )
            return _run_single_cohort_splits(cohorts[0], c_root, b_args)

        raw_tier_root = b_args.get("tier_root")
        pooled_split_file = (
            _sp_Path(b_args["split_file"])
            if b_args.get("split_file") is not None
            else None
        )

        saved_lookup: dict[str, str] = {}
        if pooled_split_file is not None and pooled_split_file.is_file():
            try:
                saved_obj = _sp_json.loads(
                    pooled_split_file.read_text(encoding="utf-8")
                )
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
                    ns_sid = (
                        raw_sid if raw_sid.startswith(f"{c}:") else f"{c}:{raw_sid}"
                    )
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
            tmp_sf.write_text(
                _sp_json.dumps(pooled_assignment, indent=2) + "\n", encoding="utf-8"
            )
            tmp_sf.replace(pooled_split_file)

        src_tag = (
            "+".join(dict.fromkeys(resolved_sources)) if resolved_sources else "scan"
        )
        pooled_splits = {}
        for sp_name in ("train", "val", "test"):
            ds_sp = _sp_LongitudinalSubjectDataset(
                dataset=cohorts,
                tier_root=(
                    raw_tier_root
                    if isinstance(raw_tier_root, (_sp_Path, _sp_Mapping))
                    else None
                ),
                max_events_per_subject=b_args.get("max_events_per_subject"),
                weights_only=bool(b_args.get("weights_only", True)),
                transform=b_args.get("transform"),
                _preloaded_events=merged_events[sp_name],
                _resolved_source=src_tag,
            )
            ds_sp.is_train = sp_name == "train"  # type: ignore[attr-defined]
            pooled_splits[sp_name] = ds_sp
        return pooled_splits, pooled_assignment

    build_subject_dataset_splits._multi_cohort_splits_wrapped = True  # type: ignore[attr-defined]
