"""Build an evaluation cohort from real Tier-3 subjects and real trained trunks.

The page builder previously trained a small model in-process on a simulated population
and published its scores. That is a useful smoke test and a misleading evaluation: the
simulated cohort's generative factors are known exactly, so every probe has a correct
answer by construction, and none of the numbers describe the model the pipeline trained.

This module produces the same surface stages 4 and 5 consume, sourced instead from
tensors on disk and checkpoints from stages 1 and 2.

The rule throughout is that a quantity with no real source is reported as unavailable,
never substituted. Three of the simulated cohort's factors -- `genetic`, `severity` and
`inflammation` -- exist only because a generator planted them, and the probes built on
them cannot run on real data. Filling them with a proxy would produce a plausible number
with nothing behind it, which is worse than a gap.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

__all__ = [
    "PLANTED_ONLY_FACTORS",
    "SIMULATION_ONLY_TARGETS",
    "EvaluationCohort",
    "RealCohortError",
    "load_evaluation_cohort",
]

#: Factors the simulated cohort plants and real data cannot supply.
PLANTED_ONLY_FACTORS: dict[str, str] = {
    "genetic": "a generator-planted latent; real cohorts carry no equivalent scalar",
    "severity": "a generator-planted latent; no single real variable corresponds to it",
    "inflammation": (
        "a generator-planted latent. The unimodal-ablation control is scored on it "
        "because it is independent of imaging by construction, which cannot be "
        "guaranteed of any real covariate"
    ),
}

#: Targets the simulated cohort synthesises from those factors.
SIMULATION_ONLY_TARGETS: dict[str, str] = {
    "polygenic_risk_score": "derived from the planted `genetic` factor",
    "brain_age_gap": "derived from planted `chrono_age` and `severity`",
    "cognitive_score": "derived from planted factors; the real analogue is `mmse` where a cohort records it",
    "creatinine": "derived from planted `inflammation` and `severity`",
    "haemoglobin": "derived from the planted `inflammation` factor",
}

#: Covariate keys worth probing when a cohort records them, beyond age and sex.
EXTRA_NUMERIC_COVARIATES: tuple[str, ...] = ("mmse", "apoe4")


class RealCohortError(RuntimeError):
    """Real evaluation was requested and the data or checkpoints cannot support it."""


@dataclass
class EvaluationCohort:
    """Held-out real subjects, their encoded latents and whatever ground truth exists."""

    subject_ids: list[str]
    cohort_of: list[str]
    latents: dict[str, torch.Tensor]
    present: dict[str, torch.Tensor]
    factors: dict[str, torch.Tensor]
    factor_masks: dict[str, torch.Tensor]
    targets: dict[str, torch.Tensor]
    target_masks: dict[str, torch.Tensor]
    event_time: torch.Tensor
    event_observed: torch.Tensor
    survival_mask: torch.Tensor
    train_idx: torch.Tensor
    test_idx: torch.Tensor
    unavailable: dict[str, str] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.subject_ids)

    @property
    def precomputed_latents(self) -> dict[str, torch.Tensor]:
        """Stages 4 and 5 encode through this instead of re-running the trunks."""
        return self.latents

    def _split_block(self, idx: torch.Tensor) -> dict[str, Any]:
        """Counts for one split: a held-out number is unreadable without its denominator."""
        rows = [int(i) for i in idx]
        by_dataset: dict[str, int] = {}
        for i in rows:
            cohort = self.cohort_of[i]
            by_dataset[cohort] = by_dataset.get(cohort, 0) + 1
        by_modality = {
            mod: sum(1 for i in rows if bool(mask[i]))
            for mod, mask in sorted(self.present.items())
        }
        observed = sum(
            1
            for i in rows
            if bool(self.survival_mask[i]) and self.event_observed[i] > 0
        )
        followed = sum(1 for i in rows if bool(self.survival_mask[i]))
        return {
            "n_subjects": len(rows),
            "by_dataset": dict(sorted(by_dataset.items())),
            "by_modality": {m: n for m, n in by_modality.items() if n > 0},
            "events_observed": observed,
            "censored": followed - observed,
        }

    def availability(self) -> dict[str, Any]:
        """What can and cannot be scored, for the page to render rather than hide."""
        return {
            "n_subjects": self.n,
            "n_subjects_total": self.n,
            "n_train": int(self.train_idx.numel()),
            "n_test": int(self.test_idx.numel()),
            "split_unit": "subject",
            "splits": {
                "train": self._split_block(self.train_idx),
                "test": self._split_block(self.test_idx),
            },
            # Only modalities that produced a usable latent for at least one subject are
            # listed; a cohort with no genomes must not show an empty `gen` panel.
            "modalities": sorted(self.latents),
            "factors_available": sorted(self.factors),
            "targets_available": sorted(self.targets),
            "unavailable": dict(sorted(self.unavailable.items())),
            "coverage": {
                name: int(mask.sum())
                for name, mask in sorted(self.target_masks.items())
            },
        }


def _read_timeline(subject_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """`(static_covariates, censoring)` from a subject's timeline.

    Both sections are written by the ETL -- `mimic_iv/2_preprocess.py` fills `censoring`
    with `deceased`, `death_days_from_t0` and `censor_days_from_t0`, and
    `3_tensorize.py` carries it into Tier 3 -- so survival labels need no new extraction
    step, only this read.
    """
    timeline = subject_dir / "subject_timeline.json"
    if not timeline.is_file():
        return {}, {}
    try:
        data = json.loads(timeline.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, {}
    if not isinstance(data, dict):
        return {}, {}
    cov = data.get("static_covariates")
    cen = data.get("censoring")
    return (
        dict(cov) if isinstance(cov, Mapping) else {},
        dict(cen) if isinstance(cen, Mapping) else {},
    )


def _last_event_days(files: Mapping[str, list[Path]]) -> float | None:
    """Latest `days_from_t0` across a subject's payload filenames.

    `extract_event` needs this for survivors whose cohort wrote no explicit follow-up
    end. Read from the temporal filename prefix rather than by loading every payload,
    which would cost a full pass over the cohort to recover a number already in the name.
    """
    from mulbio.eval.real_data import extract_days_from_t0

    seen: list[float] = []
    for paths in files.values():
        for path in paths:
            value = extract_days_from_t0({}, path)
            if value:
                seen.append(float(value))
    return max(seen) if seen else None


def _deterministic_fold(subject_id: str, seed: int, test_fraction: float) -> str:
    """Reproducible per-subject fold, used only when no split file is supplied."""
    digest = hashlib.sha256(f"{seed}:{subject_id}".encode()).hexdigest()
    return "test" if (int(digest[:8], 16) / 0xFFFFFFFF) < test_fraction else "train"


def _split_indices(
    subject_ids: Sequence[str],
    split_file: Path | None,
    seed: int,
    test_fraction: float,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Train/test indices, preferring the frozen split the trunks were trained under.

    Evaluating on subjects a trunk saw in training reports memorisation as performance,
    so the split file is used whenever one exists and its absence is recorded rather
    than passed over.
    """
    if split_file is not None and Path(split_file).is_file():
        from mulbio.data.splits import SubjectSplitAssignment

        assignment = SubjectSplitAssignment.load_json(Path(split_file))
        train_set = set(assignment.train)
        test_set = set(assignment.test) | set(assignment.val)
        train = [i for i, s in enumerate(subject_ids) if _bare(s) in train_set]
        test = [i for i, s in enumerate(subject_ids) if _bare(s) in test_set]
        prov = {
            "split_source": "frozen_split_file",
            "split_file": str(split_file),
            "split_provenance": assignment.split_source,
            "matched": len(train) + len(test),
            "unmatched": len(subject_ids) - len(train) - len(test),
        }
        if train and test:
            return train, test, prov
        prov["fell_back"] = (
            "the split file matched too few subjects on disk to form both folds"
        )
    else:
        prov = {"split_source": "deterministic_hash"}
        if split_file is not None:
            prov["requested_split_file"] = str(split_file)
            prov["fell_back"] = "the requested split file does not exist"

    folds = [_deterministic_fold(s, seed, test_fraction) for s in subject_ids]
    train = [i for i, f in enumerate(folds) if f == "train"]
    test = [i for i, f in enumerate(folds) if f == "test"]
    prov.update(
        {
            "split_source": "deterministic_hash",
            "seed": seed,
            "test_fraction": test_fraction,
        }
    )
    return train, test, prov


def _bare(subject_id: str) -> str:
    """`adni/sub-01` -> `sub-01`; split files are keyed per cohort."""
    return subject_id.split("/", 1)[1] if "/" in subject_id else subject_id


def load_evaluation_cohort(
    records: Sequence[Mapping[str, Any]],
    encoders: Mapping[str, Any],
    specs: Mapping[str, Mapping[str, int]],
    *,
    device: Any,
    im_grid: int = 64,
    gen_seq_len: int = 1024,
    ehr_seq_len: int = 64,
    seed: int = 42,
    test_fraction: float = 0.25,
    split_file: Path | None = None,
    min_target_coverage: int = 12,
    encode_batch_size: int = 8,
    gen_grammar_path: Path | None = None,
) -> EvaluationCohort:
    """Encode real Tier-3 subjects through trained trunks and assemble their ground truth.

    `records` comes from `mulbio.eval.real_data.index_tier3_subjects` and `encoders`
    from `load_trunks`, so every latent here is produced by trained weights over tensors
    on disk. A subject whose payload cannot be read is dropped and counted, never
    replaced with noise.
    """
    import torch

    from mulbio.eval.covariates import build_covariate_table
    from mulbio.eval.real_data import (
        GEN_WINDOW_KEYS,
        build_gen_view_compiler,
        encode_ehr_batch,
        encode_gen_batch,
        encode_gen_window_batch,
        encode_im_batch,
        prepare_ehr_payload,
        prepare_gen_payload,
        prepare_gen_window_payload,
        prepare_im_payload,
    )

    if not records:
        raise RealCohortError(
            "no real Tier-3 subjects were indexed, so there is nothing to evaluate. Run "
            "3_tensorize.py for at least one cohort, or point --cohorts at one that has."
        )
    if not encoders:
        raise RealCohortError(
            "no trained trunks were loaded, so any latent here would come from random "
            "weights and every score would describe noise."
        )

    subject_ids: list[str] = []
    cohort_of: list[str] = []
    covariates: list[dict[str, Any]] = []
    censoring: list[dict[str, Any]] = []
    last_event_days: list[float | None] = []
    per_modality: dict[str, list[torch.Tensor | None]] = {m: [] for m in encoders}
    failures: dict[str, int] = {}

    def _note(mod: str, exc: BaseException) -> None:
        key = f"{mod}:{type(exc).__name__}"
        failures[key] = failures.get(key, 0) + 1

    # `torch.load` on a truncated or non-torch file raises UnpicklingError, which is
    # not an OSError or a ValueError and used to escape this handler entirely.
    READ_ERRORS = (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        pickle.UnpicklingError,
        EOFError,
        AttributeError,
        IndexError,
    )

    # The compiled grammar turns a subject's variants into the window sets the
    # trunk was trained on. Without it `encode()` falls back to hashing genomic
    # position into the token vocabulary, which indexes the embedding table with
    # values unrelated to the grammar -- so the latent describes nothing.
    gen_grammar = gen_grammar_path
    if gen_grammar is None:
        for rec in records:
            paths = (rec.get("files") or {}).get("gen") or []
            if paths:
                # <tier3>/<subject>/gen/static_gen.pt
                gen_grammar = Path(paths[0]).parents[2] / "gen_grammar_compiled.pt"
                break
    gen_compiler = build_gen_view_compiler(
        gen_grammar,
        ntv3_dim=int(getattr(encoders.get("gen"), "ntv3_dim", 64) or 64),
    )
    if "gen" in encoders and gen_compiler is None:
        print(
            f"[COHORT] no compiled genomic grammar at {gen_grammar}; encoding `gen` "
            "through the flat fallback, whose token ids are hashed positions rather "
            "than grammar tokens. Re-run 3_tensorize.py to produce one."
        )

    # Pass 1: read and shape every payload on CPU. Kept separate from the forward
    # pass so that a subject whose file is unreadable is still attributed to that
    # subject, which a batched forward on its own could not do.
    rows: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for rec in records:
        files: Mapping[str, list[Path]] = rec["files"]
        prepared: dict[str, Any] = {}
        for mod in encoders:
            paths = files.get(mod) or []
            if not paths:
                prepared[mod] = None
                continue
            try:
                payload = torch.load(paths[0], map_location="cpu", weights_only=False)
                if mod == "im":
                    spec = specs.get("im", {})
                    prepared[mod] = prepare_im_payload(
                        payload, int(spec.get("patch_size", 8)), im_grid
                    )[0]
                elif mod == "gen":
                    prepared[mod] = (
                        prepare_gen_window_payload(payload, gen_compiler)
                        if gen_compiler is not None
                        else prepare_gen_payload(payload, gen_seq_len)
                    )
                else:
                    spec = specs.get(mod, {})
                    prepared[mod] = prepare_ehr_payload(
                        payload, int(spec.get("vocab_size", 512)), ehr_seq_len
                    )
            except READ_ERRORS as exc:
                _note(mod, exc)
                prepared[mod] = None
        if any(v is not None for v in prepared.values()):
            rows.append((rec, prepared))

    # Pass 2: one forward per chunk per modality. At batch size 1 a GPU spends
    # its time on kernel launches rather than on the model, and a cohort is
    # thousands of these.
    encoded_rows: list[dict[str, torch.Tensor | None]] = [
        {m: None for m in encoders} for _ in rows
    ]
    batch = max(1, int(encode_batch_size))

    def _forward(mod: str, enc: Any, items: list[Any]) -> torch.Tensor:
        if mod == "im":
            return encode_im_batch(enc, torch.stack(items), device)
        if mod == "gen":
            if isinstance(items[0], dict):
                packed = {
                    key: torch.stack([it[key] for it in items])
                    for key in GEN_WINDOW_KEYS
                }
                return encode_gen_window_batch(enc, packed, device)
            return encode_gen_batch(
                enc,
                torch.stack([x[0] for x in items]),
                torch.stack([x[1] for x in items]),
                device,
            )
        return encode_ehr_batch(
            enc,
            torch.stack([x[0] for x in items]),
            torch.stack([x[1] for x in items]),
            torch.stack([x[2] for x in items]),
            device,
        )

    for mod, enc in encoders.items():
        indices = [i for i, (_, prep) in enumerate(rows) if prep[mod] is not None]
        for lo in range(0, len(indices), batch):
            group = indices[lo : lo + batch]
            items = [rows[i][1][mod] for i in group]
            try:
                pooled = _forward(mod, enc, items)
                for slot, i in enumerate(group):
                    encoded_rows[i][mod] = pooled[slot].detach().float().cpu()
            except READ_ERRORS as exc:
                # Re-run the chunk one at a time so the failure lands on the
                # subject that caused it rather than on everyone beside it.
                _note(mod, exc)
                for i in group:
                    try:
                        single = _forward(mod, enc, [rows[i][1][mod]])
                        encoded_rows[i][mod] = single[0].detach().float().cpu()
                    except READ_ERRORS as inner:
                        _note(mod, inner)
                        encoded_rows[i][mod] = None

    for (rec, _prep), encoded in zip(rows, encoded_rows, strict=True):
        if all(v is None for v in encoded.values()):
            continue
        files = rec["files"]
        subject_ids.append(str(rec["subject_id"]))
        cohort_of.append(str(rec["cohort"]))
        subject_dir = Path(next(iter(files.values()))[0]).parent
        while (
            subject_dir.parent.name != "3_tensor" and subject_dir.parent != subject_dir
        ):
            subject_dir = subject_dir.parent
        cov, cen = _read_timeline(subject_dir)
        covariates.append(cov)
        censoring.append(cen)
        last_event_days.append(_last_event_days(files))
        for mod in encoders:
            per_modality[mod].append(encoded[mod])

    if not subject_ids:
        raise RealCohortError(
            f"every indexed subject failed to encode ({failures or 'no readable payloads'}). "
            "Refusing to report scores for a cohort of size zero."
        )

    n = len(subject_ids)
    latents: dict[str, torch.Tensor] = {}
    present: dict[str, torch.Tensor] = {}
    for mod, vectors in per_modality.items():
        dims = {int(v.numel()) for v in vectors if v is not None}
        if not dims:
            continue
        dim = max(dims)
        mat = torch.zeros((n, dim), dtype=torch.float32)
        mask = torch.zeros(n, dtype=torch.bool)
        for i, vec in enumerate(vectors):
            if vec is None or int(vec.numel()) != dim:
                continue
            mat[i] = vec.view(-1)
            mask[i] = True
        if not bool(mask.any()):
            continue
        latents[mod] = mat
        present[mod] = mask

    if not latents:
        raise RealCohortError(
            "no modality produced a usable latent across the whole cohort; "
            f"encode failures were {failures}."
        )

    table = build_covariate_table(covariates, cohorts=cohort_of)
    cohort_names = sorted(set(cohort_of))
    cohort_idx = torch.tensor(
        [float(cohort_names.index(c)) for c in cohort_of], dtype=torch.float32
    )

    factors: dict[str, torch.Tensor] = {"cohort_idx": cohort_idx}
    factor_masks: dict[str, torch.Tensor] = {
        "cohort_idx": torch.ones(n, dtype=torch.bool)
    }
    unavailable: dict[str, str] = dict(PLANTED_ONLY_FACTORS)

    if int(table.age_mask.sum()) >= min_target_coverage:
        factors["chrono_age"] = table.age_years.float()
        factor_masks["chrono_age"] = table.age_mask.bool()
    else:
        unavailable["chrono_age"] = (
            f"only {int(table.age_mask.sum())} of {n} subjects record an age; "
            f"{min_target_coverage} are needed for a probe"
        )
    if int(table.sex_mask.sum()) >= min_target_coverage:
        factors["sex_male"] = table.sex_male.float()
        factor_masks["sex_male"] = table.sex_mask.bool()
    else:
        unavailable["sex_male"] = (
            f"only {int(table.sex_mask.sum())} of {n} subjects record a sex; "
            f"{min_target_coverage} are needed for a probe"
        )

    targets: dict[str, torch.Tensor] = {}
    target_masks: dict[str, torch.Tensor] = {}
    for name in ("chrono_age", "sex_male"):
        if name in factors:
            targets[name] = factors[name]
            target_masks[name] = factor_masks[name]

    for key in EXTRA_NUMERIC_COVARIATES:
        values = torch.zeros(n, dtype=torch.float32)
        mask = torch.zeros(n, dtype=torch.bool)
        for i, cov in enumerate(covariates):
            raw = cov.get(key)
            if raw is None:
                continue
            try:
                values[i] = float(raw)
            except (TypeError, ValueError):
                continue
            mask[i] = True
        if int(mask.sum()) >= min_target_coverage:
            targets[key] = values
            target_masks[key] = mask
        elif int(mask.sum()) > 0:
            unavailable[key] = (
                f"recorded for only {int(mask.sum())} of {n} subjects; "
                f"{min_target_coverage} are needed"
            )

    diagnoses = [d for d in table.diagnosis if d]
    if len(diagnoses) >= min_target_coverage:
        for label in sorted(set(diagnoses)):
            flag = torch.tensor(
                [1.0 if d == label else 0.0 for d in table.diagnosis],
                dtype=torch.float32,
            )
            mask = torch.tensor(
                [d is not None for d in table.diagnosis], dtype=torch.bool
            )
            positives = int(flag.sum())
            if (
                positives >= min_target_coverage
                and (int(mask.sum()) - positives) >= min_target_coverage
            ):
                targets[f"dx_{label}"] = flag
                target_masks[f"dx_{label}"] = mask
    else:
        unavailable["diagnosis"] = (
            f"only {len(diagnoses)} of {n} subjects record a diagnosis; "
            f"{min_target_coverage} are needed"
        )

    for name, why in SIMULATION_ONLY_TARGETS.items():
        unavailable.setdefault(name, why)

    # Survival, from the `censoring` section the ETL writes into each timeline.
    # `extract_event` is called per subject rather than going through
    # `build_survival_labels`, which drops unusable subjects and would therefore return
    # arrays no longer aligned with the latents above.
    from mulbio.data.survival import extract_event

    event_time = torch.zeros(n, dtype=torch.float32)
    event_observed = torch.zeros(n, dtype=torch.float32)
    survival_mask = torch.zeros(n, dtype=torch.bool)
    schemas: dict[str, int] = {}
    time_sources: dict[str, int] = {}
    for i, (cen, last) in enumerate(zip(censoring, last_event_days, strict=True)):
        if not cen:
            continue
        observed, t_days, schema, source = extract_event(cen, last)
        schemas[schema] = schemas.get(schema, 0) + 1
        time_sources[source] = time_sources.get(source, 0) + 1
        if t_days is None or t_days < 0.0:
            continue
        event_time[i] = float(t_days)
        event_observed[i] = 1.0 if observed else 0.0
        survival_mask[i] = True

    n_events = (
        int(event_observed[survival_mask].sum()) if bool(survival_mask.any()) else 0
    )
    n_followed = int(survival_mask.sum())
    if n_events < 1:
        unavailable["survival"] = (
            f"{n_followed} of {n} subjects carry a usable follow-up time and {n_events} "
            "carry an observed event. A concordance index over an all-censored cohort is "
            "undefined, and a hazard model fitted on one converges to a degenerate "
            "solution without erroring. ADNI, OASIS, ABIDE, OpenNeuro and 1000_genomes "
            "record no mortality; MIMIC-IV and eICU do."
        )
    survival_provenance = {
        "n_with_followup": n_followed,
        "n_events": n_events,
        "schemas": schemas,
        "time_sources": time_sources,
    }

    train, test, split_prov = _split_indices(
        subject_ids, split_file, seed, test_fraction
    )
    if not train or not test:
        raise RealCohortError(
            f"the split produced {len(train)} train and {len(test)} test subjects; "
            "both folds must be non-empty for a held-out score to mean anything."
        )

    provenance: dict[str, Any] = {
        "source": "tier3_real",
        "n_indexed": len(records),
        "n_encoded": n,
        "cohorts": {c: cohort_of.count(c) for c in cohort_names},
        "modalities": {m: int(present[m].sum()) for m in sorted(latents)},
        "latent_dims": {m: int(latents[m].shape[1]) for m in sorted(latents)},
        "encode_failures": failures,
        "covariate_coverage": table.coverage(),
        "survival": survival_provenance,
        **split_prov,
    }

    return EvaluationCohort(
        subject_ids=subject_ids,
        cohort_of=cohort_of,
        latents=latents,
        present=present,
        factors=factors,
        factor_masks=factor_masks,
        targets=targets,
        target_masks=target_masks,
        event_time=event_time,
        event_observed=event_observed,
        survival_mask=survival_mask,
        train_idx=torch.tensor(train, dtype=torch.long),
        test_idx=torch.tensor(test, dtype=torch.long),
        unavailable=unavailable,
        provenance=provenance,
    )
