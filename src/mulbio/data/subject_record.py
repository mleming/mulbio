"""The object a `2_preprocess.py` fills in, and the one call that writes it out.

Twelve cohorts each assembled their own Tier-2 output, and they disagreed. `abide`
omitted `t0_source`, `date_shift_note`, `modalities_present` and `censoring`;
`openneuro` omitted three of those; `rsna_ich` wrote `t0_iso: None` and raced two
worker processes on the same file. Each was found by auditing afterwards, which
only works if someone audits.

A script now fills a `SubjectRecord` and calls `write()`. The schema lives here,
so a cohort cannot omit a field it does not know about, and `modalities_present`
is *derived* from the events rather than declared -- that particular field was
wrong in two cohorts precisely because declaring it is a second chance to be
wrong.

    record = SubjectRecord(
        dataset="abide", subject_id=sid,
        t0_iso=ANCHOR_ISO, t0_source="abide_synthetic_epoch",
        date_shift_note="ABIDE publishes no acquisition dates; ...",
        static_covariates=covs,
    )
    record.add_event("im", f"im/brain/{out_nii.name}", days_from_t0=0.0,
                     acq_date_iso=ANCHOR_ISO, body_part="brain")
    record.write()

`write()` validates before it writes, so a malformed record fails in the cohort
that produced it rather than in Tier-3 three steps later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mulbio.data.utils import (
    SPAN_PREFIX_RE,
    TEMPORAL_PREFIX_RE,
    VALID_MODALITIES,
    get_subject_root,
    write_subject_timeline,
)

__all__ = ["SubjectRecord", "SubjectRecordError"]

# Keys `tensorize` reads off an event. `rel_path` is how it joins an event to the
# file on disk, so an event without one is invisible downstream.
_REQUIRED_EVENT_KEYS = ("modality", "rel_path", "days_from_t0")

_UNTIMED_PREFIXES = ("static_",)


class SubjectRecordError(ValueError):
    """Raised when a record would write output that Tier-3 cannot read."""


@dataclass
class SubjectRecord:
    """One subject's Tier-2 output, assembled in memory and written once.

    Attributes:
        dataset: Cohort name, matching the directory under `datasets/`.
        subject_id: Subject identifier; becomes the directory name.
        t0_iso: The anchor every `days_from_t0` is relative to. A cohort with no
            real dates should pass a documented synthetic epoch, not `None` --
            `rsna_ich` wrote `None` here and Tier-3 had nothing to anchor to.
        t0_source: Where `t0_iso` came from, e.g. `adni_screening_visit` or
            `abide_synthetic_epoch`. Recorded so a synthetic anchor is never
            mistaken for a real one.
        date_shift_note: How dates were shifted or synthesised, in prose.
        static_covariates: Per-subject values that do not change in time.
        censoring: Follow-up and outcome bookkeeping.
        events: Built through `add_event`; assigning directly skips validation.
    """

    dataset: str
    subject_id: str
    t0_iso: str
    t0_source: str
    date_shift_note: str = ""
    static_covariates: dict[str, Any] = field(default_factory=dict)
    censoring: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def add_event(
        self,
        modality: str,
        rel_path: str,
        *,
        days_from_t0: float,
        acq_date_iso: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Record one file this subject contributes.

        Args:
            modality: One of `VALID_MODALITIES`.
            rel_path: Path of the file relative to the subject directory, such as
                `im/brain/2015-01-02_d+00000_t1.nii.gz`. Must start with the
                modality, because that is the directory Tier-3 looks in.
            days_from_t0: Offset from `t0_iso`, in days.
            acq_date_iso: Acquisition date, where the cohort has one.
            **extra: Cohort-specific fields (`body_part`, `voxel_spacing_mm`,
                `note_category`, ...). Kept as given.

        Returns:
            The event, so a caller can keep a handle on it.

        Raises:
            SubjectRecordError: If the modality is unknown, the path does not sit
                under it, or the filename breaks the temporal convention. Each of
                these produces output Tier-3 silently skips, so they fail here.
        """
        if modality not in VALID_MODALITIES:
            raise SubjectRecordError(
                f"{self.dataset}/{self.subject_id}: unknown modality {modality!r}; "
                f"expected one of {sorted(VALID_MODALITIES)}"
            )
        rel = rel_path.replace("\\", "/").lstrip("/")
        head = rel.split("/", 1)[0]
        if head != modality:
            raise SubjectRecordError(
                f"{self.dataset}/{self.subject_id}: event rel_path {rel!r} does not "
                f"start with its modality {modality!r}; Tier-3 reads <subject>/{modality}/"
            )
        name = rel.rsplit("/", 1)[-1]
        if not self._name_is_canonical(name):
            raise SubjectRecordError(
                f"{self.dataset}/{self.subject_id}: filename {name!r} carries no "
                "canonical temporal prefix (YYYY-MM-DD[THHMM]_d±NNNNN_<descriptor>), "
                "no date span, and is not static_*"
            )
        if any(e["rel_path"] == rel for e in self.events):
            raise SubjectRecordError(
                f"{self.dataset}/{self.subject_id}: duplicate event for {rel!r}"
            )
        event: dict[str, Any] = {
            "modality": modality,
            "rel_path": rel,
            "days_from_t0": float(days_from_t0),
        }
        if acq_date_iso is not None:
            event["acq_date_iso"] = str(acq_date_iso)
        event.update(extra)
        self.events.append(event)
        return event

    @staticmethod
    def _name_is_canonical(name: str) -> bool:
        return bool(
            name.startswith(_UNTIMED_PREFIXES)
            or TEMPORAL_PREFIX_RE.match(name)
            or SPAN_PREFIX_RE.match(name)
        )

    @property
    def modalities_present(self) -> list[str]:
        """Derived from the events, never declared.

        Two cohorts got this wrong while declaring it by hand, in opposite
        directions: one omitted it entirely, another listed a modality it had not
        written. Deriving it removes both.
        """
        return sorted({str(e["modality"]) for e in self.events})

    def validate(self, *, subject_dir: Path | None = None) -> list[str]:
        """Everything wrong with this record, as actionable lines.

        Args:
            subject_dir: When given, each event's `rel_path` is checked to exist
                beneath it. Skipped when absent, so a record can be validated
                before its files are staged.

        Returns:
            Problems found; empty when the record is sound.
        """
        problems: list[str] = []
        where = f"{self.dataset}/{self.subject_id}"
        if not str(self.subject_id).strip():
            problems.append("subject_id is empty")
        if not str(self.t0_iso).strip() or str(self.t0_iso).lower() == "none":
            problems.append(
                f"{where}: t0_iso is {self.t0_iso!r}; Tier-3 has nothing to anchor "
                "offsets to. Use a documented synthetic epoch if the cohort has no dates."
            )
        if not str(self.t0_source).strip():
            problems.append(
                f"{where}: t0_source is empty, so a synthetic anchor is "
                "indistinguishable from a real one"
            )
        for i, event in enumerate(self.events):
            missing = [k for k in _REQUIRED_EVENT_KEYS if k not in event]
            if missing:
                problems.append(f"{where}: event {i} missing {', '.join(missing)}")
        if subject_dir is not None:
            for event in self.events:
                target = subject_dir / str(event["rel_path"])
                if not target.is_file():
                    problems.append(
                        f"{where}: event names {event['rel_path']!r} but no such file "
                        f"exists under {subject_dir}"
                    )
        return problems

    def write(self, *, check_files: bool = True) -> Path:
        """Write this subject's `subject_timeline.json`, atomically.

        The canonical fields go through `write_subject_timeline`, so the schema
        cannot be partially filled; `events` and `num_events` are then added, since
        `tensorize` looks events up by `rel_path` and the canonical schema has no
        slot for them.

        Args:
            check_files: Verify every event's file exists before writing. Turn it
                off only when the files are staged after the record is written.

        Returns:
            Path of the written timeline.

        Raises:
            SubjectRecordError: If the record would produce unreadable output.
        """
        subject_dir = get_subject_root(self.dataset, "2_preprocessed", self.subject_id)
        problems = self.validate(subject_dir=subject_dir if check_files else None)
        if problems:
            raise SubjectRecordError(
                f"refusing to write {self.dataset}/{self.subject_id}:\n  "
                + "\n  ".join(problems)
            )

        tl_path = write_subject_timeline(
            dataset=self.dataset,
            tier="2_preprocessed",
            subject_id=self.subject_id,
            t0_iso=self.t0_iso,
            t0_source=self.t0_source,
            date_shift_note=self.date_shift_note,
            static_covariates=self.static_covariates,
            censoring=self.censoring,
            modalities_present=self.modalities_present,
        )
        doc = json.loads(tl_path.read_text(encoding="utf-8"))
        ordered = sorted(self.events, key=lambda e: str(e["rel_path"]))
        doc["num_events"] = len(ordered)
        doc["events"] = ordered
        tmp = tl_path.parent / ".tmp_subject_timeline.json"
        tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        tmp.replace(tl_path)
        return tl_path
