"""One definition of what a Tier-2 cohort must look like, and a check against it.

Eleven cohorts each write `2_preprocessed/` with their own `2_preprocess.py`, and
the only thing keeping those outputs interchangeable is that they agree on a
layout. Nothing enforced that agreement, and they have drifted: six of the eleven
use none of the shared path helpers, and `mimic_iv` writes no
`subject_timeline.json` at all. Tier-3 then reads all of them as if they were the
same shape.

This module states the contract once and checks a tree against it, so a new
cohort has something to conform to and an existing one cannot quietly stop
conforming. It is deliberately usable on real output, not only in tests:

    python -m mulbio.data.tier2_contract datasets/adni

Each finding names the path and what was expected, because "cohort is malformed"
is not something anyone can act on.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from mulbio.data.utils import (
    SPAN_PREFIX_RE,
    TEMPORAL_PREFIX_RE,
    VALID_MODALITIES,
)

__all__ = [
    "REQUIRED_TIMELINE_FIELDS",
    "Tier2Report",
    "main",
    "validate_tier2_cohort",
]

# Written by `write_subject_timeline`; Tier-3 reads all of them.
REQUIRED_TIMELINE_FIELDS = (
    "subject_id",
    "dataset",
    "t0_iso",
    "t0_source",
    "date_shift_note",
    "modalities_present",
    "static_covariates",
    "censoring",
)

TIMELINE_NAME = "subject_timeline.json"

# Files that sit beside the modality directories rather than inside them.
_SUBJECT_LEVEL_ALLOWED = {TIMELINE_NAME, ".DS_Store"}

# A file whose content does not belong to a point in time. `static_*` is the
# documented exemption from the temporal prefix; the rest are bookkeeping.
_UNTIMED_PREFIXES = ("static_",)
_UNTIMED_NAMES = {"manifest.json", "provenance.json", "README.md", ".DS_Store"}


@dataclass
class Tier2Report:
    """What a cohort got wrong, and how much of it was looked at."""

    cohort: str
    root: Path
    subjects: int = 0
    files_checked: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        state = "OK" if self.ok else f"{len(self.errors)} problem(s)"
        return (
            f"{self.cohort}: {state} "
            f"({self.subjects} subject(s), {self.files_checked} file(s) checked)"
        )


def _is_untimed(name: str) -> bool:
    return name.startswith(_UNTIMED_PREFIXES) or name in _UNTIMED_NAMES


def _check_timeline(path: Path, subject_id: str, report: Tier2Report) -> None:
    """Validate one `subject_timeline.json` against the writer's own payload."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report.errors.append(f"{path}: unreadable timeline ({type(exc).__name__}: {exc})")
        return
    if not isinstance(data, dict):
        report.errors.append(f"{path}: timeline must be a JSON object")
        return

    missing = [f for f in REQUIRED_TIMELINE_FIELDS if f not in data]
    if missing:
        report.errors.append(f"{path}: timeline missing field(s) {', '.join(missing)}")

    if data.get("subject_id") not in (None, subject_id):
        report.errors.append(
            f"{path}: timeline says subject_id={data.get('subject_id')!r} "
            f"but it sits in a directory named {subject_id!r}"
        )

    mods = data.get("modalities_present")
    if mods is not None:
        if not isinstance(mods, list) or not all(isinstance(m, str) for m in mods):
            report.errors.append(f"{path}: modalities_present must be a list of strings")
        else:
            unknown = sorted(set(mods) - set(VALID_MODALITIES))
            if unknown:
                report.errors.append(
                    f"{path}: modalities_present names unknown modality/ies "
                    f"{', '.join(unknown)}; valid are {sorted(VALID_MODALITIES)}"
                )
            on_disk = {
                d.name for d in path.parent.iterdir() if d.is_dir() and not d.name.startswith(".")
            }
            claimed_missing = sorted(set(mods) - on_disk)
            if claimed_missing:
                report.errors.append(
                    f"{path}: timeline claims {', '.join(claimed_missing)} "
                    "but no such directory exists"
                )
            unclaimed = sorted((on_disk & set(VALID_MODALITIES)) - set(mods))
            if unclaimed:
                report.errors.append(
                    f"{path}: {', '.join(unclaimed)} present on disk but absent from "
                    "modalities_present, so Tier-3 will not read it"
                )


def validate_tier2_cohort(
    cohort_root: Path, *, max_subjects: int | None = None
) -> Tier2Report:
    """Check one cohort's `2_preprocessed/` tree against the shared contract.

    The contract, in full:

    * `<cohort>/2_preprocessed/<subject_id>/` holds one directory per modality,
      named from `VALID_MODALITIES`, plus `subject_timeline.json`.
    * That timeline carries every field `write_subject_timeline` emits, names the
      subject its directory is named for, and its `modalities_present` agrees
      with the directories that actually exist.
    * Every file inside a modality directory is either untimed (`static_*`, or
      bookkeeping such as `manifest.json`) or carries a canonical temporal
      prefix: `YYYY-MM-DD[THHMM]_d±NNNNN_<descriptor>`, or a span
      `YYYY-MM-DD_to_YYYY-MM-DD_<descriptor>`.

    Args:
        cohort_root: Either `datasets/<cohort>` or its `2_preprocessed`
            subdirectory; both are accepted because both are natural to type.
        max_subjects: Stop after this many subjects. A full cohort can hold tens
            of thousands, and the failure modes this catches are not rare ones.

    Returns:
        A `Tier2Report`. An absent `2_preprocessed` is reported as an error
        rather than as a pass, since a silent pass on nothing is the worst
        outcome for a checker.
    """
    cohort_root = Path(cohort_root)
    tier2 = cohort_root if cohort_root.name == "2_preprocessed" else cohort_root / "2_preprocessed"
    cohort = (tier2.parent.name or str(tier2)).strip()
    report = Tier2Report(cohort=cohort, root=tier2)

    if not tier2.is_dir():
        report.errors.append(f"{tier2}: no 2_preprocessed directory")
        return report

    subjects = sorted(
        d for d in tier2.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    if not subjects:
        report.errors.append(f"{tier2}: no subject directories")
        return report

    for subj in subjects[: max_subjects or len(subjects)]:
        report.subjects += 1
        timeline = subj / TIMELINE_NAME
        if not timeline.is_file():
            report.errors.append(
                f"{subj}: no {TIMELINE_NAME}; Tier-3 has no t0 for this subject"
            )
        else:
            _check_timeline(timeline, subj.name, report)

        for entry in sorted(subj.iterdir()):
            if entry.is_file():
                if entry.name not in _SUBJECT_LEVEL_ALLOWED:
                    report.errors.append(
                        f"{entry}: file at subject level; everything but "
                        f"{TIMELINE_NAME} belongs inside a modality directory"
                    )
                continue
            if entry.name.startswith("."):
                continue
            if entry.name not in VALID_MODALITIES:
                report.errors.append(
                    f"{entry}: not a valid modality directory; expected one of "
                    f"{sorted(VALID_MODALITIES)}"
                )
                continue
            for path in sorted(entry.rglob("*")):
                if not path.is_file() or path.name.startswith(".tmp"):
                    continue
                report.files_checked += 1
                name = path.name
                if _is_untimed(name):
                    continue
                if TEMPORAL_PREFIX_RE.match(name) or SPAN_PREFIX_RE.match(name):
                    continue
                report.errors.append(
                    f"{path}: filename carries no canonical temporal prefix "
                    "(YYYY-MM-DD[THHMM]_d±NNNNN_<descriptor>) and is not static_*"
                )
    return report


def main(argv: list[str] | None = None) -> int:
    """Check one or more cohorts and print what is wrong with each."""
    parser = argparse.ArgumentParser(
        description="Validate Tier-2 cohort layout against the shared contract."
    )
    parser.add_argument("roots", nargs="+", type=Path, help="datasets/<cohort> paths")
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Check at most this many subjects per cohort.",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=20,
        help="Print at most this many problems per cohort.",
    )
    args = parser.parse_args(argv)

    failed = False
    for root in args.roots:
        report = validate_tier2_cohort(root, max_subjects=args.max_subjects)
        print(report.summary())
        for line in report.errors[: args.max_errors]:
            print(f"    {line}")
        if len(report.errors) > args.max_errors:
            print(f"    ... and {len(report.errors) - args.max_errors} more")
        failed |= not report.ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
