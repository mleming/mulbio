"""Published train/val/test splits that ship with a cohort.

A locally derived split is reproducible but private: no published baseline ever used
it, so no number computed on it is directly comparable to a paper. Where a cohort
publishes its own split, honouring that split is what makes an external comparison
legitimate rather than merely plausible.

Only cohorts that actually publish a split appear in `OFFICIAL_SPLIT_SOURCES`. For
every other cohort the stratified hash split in `mulbio.data.splits` remains correct
and is used unchanged -- there is nothing to be faithful to.

MIMIC-CXR-JPG ships `mimic-cxr-2.0.0-split.csv.gz`, one row per DICOM, with a
`subject_id` and a `split` of `train` / `validate` / `test`. `datasets/mimic_iv/
1_download.py` already fetches it. The assignment is subject-level: every row for a
subject carries the same fold, and `_read_mimic_cxr_split` enforces that rather than
assuming it.
"""

from __future__ import annotations

import csv
import gzip
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import IO, Any, cast

from mulbio.data.utils import DATA_ROOT

__all__ = [
    "OFFICIAL_SPLIT_SOURCES",
    "OfficialSplitUnavailable",
    "find_official_split_file",
    "has_official_split",
    "load_official_assignment",
    "official_split_source",
    "overlap_with_cohort",
]

#: Cohort -> provenance tag recorded in the written split file. A cohort absent from
#: this mapping publishes no split; do not invent one for it.
OFFICIAL_SPLIT_SOURCES: dict[str, str] = {
    "mimic_iv": "mimic_cxr_2.0.0",
}

MIMIC_CXR_SPLIT_BASENAME = "mimic-cxr-2.0.0-split"

#: MIMIC-CXR names its tuning fold `validate`; mulbio calls it `val`.
_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "validate": "val",
    "val": "val",
    "test": "test",
}


class OfficialSplitUnavailable(RuntimeError):
    """A cohort publishes a split, but it is missing, unreadable, or inconsistent."""


def has_official_split(dataset: str) -> bool:
    """Whether `dataset` publishes a split that mulbio knows how to read."""
    return dataset in OFFICIAL_SPLIT_SOURCES


def official_split_source(dataset: str) -> str | None:
    """Provenance tag for `dataset`'s published split, or None if it publishes none."""
    return OFFICIAL_SPLIT_SOURCES.get(dataset)


def _default_raw_dir(dataset: str) -> Path:
    # Deliberately not `get_tier_dir`, which creates the directory as a side effect;
    # locating a split file must not mutate the tree.
    return DATA_ROOT / dataset / "1_raw"


def _candidate_split_paths(raw_dir: Path) -> list[Path]:
    # `resolve_cxr_dest_dir` mirrors CXR metadata either into `1_raw/mimic_cxr_jpg/`
    # or flat into `1_raw/`; accept both, compressed or not.
    names = (f"{MIMIC_CXR_SPLIT_BASENAME}.csv.gz", f"{MIMIC_CXR_SPLIT_BASENAME}.csv")
    return [d / n for d in (raw_dir / "mimic_cxr_jpg", raw_dir) for n in names]


def find_official_split_file(
    dataset: str, raw_dir: Path | str | None = None
) -> Path | None:
    """Locate the published split file for `dataset`, or None if it is not on disk."""
    if not has_official_split(dataset):
        return None
    root = Path(raw_dir) if raw_dir is not None else _default_raw_dir(dataset)
    for candidate in _candidate_split_paths(root):
        if candidate.is_file():
            return candidate
    return None


def _open_text(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return cast(IO[str], gzip.open(path, "rt", newline="", encoding="utf-8"))
    return path.open("rt", newline="", encoding="utf-8")


def _read_mimic_cxr_split(path: Path) -> dict[str, str]:
    assignment: dict[str, str] = {}
    conflicts: dict[str, set[str]] = {}
    unknown: set[str] = set()

    with _open_text(path) as fh:
        reader = csv.DictReader(fh)
        fields = set(reader.fieldnames or ())
        missing = {"subject_id", "split"} - fields
        if missing:
            raise OfficialSplitUnavailable(
                f"{path} is not a MIMIC-CXR split file: missing column(s) "
                f"{sorted(missing)}; found {sorted(fields)}."
            )
        for row in reader:
            subject_id = (row.get("subject_id") or "").strip()
            if not subject_id:
                continue
            raw_fold = (row.get("split") or "").strip().lower()
            fold = _SPLIT_ALIASES.get(raw_fold)
            if fold is None:
                unknown.add(raw_fold)
                continue
            previous = assignment.get(subject_id)
            if previous is None:
                assignment[subject_id] = fold
            elif previous != fold:
                conflicts.setdefault(subject_id, set()).update((previous, fold))

    if unknown:
        raise OfficialSplitUnavailable(
            f"{path} contains unrecognised split label(s) {sorted(unknown)}; "
            f"expected one of {sorted(set(_SPLIT_ALIASES))}."
        )
    if conflicts:
        shown = sorted(conflicts)[:5]
        raise OfficialSplitUnavailable(
            f"{path} assigns {len(conflicts)} subject(s) to more than one fold "
            f"(e.g. {[(s, sorted(conflicts[s])) for s in shown]}). The published split "
            "is subject-level; a per-image split cannot be honoured without leakage."
        )
    if not assignment:
        raise OfficialSplitUnavailable(f"{path} contains no subject rows.")
    return assignment


_READERS: dict[str, Any] = {"mimic_iv": _read_mimic_cxr_split}


def load_official_assignment(
    dataset: str,
    raw_dir: Path | str | None = None,
    split_path: Path | str | None = None,
) -> dict[str, str]:
    """Read `dataset`'s published split as `{subject_id: "train"|"val"|"test"}`.

    Raises `OfficialSplitUnavailable` when the cohort publishes a split that is not on
    disk, so a run configured for a comparable split never quietly becomes a private
    one. Callers that genuinely want the local split should not call this.
    """
    if not has_official_split(dataset):
        raise OfficialSplitUnavailable(
            f"Cohort {dataset!r} publishes no official split; known cohorts: "
            f"{sorted(OFFICIAL_SPLIT_SOURCES)}."
        )
    path = (
        Path(split_path)
        if split_path is not None
        else find_official_split_file(dataset, raw_dir)
    )
    if path is None:
        root = Path(raw_dir) if raw_dir is not None else _default_raw_dir(dataset)
        raise OfficialSplitUnavailable(
            f"Cohort {dataset!r} publishes an official split, but no split file was found "
            f"under {root}. Looked for: "
            f"{', '.join(p.name for p in _candidate_split_paths(root)[:2])}. Re-run "
            f"`python3 datasets/{dataset}/1_download.py` (it fetches the CXR metadata "
            "even with `--cxr-max-subjects 0`), or pass `use_official_split=False` / set "
            '`"data": {"use_official_split": false}` to accept a local, non-comparable split.'
        )
    if not path.is_file():
        raise OfficialSplitUnavailable(f"Official split file {path} does not exist.")
    return cast(dict[str, str], _READERS[dataset](path))


def overlap_with_cohort(
    assignment: Mapping[str, str],
    subject_ids: Iterable[str],
) -> tuple[int, int]:
    """`(matched, total)` cohort subjects carrying a published fold.

    Zero matches against a non-empty cohort means the two sides key on different
    identifier formats, which would otherwise degrade silently into the hash split.
    """
    subjects = [str(s) for s in subject_ids]
    matched = sum(1 for s in subjects if s in assignment)
    return matched, len(subjects)
