"""Every cohort's `2_preprocess.py` must leave the same shape behind.

Eleven cohorts write `2_preprocessed/` independently and Tier-3 reads them as if
they were interchangeable. They are not: six use none of the shared path helpers
and one writes no `subject_timeline.json` at all. These tests pin the contract
from both ends -- the validator catches each way a tree can be wrong, and a
parametrized pass runs it over whichever cohorts are actually present on the
machine, so on a box with real data every cohort is checked for real.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mulbio.data.tier2_contract import (
    REQUIRED_TIMELINE_FIELDS,
    validate_tier2_cohort,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = REPO_ROOT / "datasets"
COHORTS = sorted(p.parent.name for p in DATASETS.glob("*/2_preprocess.py"))


def _timeline(subject_id: str, mods: list[str]) -> dict:
    return {
        "subject_id": subject_id,
        "dataset": "unit",
        "t0_iso": "2015-01-02",
        "t0_source": "unit",
        "date_shift_note": "",
        "modalities_present": sorted(mods),
        "static_covariates": {},
        "censoring": {},
    }


def _cohort(tmp_path: Path, *, subject: str = "S1", mods: dict[str, list[str]] | None = None,
            timeline: dict | None = None, write_timeline: bool = True) -> Path:
    """Build a minimal well-formed cohort, which individual tests then break."""
    mods = {"im": ["2015-01-02_d+00000_t1.nii.gz"]} if mods is None else mods
    root = tmp_path / "unit"
    subj = root / "2_preprocessed" / subject
    subj.mkdir(parents=True)
    for modality, files in mods.items():
        (subj / modality).mkdir()
        for name in files:
            (subj / modality / name).write_bytes(b"x")
    if write_timeline:
        payload = timeline if timeline is not None else _timeline(subject, list(mods))
        (subj / "subject_timeline.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_a_well_formed_cohort_passes(tmp_path: Path) -> None:
    """The baseline: if this fails, every other result here is meaningless."""
    report = validate_tier2_cohort(_cohort(tmp_path))
    assert report.ok, report.errors
    assert report.subjects == 1 and report.files_checked == 1


def test_it_accepts_either_path_form(tmp_path: Path) -> None:
    """`datasets/<cohort>` and `.../2_preprocessed` are both natural to type."""
    root = _cohort(tmp_path)
    assert validate_tier2_cohort(root).ok
    assert validate_tier2_cohort(root / "2_preprocessed").ok


def test_a_missing_timeline_is_caught(tmp_path: Path) -> None:
    """`mimic_iv` writes none today; Tier-3 then has no t0 for the subject."""
    report = validate_tier2_cohort(_cohort(tmp_path, write_timeline=False))
    assert not report.ok
    assert any("no subject_timeline.json" in e for e in report.errors)


@pytest.mark.parametrize("field", REQUIRED_TIMELINE_FIELDS)
def test_every_required_timeline_field_is_enforced(tmp_path: Path, field: str) -> None:
    """Each field is read by Tier-3, so each absence has to be a failure."""
    payload = _timeline("S1", ["im"])
    payload.pop(field)
    report = validate_tier2_cohort(_cohort(tmp_path, timeline=payload))
    assert not report.ok
    assert any(field in e for e in report.errors), report.errors


def test_a_filename_without_a_temporal_prefix_is_caught(tmp_path: Path) -> None:
    """The prefix is how Tier-3 orders a subject's record in time."""
    report = validate_tier2_cohort(_cohort(tmp_path, mods={"im": ["brain.nii.gz"]}))
    assert not report.ok
    assert any("no canonical temporal prefix" in e for e in report.errors)


@pytest.mark.parametrize(
    "name",
    [
        "2015-01-02_d+00000_t1.nii.gz",
        "2015-01-02T1330_d-00042_flair.nii.gz",
        "2015-01-02_to_2015-03-04_labs.csv",
        "static_germline.vcf.gz",
        "manifest.json",
    ],
)
def test_legitimate_filenames_are_accepted(tmp_path: Path, name: str) -> None:
    """Timestamps, spans, static files and bookkeeping all have to pass."""
    report = validate_tier2_cohort(_cohort(tmp_path, mods={"im": [name]}))
    assert report.ok, report.errors


def test_an_unknown_modality_directory_is_caught(tmp_path: Path) -> None:
    report = validate_tier2_cohort(_cohort(tmp_path, mods={"imaging": ["static_x.nii"]}))
    assert not report.ok
    assert any("not a valid modality directory" in e for e in report.errors)


def test_a_modality_on_disk_but_absent_from_the_timeline_is_caught(tmp_path: Path) -> None:
    """The quiet one: the data is there and Tier-3 never reads it."""
    root = _cohort(tmp_path, mods={"im": ["static_a.nii"], "gen": ["static_b.vcf"]},
                   timeline=_timeline("S1", ["im"]))
    report = validate_tier2_cohort(root)
    assert not report.ok
    assert any("absent from modalities_present" in e for e in report.errors)


def test_a_timeline_claiming_a_modality_that_is_not_there_is_caught(tmp_path: Path) -> None:
    root = _cohort(tmp_path, mods={"im": ["static_a.nii"]},
                   timeline=_timeline("S1", ["im", "gen"]))
    report = validate_tier2_cohort(root)
    assert not report.ok
    assert any("no such directory exists" in e for e in report.errors)


def test_a_timeline_naming_the_wrong_subject_is_caught(tmp_path: Path) -> None:
    """Copy-paste between cohorts produces exactly this."""
    root = _cohort(tmp_path, subject="S1", timeline=_timeline("S2", ["im"]))
    report = validate_tier2_cohort(root)
    assert not report.ok
    assert any("sits in a directory named" in e for e in report.errors)


def test_a_stray_file_at_subject_level_is_caught(tmp_path: Path) -> None:
    root = _cohort(tmp_path)
    (root / "2_preprocessed" / "S1" / "notes.txt").write_text("x")
    report = validate_tier2_cohort(root)
    assert not report.ok
    assert any("file at subject level" in e for e in report.errors)


def test_an_unparsable_timeline_is_caught(tmp_path: Path) -> None:
    root = _cohort(tmp_path)
    (root / "2_preprocessed" / "S1" / "subject_timeline.json").write_text("{not json")
    report = validate_tier2_cohort(root)
    assert not report.ok
    assert any("unreadable timeline" in e for e in report.errors)


def test_an_absent_cohort_fails_rather_than_passing_vacuously(tmp_path: Path) -> None:
    """A checker that passes on nothing is worse than no checker."""
    report = validate_tier2_cohort(tmp_path / "does_not_exist")
    assert not report.ok
    assert any("no 2_preprocessed directory" in e for e in report.errors)


def test_an_empty_cohort_fails_rather_than_passing_vacuously(tmp_path: Path) -> None:
    (tmp_path / "unit" / "2_preprocessed").mkdir(parents=True)
    report = validate_tier2_cohort(tmp_path / "unit")
    assert not report.ok
    assert any("no subject directories" in e for e in report.errors)


def test_in_progress_temp_files_are_ignored(tmp_path: Path) -> None:
    """A run in flight must not be reported as a malformed cohort."""
    root = _cohort(tmp_path)
    (root / "2_preprocessed" / "S1" / "im" / ".tmp_partial.nii.gz").write_bytes(b"x")
    assert validate_tier2_cohort(root).ok


def test_max_subjects_bounds_the_walk(tmp_path: Path) -> None:
    """A cohort can hold tens of thousands of subjects."""
    root = tmp_path / "unit"
    for i in range(5):
        subj = root / "2_preprocessed" / f"S{i}"
        (subj / "im").mkdir(parents=True)
        (subj / "im" / "static_a.nii").write_bytes(b"x")
        (subj / "subject_timeline.json").write_text(json.dumps(_timeline(f"S{i}", ["im"])))
    assert validate_tier2_cohort(root).subjects == 5
    assert validate_tier2_cohort(root, max_subjects=2).subjects == 2


# --- the cohorts themselves -------------------------------------------------


@pytest.mark.parametrize("cohort", COHORTS)
def test_each_cohorts_real_output_conforms(cohort: str) -> None:
    """Run the contract over real output when a machine has it.

    Skips where a cohort has not been preprocessed, which is every CI runner and
    most laptops. On the box that actually holds the data this is the test that
    matters, and it is the reason the validator lives in the package rather than
    in this file.
    """
    root = DATASETS / cohort
    if not (root / "2_preprocessed").is_dir():
        pytest.skip(f"{cohort} has no 2_preprocessed output on this machine")
    report = validate_tier2_cohort(root, max_subjects=25)
    assert report.ok, "\n".join([report.summary(), *report.errors[:20]])


def test_the_cohort_list_is_not_empty() -> None:
    """Guards the parametrization above: no cohorts means every case silently vanishes."""
    assert len(COHORTS) >= 10, COHORTS
