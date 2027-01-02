"""`SubjectRecord` is the standard, so it has to refuse everything the cohorts got wrong.

Each test here corresponds to a defect found in a real `2_preprocess.py`:
`abide` omitted `modalities_present`, `openneuro` omitted `t0_source`,
`rsna_ich` wrote `t0_iso: None` and named files outside the temporal convention.
The class exists to make those unrepresentable, which is only true if it checks.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import mulbio.data.utils as data_utils
from mulbio.data.subject_record import SubjectRecord, SubjectRecordError
from mulbio.data.tier2_contract import validate_tier2_cohort


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`DATA_ROOT` is a module constant with no environment override."""
    monkeypatch.setattr(data_utils, "DATA_ROOT", tmp_path)
    return tmp_path


def _record(**kw) -> SubjectRecord:
    params = {
        "dataset": "unit",
        "subject_id": "S1",
        "t0_iso": "2015-01-02",
        "t0_source": "unit_visit",
    }
    params.update(kw)
    return SubjectRecord(**params)


def _stage(tmp_path: Path, rel: str, subject: str = "S1") -> Path:
    path = tmp_path / "unit" / "2_preprocessed" / subject / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_a_written_record_satisfies_the_tier2_contract(tmp_path: Path) -> None:
    """The two halves must agree, or one of them is wrong."""
    rec = _record()
    rec.add_event("im", "im/brain/2015-01-02_d+00000_t1.nii.gz", days_from_t0=0.0)
    _stage(tmp_path, "im/brain/2015-01-02_d+00000_t1.nii.gz")
    rec.write()
    report = validate_tier2_cohort(tmp_path / "unit")
    assert report.ok, report.errors


def test_modalities_present_is_derived_not_declared(tmp_path: Path) -> None:
    """`abide` omitted this field and `openneuro` could have declared it wrongly."""
    rec = _record()
    rec.add_event("im", "im/brain/2015-01-02_d+00000_t1.nii.gz", days_from_t0=0.0)
    rec.add_event("gen", "gen/static_variants.npz", days_from_t0=0.0)
    assert rec.modalities_present == ["gen", "im"]
    for rel in ("im/brain/2015-01-02_d+00000_t1.nii.gz", "gen/static_variants.npz"):
        _stage(tmp_path, rel)
    doc = json.loads(rec.write().read_text(encoding="utf-8"))
    assert doc["modalities_present"] == ["gen", "im"]


def test_every_canonical_field_is_written(tmp_path: Path) -> None:
    """A cohort cannot omit a field it never has to name."""
    rec = _record(static_covariates={"age": 70}, censoring={"dead": False},
                  date_shift_note="shifted")
    rec.add_event("im", "im/static_atlas.nii.gz", days_from_t0=0.0)
    _stage(tmp_path, "im/static_atlas.nii.gz")
    doc = json.loads(rec.write().read_text(encoding="utf-8"))
    for key in ("subject_id", "dataset", "t0_iso", "t0_source", "date_shift_note",
                "modalities_present", "static_covariates", "censoring"):
        assert key in doc, key
    assert doc["static_covariates"] == {"age": 70}
    assert doc["censoring"] == {"dead": False}


def test_events_survive_for_tensorize(tmp_path: Path) -> None:
    """`tensorize` joins events to files by `rel_path`; losing them loses the data."""
    rec = _record()
    for i in (2, 1):
        rel = f"im/brain/2015-01-0{i}_d+0000{i}_t1.nii.gz"
        rec.add_event("im", rel, days_from_t0=float(i), body_part="brain")
        _stage(tmp_path, rel)
    doc = json.loads(rec.write().read_text(encoding="utf-8"))
    assert doc["num_events"] == 2
    assert [e["rel_path"] for e in doc["events"]] == sorted(e["rel_path"] for e in rec.events)
    assert doc["events"][0]["body_part"] == "brain"


def test_a_null_t0_is_refused(tmp_path: Path) -> None:
    """`rsna_ich` wrote `t0_iso: None`, leaving Tier-3 nothing to anchor to."""
    rec = _record(t0_iso="")
    rec.add_event("im", "im/static_x.nii", days_from_t0=0.0)
    _stage(tmp_path, "im/static_x.nii")
    with pytest.raises(SubjectRecordError, match="t0_iso"):
        rec.write()


def test_an_empty_t0_source_is_refused(tmp_path: Path) -> None:
    """Without it a synthetic epoch is indistinguishable from a real date."""
    rec = _record(t0_source="")
    rec.add_event("im", "im/static_x.nii", days_from_t0=0.0)
    _stage(tmp_path, "im/static_x.nii")
    with pytest.raises(SubjectRecordError, match="t0_source"):
        rec.write()


def test_an_unknown_modality_is_refused() -> None:
    with pytest.raises(SubjectRecordError, match="unknown modality"):
        _record().add_event("imaging", "imaging/x.nii", days_from_t0=0.0)


def test_a_path_outside_its_modality_is_refused() -> None:
    """Tier-3 reads `<subject>/<modality>/`, so a mismatched path is invisible."""
    with pytest.raises(SubjectRecordError, match="does not .*start with"):
        _record().add_event("im", "gen/2015-01-02_d+00000_x.nii", days_from_t0=0.0)


@pytest.mark.parametrize(
    "name",
    ["brain.nii.gz", "t0_rsna_ct_123.nii.gz", "2015-01-02_t1.nii.gz", "scan_d+00000.nii"],
)
def test_a_non_canonical_filename_is_refused(name: str) -> None:
    """`rsna_ich` shipped `t0_rsna_ct_*`, which Tier-3 cannot order in time."""
    with pytest.raises(SubjectRecordError, match="canonical temporal prefix"):
        _record().add_event("im", f"im/brain/{name}", days_from_t0=0.0)


@pytest.mark.parametrize(
    "name",
    [
        "2015-01-02_d+00000_t1.nii.gz",
        "2015-01-02T1330_d-00042_flair.nii.gz",
        "2015-01-02_to_2015-03-04_labs.csv",
        "static_variants.npz",
    ],
)
def test_legitimate_filenames_are_accepted(name: str) -> None:
    rec = _record()
    rec.add_event("im", f"im/{name}", days_from_t0=0.0)
    assert rec.events[0]["rel_path"] == f"im/{name}"


def test_a_duplicate_event_is_refused() -> None:
    """Two series writing the same path means one overwrote the other."""
    rec = _record()
    rec.add_event("im", "im/static_x.nii", days_from_t0=0.0)
    with pytest.raises(SubjectRecordError, match="duplicate"):
        rec.add_event("im", "im/static_x.nii", days_from_t0=0.0)


def test_an_event_naming_a_missing_file_is_refused(tmp_path: Path) -> None:
    """An event Tier-3 will look up and not find is worse than no event."""
    rec = _record()
    rec.add_event("im", "im/static_absent.nii", days_from_t0=0.0)
    with pytest.raises(SubjectRecordError, match="no such file"):
        rec.write()


def test_file_checking_can_be_deferred(tmp_path: Path) -> None:
    """Some cohorts stage files after writing the record."""
    rec = _record()
    rec.add_event("im", "im/static_later.nii", days_from_t0=0.0)
    assert rec.write(check_files=False).is_file()


def test_the_write_is_atomic(tmp_path: Path) -> None:
    """A crash mid-write must not leave a half-parsed timeline."""
    rec = _record()
    rec.add_event("im", "im/static_x.nii", days_from_t0=0.0)
    _stage(tmp_path, "im/static_x.nii")
    path = rec.write()
    assert json.loads(path.read_text(encoding="utf-8"))
    assert not list(path.parent.glob(".tmp_*"))


def test_rewriting_replaces_rather_than_accumulates(tmp_path: Path) -> None:
    """A re-run must not double a subject's events."""
    rec = _record()
    rec.add_event("im", "im/static_x.nii", days_from_t0=0.0)
    _stage(tmp_path, "im/static_x.nii")
    rec.write()
    doc = json.loads(rec.write().read_text(encoding="utf-8"))
    assert doc["num_events"] == 1


def test_validate_reports_every_problem_at_once(tmp_path: Path) -> None:
    """Fixing one defect per run is how a twelve-cohort migration stalls."""
    rec = _record(t0_iso="", t0_source="")
    rec.add_event("im", "im/static_absent.nii", days_from_t0=0.0)
    problems = rec.validate(subject_dir=tmp_path / "unit" / "2_preprocessed" / "S1")
    assert len(problems) >= 3
    joined = " ".join(problems)
    assert "t0_iso" in joined and "t0_source" in joined and "no such file" in joined


def test_windows_separators_are_normalised() -> None:
    rec = _record()
    rec.add_event("im", "im\\brain\\static_x.nii", days_from_t0=0.0)
    assert rec.events[0]["rel_path"] == "im/brain/static_x.nii"
