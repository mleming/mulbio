"""Two timeline helpers whose mistakes shift when things happened.

`normalize_dicom_dt` reads the DICOM date and time fields off a scan. Everything
temporal about an imaging event follows from it, and a time that silently fails
to parse costs the hour-of-day while leaving the date looking fine.

`rebase_subject_t0_if_earlier` is the sharper one. A subject's `t0` is the origin
every day offset is measured from, and it is encoded into each Tier-3 filename as
`d±NNNNN`. When a later ETL pass finds an *earlier* first event, `t0` moves and
every existing filename for that subject has to move with it -- otherwise the
files on disk claim offsets measured from an origin that no longer exists, and
the subject's timeline silently compresses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import mulbio.data.utils as data_utils
from mulbio.data.utils import normalize_dicom_dt, rebase_subject_t0_if_earlier

DATASET = "rebasetest"


# --- DICOM date and time ----------------------------------------------------


@pytest.mark.parametrize("raw", ["20150304", "2015-03-04", "2015/03/04", " 20150304 "])
def test_the_dicom_date_formats_all_normalise(raw: str) -> None:
    """DICOM DA is `YYYYMMDD`, but exports arrive punctuated in several ways."""
    assert normalize_dicom_dt(raw) == "2015-03-04"


@pytest.mark.parametrize("raw", [None, "", "   ", "2015", "201503"])
def test_a_date_too_short_to_be_a_day_is_none(raw: str | None) -> None:
    """A year or a month is not an acquisition date; guessing a day would invent one."""
    assert normalize_dicom_dt(raw) is None


def test_an_impossible_date_is_rejected() -> None:
    assert normalize_dicom_dt("20151345") is None


@pytest.mark.parametrize(
    ("time_str", "expected"),
    [
        ("114530", "2015-03-04T11:45:30"),
        ("1145", "2015-03-04T11:45:00"),
        ("114530.750000", "2015-03-04T11:45:30"),
        ("11:45:30", "2015-03-04T11:45:30"),
        ("094530", "2015-03-04T09:45:30"),
    ],
)
def test_a_dicom_time_is_appended_to_the_date(time_str: str, expected: str) -> None:
    """DICOM TM is `HHMMSS.frac`; the fraction is below any useful resolution here."""
    assert normalize_dicom_dt("20150304", time_str) == expected


@pytest.mark.parametrize("time_str", ["", None, "99", "254530", "116130"])
def test_an_unusable_time_leaves_the_date_alone(time_str: str | None) -> None:
    """A malformed time must cost the hour, not the whole acquisition date."""
    assert normalize_dicom_dt("20150304", time_str) == "2015-03-04"


def test_midnight_is_treated_as_an_absent_time() -> None:
    """A DICOM TM of all zeros is how exporters write 'not recorded'.

    Pinning current behaviour: a genuine midnight scan loses its time here, which
    is the deliberate trade for not reading thousands of unset fields as 00:00.
    """
    assert normalize_dicom_dt("20150304", "000000") == "2015-03-04"
    assert normalize_dicom_dt("20150304", "0000") == "2015-03-04"
    assert normalize_dicom_dt("20150304", "000130") == "2015-03-04T00:01:30"


# --- rebasing a subject's origin --------------------------------------------


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(data_utils, "DATA_ROOT", tmp_path)
    return tmp_path


def _subject(sid: str, t0_iso: str, files: dict[str, list[str]]) -> Path:
    root = data_utils.get_subject_root(DATASET, "3_tensor", sid)
    root.mkdir(parents=True, exist_ok=True)
    (root / "subject_timeline.json").write_text(
        json.dumps({"dataset": DATASET, "subject_id": sid, "t0_iso": t0_iso}),
        encoding="utf-8",
    )
    for mod, names in files.items():
        (root / mod).mkdir(parents=True, exist_ok=True)
        for name in names:
            (root / mod / name).write_text("x", encoding="utf-8")
    return root


def test_a_later_candidate_leaves_the_origin_where_it_is(data_root: Path) -> None:
    """`t0` is the earliest event; a later one does not move it."""
    _subject("S1", "2015-01-01T00:00:00", {"im": ["2015-01-11_d+00010_t1.nii.gz"]})
    resolved = rebase_subject_t0_if_earlier(
        DATASET, "3_tensor", "S1", "2015-06-01T00:00:00"
    )
    assert resolved == "2015-01-01T00:00:00"


def test_an_earlier_candidate_moves_the_origin_and_the_filenames(
    data_root: Path,
) -> None:
    """The offset in each filename is measured from `t0`, so it moves with it.

    Left alone, a file saying `d+00010` would claim ten days after an origin that
    is now ten days earlier, and the subject's events would all appear to have
    happened sooner than they did.
    """
    root = _subject(
        "S1",
        "2015-01-01T00:00:00",
        {
            "im": ["2015-01-11_d+00010_t1.nii.gz"],
            "ehr_txt": ["2015-01-06_d+00005_note.json"],
        },
    )
    resolved = rebase_subject_t0_if_earlier(
        DATASET, "3_tensor", "S1", "2014-12-22T00:00:00"
    )
    assert resolved == "2014-12-22T00:00:00"

    im_names = [p.name for p in (root / "im").iterdir()]
    txt_names = [p.name for p in (root / "ehr_txt").iterdir()]
    # 2015-01-11 is 20 days after 2014-12-22; 2015-01-06 is 15.
    assert im_names == ["2015-01-11_d+00020_t1.nii.gz"], im_names
    assert txt_names == ["2015-01-06_d+00015_note.json"], txt_names


def test_the_acquisition_date_in_the_name_is_not_rewritten(data_root: Path) -> None:
    """Only the offset is relative to `t0`; the date is when the scan happened."""
    root = _subject(
        "S1", "2015-01-01T00:00:00", {"im": ["2015-01-11_d+00010_t1.nii.gz"]}
    )
    rebase_subject_t0_if_earlier(DATASET, "3_tensor", "S1", "2014-12-22T00:00:00")
    assert [p.name for p in (root / "im").iterdir()][0].startswith("2015-01-11_")


def test_a_double_extension_survives_the_rename(data_root: Path) -> None:
    """`.nii.gz` is two suffixes and the rename has a branch for it.

    Checked: that branch is currently unobservable. The generic path splits
    `scan.nii.gz` into stem `scan.nii` + suffix `.gz`, and `format_temporal_filename`
    passes the descriptor through unsanitised, so both branches reassemble the same
    name. The test pins the outcome rather than the branch -- it would catch a
    descriptor sanitiser that started stripping the inner `.nii`.
    """
    root = _subject(
        "S1", "2015-01-01T00:00:00", {"im": ["2015-01-11_d+00010_scan.nii.gz"]}
    )
    rebase_subject_t0_if_earlier(DATASET, "3_tensor", "S1", "2014-12-22T00:00:00")
    assert [p.name for p in (root / "im").iterdir()][0].endswith("_scan.nii.gz")


def test_a_file_outside_the_convention_is_left_untouched(data_root: Path) -> None:
    """A static genomic tensor has no offset to rebase."""
    root = _subject(
        "S1",
        "2015-01-01T00:00:00",
        {"gen": ["static_gen.pt"], "im": ["2015-01-11_d+00010_t1.nii.gz"]},
    )
    rebase_subject_t0_if_earlier(DATASET, "3_tensor", "S1", "2014-12-22T00:00:00")
    assert [p.name for p in (root / "gen").iterdir()] == ["static_gen.pt"]


def test_a_timeline_with_no_usable_origin_takes_the_candidate(data_root: Path) -> None:
    """A `t0_iso` of `null` is a timeline written before any event was dated.

    Trusting it would send a JSON `None` into `parse_iso_timestamp` and take the
    whole cohort run down on one malformed subject.
    """
    root = data_utils.get_subject_root(DATASET, "3_tensor", "S3")
    root.mkdir(parents=True, exist_ok=True)
    (root / "subject_timeline.json").write_text(
        json.dumps({"dataset": DATASET, "subject_id": "S3", "t0_iso": None}),
        encoding="utf-8",
    )
    assert (
        rebase_subject_t0_if_earlier(DATASET, "3_tensor", "S3", "2015-05-05T00:00:00")
        == "2015-05-05T00:00:00"
    )


def test_a_subject_with_no_timeline_takes_the_candidate(data_root: Path) -> None:
    """Nothing recorded yet means nothing to compare against."""
    data_utils.get_subject_root(DATASET, "3_tensor", "S2").mkdir(
        parents=True, exist_ok=True
    )
    assert (
        rebase_subject_t0_if_earlier(DATASET, "3_tensor", "S2", "2015-05-05T00:00:00")
        == "2015-05-05T00:00:00"
    )
