"""Value parsing for ADNI's tabular tables.

`ehr_tab_utils` is the ADNI arm of Tier-2, and these are the functions that turn
a CSV cell into a number the model will treat as a measurement. They are small,
pure, and were entirely untested, which is an awkward combination: a parsing rule
that is slightly wrong produces a column of plausible floats rather than an error.

`_parse_numeric` carries a clinical encoding decision as well as a parsing one.
It maps diagnosis codes onto an ordered scale (`CN` 0.0, `MCI` 1.0, `LMCI` 1.5,
`AD` 2.0), so the model reads diagnosis as a magnitude. That is a defensible
choice for a severity axis and a surprising one to meet by accident, so it is
pinned here where it can be found.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from mulbio.data.ehr_tab_utils import (
    _build_rid_to_ptid,
    _detect_long_value_cols,
    _normalize_date,
    _parse_numeric,
    discover_adnimerge_csvs,
)

# --- dates ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2015-03-04", "2015-03-04"),
        ("03/04/2015", "2015-03-04"),
        ("2015/03/04", "2015-03-04"),
        ("2015-03-04 11:22:33", "2015-03-04"),
        ("  2015-03-04  ", "2015-03-04"),
    ],
)
def test_the_accepted_date_formats_all_normalise(raw: str, expected: str) -> None:
    assert _normalize_date(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "NA", "nan", "NULL", "-4", "-1"])
def test_a_missing_date_is_none_rather_than_a_guess(raw: str) -> None:
    """`-4` and `-1` are ADNI's missing codes, not dates in 1999.

    The explicit sentinel list in `_normalize_date` is belt-and-braces: none of
    these strings parse under any of the accepted formats either, so removing it
    changes nothing. This pins the outcome rather than the mechanism.
    """
    assert _normalize_date(raw) is None


def test_an_unparseable_date_is_none_not_an_exception() -> None:
    """One malformed cell must not abort a cohort-wide preprocess."""
    assert _normalize_date("not a date") is None
    assert _normalize_date("31/31/2015") is None


# --- numbers ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("CN", 0.0), ("NL", 0.0), ("SMC", 0.5), ("MCI", 1.0), ("LMCI", 1.5), ("AD", 2.0)],
)
def test_diagnosis_codes_map_onto_an_ordered_severity_scale(raw: str, expected: float) -> None:
    """Diagnosis becomes a magnitude, so the spacing between codes is a modelling choice."""
    assert _parse_numeric(raw) == pytest.approx(expected)
    assert _parse_numeric(raw.lower()) == pytest.approx(expected), "matching is case-sensitive"


@pytest.mark.parametrize("raw", ["YES", "True", "pos", "POSITIVE"])
def test_affirmative_strings_become_one(raw: str) -> None:
    assert _parse_numeric(raw) == 1.0


@pytest.mark.parametrize("raw", ["NO", "false", "neg", "NEGATIVE"])
def test_negative_strings_become_zero(raw: str) -> None:
    assert _parse_numeric(raw) == 0.0


@pytest.mark.parametrize(
    ("raw", "expected"), [("<42", 42.0), (">1200", 1200.0), ("=7.5", 7.5), ("3.25", 3.25)]
)
def test_an_inequality_qualifier_is_stripped_to_its_numeric_core(
    raw: str, expected: float
) -> None:
    """Assay results below a detection limit arrive as `<42` and still carry a value."""
    assert _parse_numeric(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", "  ", "NA", "nan", "NULL", "."])
def test_a_missing_number_is_none(raw: str) -> None:
    assert _parse_numeric(raw) is None


def test_a_non_finite_value_is_rejected() -> None:
    """An infinity reaching a tensor poisons every statistic computed from it."""
    assert _parse_numeric("inf") is None
    assert _parse_numeric("-inf") is None
    assert _parse_numeric("Infinity") is None


def test_free_text_is_none_rather_than_zero() -> None:
    """A comment column silently read as 0.0 would look like a real measurement."""
    assert _parse_numeric("patient declined") is None
    assert _parse_numeric("see notes") is None


@pytest.mark.parametrize("raw", ["-4", "-4.0", "-4.00", "  -4  ", "<-4"])
def test_adnis_missing_code_is_not_a_measurement(raw: str) -> None:
    """`-4` is ADNI's missing code, not a value four units below zero.

    Checked against the parsed value rather than the raw text, so every spelling
    of it is caught. Left as a number it would enter the feature matrix as a real
    reading and drag the column's mean and standard deviation with it.
    """
    assert _parse_numeric(raw) is None


def test_minus_one_is_still_a_measurement() -> None:
    """Deliberately not filtered, and the asymmetry with the date path is the point.

    A date column has no legitimate negative value, so `_normalize_date` can
    discard `-1` for free. A numeric column does: a change score or an asymmetry
    index of -1 is an ordinary result, and filtering those would lose far more
    real data than it saved. `ADNI_MISSING_NUMERIC_VALUES` is where to revisit it.
    """
    assert _parse_numeric("-1") == -1.0
    assert _parse_numeric("-1.0") == -1.0


def test_ordinary_negative_values_survive() -> None:
    for raw, expected in (("-3.9", -3.9), ("-4.1", -4.1), ("-40", -40.0), ("-0.4", -0.4)):
        assert _parse_numeric(raw) == pytest.approx(expected), (
            f"{raw} was filtered; only an exact missing code should be"
        )


# --- table discovery --------------------------------------------------------


def test_a_missing_directory_yields_no_tables(tmp_path: Path) -> None:
    assert discover_adnimerge_csvs(tmp_path / "absent") == []


def test_data_dictionaries_and_derived_tables_are_skipped(tmp_path: Path) -> None:
    """A data dictionary describes columns; parsed as data it is all free text."""
    for name in (
        "ADNIMERGE2_ADSL.csv",
        "ADNIMERGE2_DATADIC.csv",
        "ADNIMERGE2_UCSFFSX_something.csv",
        "ADNIMERGE2_MUSE_volume.csv",
        "PTDEMOG.csv",
    ):
        (tmp_path / name).write_text("a,b\n1,2\n", encoding="utf-8")

    kept = [p.name for p in discover_adnimerge_csvs(tmp_path)]
    assert "ADNIMERGE2_ADSL.csv" in kept
    assert "PTDEMOG.csv" in kept
    for skipped in ("ADNIMERGE2_DATADIC.csv", "ADNIMERGE2_UCSFFSX_something.csv",
                    "ADNIMERGE2_MUSE_volume.csv"):
        assert skipped not in kept, f"{skipped} should not be parsed as data"


def test_discovery_returns_tables_in_name_order(tmp_path: Path) -> None:
    """Order decides which table wins a conflict, so it must not be the filesystem's.

    This records the contract rather than proving it: a filesystem that already
    hands back sorted entries would satisfy it even without the explicit sort.
    """
    for name in ("c.csv", "a.csv", "b.csv"):
        (tmp_path / name).write_text("x\n1\n", encoding="utf-8")
    assert [p.name for p in discover_adnimerge_csvs(tmp_path)] == ["a.csv", "b.csv", "c.csv"]


def test_non_csv_files_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "real.csv").write_text("x\n1\n", encoding="utf-8")
    assert [p.name for p in discover_adnimerge_csvs(tmp_path)] == ["real.csv"]


# --- the RID to PTID map ----------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_the_subject_map_comes_only_from_the_demographic_tables(tmp_path: Path) -> None:
    """Any table may carry an RID column; only these two define the mapping."""
    _write_csv(
        tmp_path / "ADSL.csv",
        [{"RID": "1", "PTID": "003_S_1234"}],
        ["RID", "PTID"],
    )
    _write_csv(
        tmp_path / "LABS.csv",
        [{"RID": "1", "PTID": "999_S_9999"}],
        ["RID", "PTID"],
    )
    # The lab table goes first deliberately. With it second, `setdefault` would
    # keep the demographic answer either way and this would pass whether or not
    # the table filter existed at all.
    mapping = _build_rid_to_ptid([tmp_path / "LABS.csv", tmp_path / "ADSL.csv"])
    assert mapping == {"1": "003_S_1234"}, (
        "a non-demographic table contributed a subject mapping"
    )


def test_a_malformed_subject_id_is_not_mapped(tmp_path: Path) -> None:
    """`003_S_1234` is the only shape ADNI subject ids take."""
    _write_csv(
        tmp_path / "PTDEMOG.csv",
        [{"RID": "1", "PTID": "garbage"}, {"RID": "2", "PTID": "011_S_0022"}],
        ["RID", "PTID"],
    )
    mapping = _build_rid_to_ptid([tmp_path / "PTDEMOG.csv"])
    assert "1" not in mapping
    assert mapping["2"] == "011_S_0022"


def test_the_first_mapping_for_an_rid_wins(tmp_path: Path) -> None:
    """Two tables disagreeing must resolve the same way on every run."""
    _write_csv(
        tmp_path / "ADSL.csv",
        [{"RID": "1", "PTID": "003_S_1234"}, {"RID": "1", "PTID": "003_S_9999"}],
        ["RID", "PTID"],
    )
    assert _build_rid_to_ptid([tmp_path / "ADSL.csv"])["1"] == "003_S_1234"


def test_a_table_without_the_needed_columns_is_skipped(tmp_path: Path) -> None:
    _write_csv(tmp_path / "ADSL.csv", [{"RID": "1"}], ["RID"])
    assert _build_rid_to_ptid([tmp_path / "ADSL.csv"]) == {}


# --- long-format detection --------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (["PARAMCD", "AVAL"], ("PARAMCD", "AVAL")),
        (["TESTCD", "STRESN"], ("TESTCD", "STRESN")),
        (["LABTEST", "RESULT"], ("LABTEST", "RESULT")),
        (["paramcd", "aval"], ("paramcd", "aval")),
    ],
)
def test_a_long_format_table_is_recognised(
    fields: list[str], expected: tuple[str, str]
) -> None:
    """Long format puts the measurement's name in one column and its value in another."""
    assert _detect_long_value_cols(fields) == expected


def test_a_wide_table_is_not_mistaken_for_a_long_one() -> None:
    assert _detect_long_value_cols(["RID", "EXAMDATE", "MMSE", "CDRSB"]) is None


def test_a_key_column_without_a_value_column_is_not_a_long_table() -> None:
    """Half a long-format table would pair every key with nothing."""
    assert _detect_long_value_cols(["PARAMCD", "RID", "EXAMDATE"]) is None
