"""Reading dcm2niix BIDS sidecars without aborting the cohort.

dcm2niix writes bare `nan`, `-nan`, `inf` and `-inf` for non-finite DICOM floats.
Python's `json` accepts only the capitalised `NaN`, `Infinity` and `-Infinity`
spellings, so a single series with an unset echo time raised `JSONDecodeError`
out of `_convert_dicom_files_to_nifti` and killed a 2,208-case CPTAC run after
the downloads and most of the preprocessing had already completed.

The volume is written before the sidecar is read, so the sidecar is optional
metadata: an unparseable one must cost that series its metadata, never the run.
These tests pin both halves -- that recoverable files are recovered rather than
silently emptied, and that unrecoverable ones degrade to `{}` without raising.

The subtle half is the repair itself. It rewrites unquoted value positions only,
so a series literally described as "Infinity Scan" has to survive untouched; a
naive string replace would corrupt the metadata it was meant to rescue.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "datasets" / "cptac" / "2_preprocess.py"


def _load_cptac_preprocess():
    spec = importlib.util.spec_from_file_location("cptac_preprocess", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cptac_preprocess"] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load_cptac_preprocess()
read_sidecar = mod._read_dcm2niix_sidecar


def _write(tmp_path: Path, text: str, name: str = "vol.json") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# --- the shape that actually crashed ----------------------------------------

# Trimmed from real dcm2niix output; the bare `nan` on the EchoTime line is the
# token that stops Python's parser.
DCM2NIIX_SIDECAR = """{
\t"Modality": "MR",
\t"MagneticFieldStrength": 3,
\t"Manufacturer": "SIEMENS",
\t"SeriesDescription": "AX T1 POST",
\t"ProtocolName": "AX T1 POST",
\t"ScanningSequence": "GR",
\t"EchoTime": nan,
\t"RepetitionTime": 2.3,
\t"StudyDate": "20110427",
\t"BodyPartExamined": "BRAIN"
}"""


def test_the_crashing_sidecar_now_parses(tmp_path: Path) -> None:
    meta = read_sidecar(_write(tmp_path, DCM2NIIX_SIDECAR))
    assert meta, "the sidecar was dropped entirely instead of being repaired"
    assert meta["EchoTime"] is None, "the non-finite value should become null"


def test_the_fields_the_pipeline_reads_survive_the_repair(tmp_path: Path) -> None:
    """`preprocess_cptac_imaging` pulls exactly these off the merged metadata.
    Losing them downgrades the series to filename-derived defaults."""
    meta = read_sidecar(_write(tmp_path, DCM2NIIX_SIDECAR))
    assert meta["Modality"] == "MR"
    assert meta["SeriesDescription"] == "AX T1 POST"
    assert meta["StudyDate"] == "20110427"
    assert meta["BodyPartExamined"] == "BRAIN"


@pytest.mark.parametrize("token", ["nan", "-nan", "inf", "-inf", "infinity", "-infinity"])
def test_every_unparseable_spelling_is_repaired(token: str, tmp_path: Path) -> None:
    """These are the spellings Python rejects, so these are the ones that crashed."""
    meta = read_sidecar(_write(tmp_path, f'{{"EchoTime": {token}, "Modality": "CT"}}'))
    assert meta["EchoTime"] is None, f"{token!r} was not repaired"
    assert meta["Modality"] == "CT"


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_the_spellings_python_accepts_are_left_alone(token: str, tmp_path: Path) -> None:
    """These parse on the first attempt, so the repair never runs and the float
    is preserved. They never reach a written sidecar: the Tier-2 record is
    rebuilt from `str()`-coerced fields, so no non-finite float is serialised.
    """
    meta = read_sidecar(_write(tmp_path, f'{{"EchoTime": {token}, "Modality": "CT"}}'))
    assert isinstance(meta["EchoTime"], float)
    assert meta["Modality"] == "CT"


def test_several_non_finite_values_in_one_file(tmp_path: Path) -> None:
    text = '{"a": nan, "b": 1.5, "c": -inf, "d": "ok", "e": inf}'
    meta = read_sidecar(_write(tmp_path, text))
    assert meta == {"a": None, "b": 1.5, "c": None, "d": "ok", "e": None}


def test_the_repaired_metadata_is_strictly_serialisable(tmp_path: Path) -> None:
    """Substituting float NaN would parse here but re-serialise to bare `NaN`,
    pushing the same defect into the Tier-2 sidecar we write."""
    meta = read_sidecar(_write(tmp_path, DCM2NIIX_SIDECAR))
    round_tripped = json.dumps(meta, allow_nan=False)
    assert "NaN" not in round_tripped and "Infinity" not in round_tripped


# --- the repair must not corrupt what it rescues ----------------------------


def test_non_finite_words_inside_strings_are_untouched(tmp_path: Path) -> None:
    """A naive replace would rewrite the description and the key alike."""
    text = '{"SeriesDescription": "Infinity Scan nan inf", "NaNPolicy": "drop", "x": nan}'
    meta = read_sidecar(_write(tmp_path, text))
    assert meta["SeriesDescription"] == "Infinity Scan nan inf"
    assert meta["NaNPolicy"] == "drop"
    assert meta["x"] is None


def test_escaped_quotes_do_not_desynchronise_the_scanner(tmp_path: Path) -> None:
    """A backslash-escaped quote mid-string must not be read as the string's end,
    or everything after it is treated as a value position."""
    text = r'{"desc": "a \"nan\" reading", "y": nan}'
    meta = read_sidecar(_write(tmp_path, text))
    assert meta["desc"] == 'a "nan" reading'
    assert meta["y"] is None


def test_words_merely_containing_a_token_are_left_alone(tmp_path: Path) -> None:
    text = '{"note": "information", "banana": "nanny", "z": nan}'
    meta = read_sidecar(_write(tmp_path, text))
    assert meta["note"] == "information"
    assert meta["banana"] == "nanny"
    assert meta["z"] is None


def test_a_clean_sidecar_is_returned_unchanged(tmp_path: Path) -> None:
    payload = {"Modality": "PT", "EchoTime": 0.0, "Nested": {"a": [1, 2, 3]}}
    meta = read_sidecar(_write(tmp_path, json.dumps(payload)))
    assert meta == payload


# --- unrecoverable input degrades, never raises -----------------------------


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("truncated mid-write", '{"Modality": "MR", "SeriesDesc'),
        ("empty file", ""),
        ("not json at all", "<html>503 Service Unavailable</html>"),
        ("trailing comma", '{"Modality": "MR",}'),
        ("unescaped backslash", r'{"Path": "C:\scans\ax"}'),
    ],
)
def test_an_unrecoverable_sidecar_costs_metadata_not_the_run(
    name: str, text: str, tmp_path: Path
) -> None:
    assert read_sidecar(_write(tmp_path, text)) == {}, name


def test_a_missing_file_does_not_raise(tmp_path: Path) -> None:
    assert read_sidecar(tmp_path / "absent.json") == {}


def test_a_directory_in_place_of_a_file_does_not_raise(tmp_path: Path) -> None:
    d = tmp_path / "vol.json"
    d.mkdir()
    assert read_sidecar(d) == {}


@pytest.mark.parametrize("text", ["[1, 2, 3]", '"a string"', "42", "null"])
def test_a_non_object_sidecar_yields_an_empty_mapping(text: str, tmp_path: Path) -> None:
    """The caller merges the result with `{**extracted_meta, **s_meta}`, which
    needs a mapping; a bare list would raise there instead of here."""
    assert read_sidecar(_write(tmp_path, text)) == {}


def test_the_failure_is_reported_with_enough_to_diagnose_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A silently empty sidecar is indistinguishable from one that was absent."""
    read_sidecar(_write(tmp_path, '{\n  "a": 1,\n  "b": @@@\n}', name="series_7.json"))
    err = capsys.readouterr().err
    assert "series_7.json" in err, "the warning does not name the file"
    assert "line 3" in err, "the warning does not give the position"
    assert "@@@" in err, "the warning does not quote the offending line"


def test_a_repair_is_announced_rather_than_silent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    read_sidecar(_write(tmp_path, DCM2NIIX_SIDECAR, name="series_9.json"))
    err = capsys.readouterr().err
    assert "series_9.json" in err
    assert "non-finite" in err
