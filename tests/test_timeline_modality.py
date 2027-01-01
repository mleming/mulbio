"""`upsert_subject_timeline` must tolerate a subject with no modality to register.

CPTAC's clinical pass calls it with `modality="ehr_tab" if has_visits else None`.
Earlier in the same run the cohort records `im`, `gen` and `ehr_txt`, so by the time
the clinical pass runs, `modalities_present` is non-empty for essentially every
subject. The old implementation did:

    sorted(set(existing.get("modalities_present", [])) | {modality})

which raised `TypeError: '<' not supported between instances of 'str' and
'NoneType'` for any such subject, and wrote `[null]` for a subject that had none.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mulbio.data import utils as data_utils
from mulbio.data.utils import get_subject_dir, upsert_subject_timeline


def _timeline(sid: str) -> dict:
    path = get_subject_dir("unit", "2_preprocessed", sid, "ehr_tab").parent
    return json.loads((path / "subject_timeline.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`DATA_ROOT` is a module constant with no environment override, so redirect it.

    An earlier version of this fixture set an environment variable, which did
    nothing: the tests then wrote `datasets/unit/` into the working tree and only
    passed the first time they ran.
    """
    monkeypatch.setattr(data_utils, "DATA_ROOT", tmp_path)


def test_a_none_modality_does_not_crash_when_others_are_present() -> None:
    """The exact CPTAC sequence: real modalities first, then a subject with no visits."""
    for mod in ("im", "gen", "ehr_txt"):
        upsert_subject_timeline(
            dataset="unit",
            tier="2_preprocessed",
            subject_id="S1",
            modality=mod,
            candidate_t0_iso="2015-01-02T00:00:00",
            t0_source="unit",
        )
    # Previously TypeError: '<' not supported between 'str' and 'NoneType'
    upsert_subject_timeline(
        dataset="unit",
        tier="2_preprocessed",
        subject_id="S1",
        modality=None,
        candidate_t0_iso="2015-01-02T00:00:00",
        t0_source="unit",
    )
    present = _timeline("S1")["modalities_present"]
    assert present == ["ehr_txt", "gen", "im"], present
    assert None not in present


def test_a_none_modality_writes_no_null_entry() -> None:
    """A subject whose only call carries no modality records an empty list, not `[null]`."""
    upsert_subject_timeline(
        dataset="unit",
        tier="2_preprocessed",
        subject_id="S2",
        modality=None,
        candidate_t0_iso="2015-01-02T00:00:00",
        t0_source="unit",
    )
    present = _timeline("S2")["modalities_present"]
    assert present == [], present


def test_a_real_modality_is_still_recorded() -> None:
    """The guard must not swallow ordinary calls."""
    upsert_subject_timeline(
        dataset="unit",
        tier="2_preprocessed",
        subject_id="S3",
        modality="ehr_tab",
        candidate_t0_iso="2015-01-02T00:00:00",
        t0_source="unit",
    )
    assert _timeline("S3")["modalities_present"] == ["ehr_tab"]


def test_an_empty_string_modality_is_treated_as_absent() -> None:
    """`""` is the other falsy value a caller can reach; it must not land in the list."""
    upsert_subject_timeline(
        dataset="unit",
        tier="2_preprocessed",
        subject_id="S4",
        modality="",
        candidate_t0_iso="2015-01-02T00:00:00",
        t0_source="unit",
    )
    assert _timeline("S4")["modalities_present"] == []
