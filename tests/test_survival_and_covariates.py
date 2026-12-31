"""
The survival bridge, the covariate normalizer and the demographics scanner.

The failure these guard against is silence, not noise. `preprocessed.py` defaults
`event_observed` to 0 and no tensorizer writes that key, so a survival run sees a
cohort where nobody died, and a discrete-time hazard model fitted on an
all-censored cohort converges to a degenerate solution without raising.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mulbio.data.demographics import (
    covariates_for_subject,
    normalize_subject_id,
    scan_demographics,
)
from mulbio.data.survival import (
    SCHEMA_EICU,
    SCHEMA_MIMIC,
    build_survival_labels,
    detect_schema,
    extract_event,
)
from mulbio.eval.covariates import build_covariate_table, parse_age, parse_sex_male

# --- schema detection -------------------------------------------------------


def test_schemas_are_distinguished() -> None:
    assert detect_schema({"deceased": True, "death_days_from_t0": 4.0}) == SCHEMA_MIMIC
    assert (
        detect_schema({"hospital_mortality": 1, "censor_days_from_t0": 2.0})
        == SCHEMA_EICU
    )
    assert detect_schema({"something_else": 1}) == "unknown"


def test_eicu_discharge_offset_is_the_event_time_for_a_decedent() -> None:
    """eICU records no death date: for an expired patient, discharge IS the event."""
    event, t, schema, source = extract_event(
        {"hospital_mortality": 1, "censor_days_from_t0": 3.5}
    )
    assert event is True and t == 3.5 and schema == SCHEMA_EICU
    assert source == "censor_days_from_t0"


def test_mimic_survivor_without_censor_time_falls_back_and_says_so() -> None:
    event, t, _, source = extract_event({"deceased": False}, last_event_days=200.0)
    assert event is False and t == 200.0
    assert source == "last_observed_event", "the fallback must be visible, not silent"


def test_deceased_without_a_date_is_not_treated_as_an_event() -> None:
    """A death flag with no date is not a time-to-event and must not become bin 0."""
    event, _, _, source = extract_event({"deceased": True}, last_event_days=10.0)
    assert event is False
    assert source == "deceased_without_date"


# --- the guard --------------------------------------------------------------


def test_all_censored_cohort_is_refused() -> None:
    with pytest.raises(ValueError, match="0 event"):
        build_survival_labels([{"deceased": False}] * 40, last_event_days=[100.0] * 40)


def test_the_exact_default_to_censored_failure_is_caught() -> None:
    """
    Reproduces the live bug: `event_observed` defaults to 0 and no ETL writes it,
    so every subject reads as censored. Without the guard this trains quietly.
    """
    with pytest.raises(ValueError, match="all-censored"):
        build_survival_labels([{}] * 64, last_event_days=[30.0] * 64)


def test_all_censored_allowed_when_explicitly_requested() -> None:
    labels = build_survival_labels(
        [{"deceased": False}] * 10, last_event_days=[50.0] * 10, require_events=False
    )
    assert labels.n_events == 0 and labels.n_censored == 10


# --- labels -----------------------------------------------------------------


def test_bins_are_monotone_in_time() -> None:
    cen = [{"deceased": True, "death_days_from_t0": d} for d in (0.5, 5.0, 45.0, 400.0)]
    labels = build_survival_labels(cen)
    assert labels.time_bins.tolist() == sorted(labels.time_bins.tolist())
    assert (
        labels.time_bins[-1] == labels.num_bins - 1
    ), "beyond the horizon lands in the last bin"


def test_subjects_without_a_usable_time_are_dropped_not_zeroed() -> None:
    """Assigning bin 0 would read as 'died immediately' and bias hazards upward."""
    cen = [{"deceased": True, "death_days_from_t0": 10.0}, {"deceased": False}]
    labels = build_survival_labels(cen, last_event_days=[None, None])
    assert labels.n_dropped == 1
    assert int(labels.time_bins.numel()) == 1


def test_labels_match_the_survival_head_contract() -> None:
    from mulbio.models.heads import CensoredSurvivalHead

    cen = [
        {"deceased": bool(i % 3 == 0), "death_days_from_t0": float(i + 1)}
        for i in range(48)
    ]
    labels = build_survival_labels(cen, last_event_days=[365.0] * 48)
    head = CensoredSurvivalHead(latent_dim=16, num_bins=labels.num_bins)
    loss = head.negative_log_likelihood(
        torch.randn(48, 16), time_bins=labels.time_bins, events=labels.events
    )
    assert torch.isfinite(loss), "labels must produce a finite NLL"


def test_mixed_cohort_schemas_are_reported() -> None:
    cen = [
        {"deceased": True, "death_days_from_t0": 10.0},
        {"hospital_mortality": 1, "censor_days_from_t0": 2.0},
    ]
    summary = build_survival_labels(cen).summary()
    assert summary["schemas"] == {SCHEMA_MIMIC: 1, SCHEMA_EICU: 1}


# --- covariate normalization ------------------------------------------------


def test_top_coded_ages_are_treated_as_missing() -> None:
    """MIMIC top-codes to 91 and eICU/HiRID to 90; keeping those drags any age fit."""
    assert parse_age({"anchor_age": 91}, "mimic_iv") is None
    assert parse_age({"age": 90.0}, "eicu") is None
    assert parse_age({"age_years": 90.0}, "hirid") is None
    assert parse_age({"age_years": 75.0}, "hirid") == 75.0
    assert parse_age({"anchor_age": 64}, "mimic_iv") == 64.0


def test_sex_parses_across_every_cohort_encoding() -> None:
    assert parse_sex_male({"gender": "M"}) == 1.0  # mimic_iv
    assert parse_sex_male({"sex": 2}) == 0.0  # abide numeric
    assert parse_sex_male({"sex": "Female"}) == 0.0
    assert parse_sex_male({"sex": "unknown"}) is None


def test_covariate_table_normalizes_differing_keys() -> None:
    rows = [
        {"gender": "M", "anchor_age": 64},
        {"sex": 1, "age_years": 12.5, "site_id": "NYU"},
    ]
    table = build_covariate_table(rows, ["mimic_iv", "abide"])
    assert table.sex_male.tolist() == [1.0, 1.0]
    assert table.age_years.tolist() == [64.0, 12.5]
    assert table.site == [None, "abide:NYU"]


# --- demographics scanning --------------------------------------------------


def test_scans_adni_and_oasis_sheet_formats(tmp_path: Path) -> None:
    (tmp_path / "ADNIMERGE.csv").write_text(
        "PTID,AGE,PTGENDER,DX_bl,APOE4\n011_S_0002,74.3,Male,CN,0\n"
    )
    (tmp_path / "oasis_longitudinal.csv").write_text(
        "MRI ID,M/F,Age,CDR\nOAS2_0001_MR1,M,87,0.5\n"
    )
    (tmp_path / "unrelated.csv").write_text("foo,bar\n1,2\n")

    demo = scan_demographics(tmp_path)
    assert set(demo) == {
        "011_S_0002",
        "OAS2_0001",
    }, "session ids must reduce to subjects"
    assert covariates_for_subject(demo, "011_S_0002")["sex"] == "M"
    assert covariates_for_subject(demo, "OAS2_0001")["age_years"] == 87.0


def test_sparse_follow_up_row_does_not_erase_a_populated_baseline(
    tmp_path: Path,
) -> None:
    (tmp_path / "a_baseline.csv").write_text(
        "PTID,AGE,PTGENDER\n011_S_0002,74.3,Male\n"
    )
    (tmp_path / "b_followup.csv").write_text("PTID,AGE,PTGENDER\n011_S_0002,,\n")
    demo = scan_demographics(tmp_path)
    assert demo["011_S_0002"]["age_years"] == 74.3
    assert demo["011_S_0002"]["sex"] == "M"


def test_no_csvs_yields_nothing_rather_than_zeros(tmp_path: Path) -> None:
    assert scan_demographics(tmp_path) == {}
    assert covariates_for_subject({}, "anything") == {}


def test_subject_id_normalization() -> None:
    assert normalize_subject_id("OAS2_0001_MR1") == "OAS2_0001"
    assert (
        normalize_subject_id("011_S_0002") == "011_S_0002"
    ), "ADNI ids are already subject-level"
