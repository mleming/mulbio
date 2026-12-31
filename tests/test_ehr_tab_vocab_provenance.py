"""Tier-3 `ehr_tab` tensors must record the vocabulary that produced their ids.

A cohort-hashed feature id is `lo + digest % (vocab_size - lo)`, so the
vocabulary size selects the id: the same MIMIC feature resolves differently under
4096 and under 16384. Both are plausible ids in a table sized for the larger one,
so a cohort tensorized under an older size trains without error on an id space
that no longer means anything.

That is not hypothetical. The default moved 4096 -> 8192 -> 16384 while
`configs/stage1_ehr_tab_auto.json` kept a pin at 4096, and 42 of 49 cohort-hashed
features in a 109-feature MIMIC spec collapsed onto one embedding, silently.

These tests cover the stamp (every payload carrying `feature_token_ids` also
records the size) and the check (a mismatch, a mixture, or a pre-stamp payload
all refuse to train). The pre-stamp case matters most in practice: every cohort
built before this existed falls into it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mulbio.data.ehr_tab_vocab import (
    DEFAULT_EHR_TAB_VOCAB_SIZE,
    EHR_TAB_VOCAB_SIZE_KEY,
)
from mulbio.data.utils import (
    collect_ehr_tab_vocab_sizes,
    verify_ehr_tab_vocab_consistency,
)


def _write_payload(
    root: Path,
    subject: str,
    name: str,
    *,
    vocab_size: int | None,
    with_ids: bool = True,
) -> Path:
    """One Tier-3 ehr_tab payload, optionally stamped."""
    d = root / subject / "ehr_tab"
    d.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "values": torch.zeros(4, 3),
        "obs_mask": torch.ones(4, 3, dtype=torch.bool),
    }
    if with_ids:
        payload["feature_token_ids"] = torch.tensor([1, 2, 3])
    if vocab_size is not None:
        payload[EHR_TAB_VOCAB_SIZE_KEY] = vocab_size
    path = d / name
    torch.save(payload, path)
    return path


# --- the collector ----------------------------------------------------------


def test_a_stamped_cohort_reports_its_size(tmp_path: Path) -> None:
    for i in range(3):
        _write_payload(tmp_path, f"s{i}", "enc.pt", vocab_size=16384)
    assert collect_ehr_tab_vocab_sizes(tmp_path) == {16384: 3}


def test_a_payload_without_feature_ids_is_not_counted(tmp_path: Path) -> None:
    """It never touched the vocabulary, so it has nothing to disagree about."""
    _write_payload(tmp_path, "s0", "enc.pt", vocab_size=None, with_ids=False)
    assert collect_ehr_tab_vocab_sizes(tmp_path) == {}


def test_an_unstamped_payload_is_tallied_as_unknown(tmp_path: Path) -> None:
    _write_payload(tmp_path, "s0", "enc.pt", vocab_size=None)
    assert collect_ehr_tab_vocab_sizes(tmp_path) == {None: 1}


def test_the_sample_spreads_across_subjects(tmp_path: Path) -> None:
    """A cohort re-tensorized partway would hide behind a first-subject-only scan."""
    for i in range(8):
        _write_payload(tmp_path, "s0", f"enc{i}.pt", vocab_size=4096)
    _write_payload(tmp_path, "s1", "enc0.pt", vocab_size=16384)
    counts = collect_ehr_tab_vocab_sizes(tmp_path, max_files=4)
    assert 16384 in counts, f"the odd subject was missed: {counts}"


def test_an_unreadable_payload_does_not_abort_the_scan(tmp_path: Path) -> None:
    _write_payload(tmp_path, "s0", "good.pt", vocab_size=16384)
    bad = tmp_path / "s1" / "ehr_tab"
    bad.mkdir(parents=True)
    (bad / "truncated.pt").write_bytes(b"not a torch file")
    assert collect_ehr_tab_vocab_sizes(tmp_path) == {16384: 1}


# --- the check --------------------------------------------------------------


def test_a_current_cohort_passes(tmp_path: Path) -> None:
    _write_payload(tmp_path, "s0", "enc.pt", vocab_size=DEFAULT_EHR_TAB_VOCAB_SIZE)
    assert verify_ehr_tab_vocab_consistency(tmp_path) == DEFAULT_EHR_TAB_VOCAB_SIZE


def test_a_cohort_with_no_tabular_data_is_not_an_error(tmp_path: Path) -> None:
    """Training an imaging-only run must not trip an EHR check."""
    assert verify_ehr_tab_vocab_consistency(tmp_path) is None


def test_a_stale_cohort_is_refused(tmp_path: Path) -> None:
    """The case this exists for: built at 4096, trained against 16384."""
    _write_payload(tmp_path, "s0", "enc.pt", vocab_size=4096)
    with pytest.raises(ValueError, match="4096") as excinfo:
        verify_ehr_tab_vocab_consistency(tmp_path)
    assert "3_tensorize.py --overwrite" in str(excinfo.value), (
        "the error does not say how to fix it"
    )


def test_a_pre_stamp_cohort_is_refused(tmp_path: Path) -> None:
    """Every cohort built before the stamp existed lands here, so the message has
    to explain itself rather than just reporting a missing key."""
    _write_payload(tmp_path, "s0", "enc.pt", vocab_size=None)
    with pytest.raises(ValueError, match="do not\n?\\s*record|record the vocabulary"):
        verify_ehr_tab_vocab_consistency(tmp_path)


def test_a_mixed_cohort_is_refused(tmp_path: Path) -> None:
    """Re-tensorizing half a cohort is the easy way to produce this."""
    _write_payload(tmp_path, "s0", "enc.pt", vocab_size=4096)
    _write_payload(tmp_path, "s1", "enc.pt", vocab_size=16384)
    with pytest.raises(ValueError, match="different\n?\\s*vocabularies|2 different"):
        verify_ehr_tab_vocab_consistency(tmp_path)


def test_an_explicit_expectation_overrides_the_default(tmp_path: Path) -> None:
    """So a checkpoint's own recorded vocabulary can be checked against, not just
    whatever the running build happens to default to."""
    _write_payload(tmp_path, "s0", "enc.pt", vocab_size=4096)
    assert verify_ehr_tab_vocab_consistency(tmp_path, expected=4096) == 4096


def test_pooled_roots_are_checked_together(tmp_path: Path) -> None:
    """Pooled training passes several cohort roots; a disagreement between two
    cohorts is exactly what this must catch."""
    a, b = tmp_path / "mimic", tmp_path / "eicu"
    _write_payload(a, "s0", "enc.pt", vocab_size=16384)
    _write_payload(b, "s0", "enc.pt", vocab_size=4096)
    with pytest.raises(ValueError):
        verify_ehr_tab_vocab_consistency([a, b])


# --- the stamp is actually applied ------------------------------------------


def test_the_tensorizer_stamps_the_payload_it_builds(tmp_path: Path) -> None:
    """Behavioural, not a source scan: run the real encounter tensorizer and look
    at what it returns. A site that writes ids without the stamp produces a cohort
    this check then rejects wholesale."""
    from mulbio.data.tensorize import encounter_csv_to_tensor_dict

    csv = tmp_path / "enc.csv"
    csv.write_text(
        "charttime_iso,feature_key,valuenum,days_from_t0\n"
        "2020-01-01T00:00:00,heart_rate,80,0.0\n"
        "2020-01-01T01:00:00,heart_rate,84,0.041667\n"
        "2020-01-01T01:00:00,lab_creatinine,1.1,0.041667\n",
        encoding="utf-8",
    )
    feat_to_idx = {"heart_rate": 0, "lab_creatinine": 1}
    out = encounter_csv_to_tensor_dict(
        csv,
        feat_to_idx,
        torch.zeros(2),
        torch.ones(2),
        bin_hours=1.0,
        max_time_bins=8,
        out_dtype=torch.float32,
        tier2_t0_iso=None,
        feature_names=tuple(feat_to_idx),
        feature_token_ids=torch.tensor([10, 11]),
    )
    assert out is not None, "the tensorizer returned nothing for a valid encounter"
    assert "feature_token_ids" in out
    assert out[EHR_TAB_VOCAB_SIZE_KEY] == DEFAULT_EHR_TAB_VOCAB_SIZE, (
        "the payload carries feature ids but not the vocabulary that produced them"
    )


def test_a_payload_built_without_ids_carries_no_stamp(tmp_path: Path) -> None:
    """The stamp must travel with the ids, not be sprayed onto every payload."""
    from mulbio.data.tensorize import encounter_csv_to_tensor_dict

    csv = tmp_path / "enc.csv"
    csv.write_text(
        "charttime_iso,feature_key,valuenum,days_from_t0\n2020-01-01T00:00:00,heart_rate,80,0.0\n",
        encoding="utf-8",
    )
    out = encounter_csv_to_tensor_dict(
        csv,
        {"heart_rate": 0},
        torch.zeros(1),
        torch.ones(1),
        bin_hours=1.0,
        max_time_bins=8,
        out_dtype=torch.float32,
        tier2_t0_iso=None,
    )
    assert out is not None
    assert EHR_TAB_VOCAB_SIZE_KEY not in out
