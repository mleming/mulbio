"""Which observations of a stay reach the EHR trunk.

Tier-3 `ehr_tab` holds `values [N, T, F]` with an `obs_mask`; the trainer unpacks
the observed cells into a flat event sequence of at most `ehr_max_events` (256 by
default). A MIMIC stay charts far more than that -- measured on a 128-bin block,
roughly 3,300 observations at ward density and 7,900 in the ICU -- so the budget
always binds.

It used to bind by keeping the tail:

    t_idx = t_idx[-max_events:]

`torch.nonzero` returns row-major order, so those indices ascend in time and the
slice kept the newest. At ICU density the earliest surviving bin was 120 of 128:
the trunk saw the last ~8 hours of a five-day stay and nothing before it. For a
model whose purpose is trajectory rollout, that is the wrong 5%.

These tests pin the replacement -- a deterministic uniform subsample spanning the
whole stay -- and in particular that reverting to tail truncation fails loudly.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_trainer():
    spec = importlib.util.spec_from_file_location(
        "mulbio_trainer_sampling", REPO_ROOT / "trainer.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mulbio_trainer_sampling"] = mod
    spec.loader.exec_module(mod)
    return mod


tr = _load_trainer()
unpack = tr._binned_tab_to_event_sequences

T_BINS, N_FEAT, MAX_EVENTS = 128, 64, 256


def _dense_stay(density: float, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A stay charted at `density`, deterministic for a given seed."""
    g = torch.Generator().manual_seed(seed)
    obs = torch.rand(1, T_BINS, N_FEAT, generator=g) < density
    vals = torch.randn(1, T_BINS, N_FEAT, generator=g)
    return vals, obs


def _surviving_bins(code_ids: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
    """Time bins represented in the unpacked sequence (step_days=None => bin index).

    Keyed off `code_ids`, not the timestamps: padding and a real observation in
    bin 0 both carry timestamp 0, so counting non-zero timestamps undercounts
    exactly the early-stay events these tests exist to check for.
    """
    n_kept = int((code_ids[0] > 0).sum())
    return timestamps[0][:n_kept]


# --- the property the change exists for -------------------------------------


@pytest.mark.parametrize("density", [0.05, 0.15, 0.35, 0.60])
def test_the_whole_stay_is_represented_not_just_its_end(density: float) -> None:
    """The decisive test. Under tail truncation the earliest retained bin sat at
    the far end of the stay; it must now start at or near the beginning."""
    vals, obs = _dense_stay(density)
    assert int(obs.sum()) > MAX_EVENTS, "fixture too sparse to exercise the budget"
    code_ids, _, ts = unpack(vals, obs, None, MAX_EVENTS, 16384)
    bins = _surviving_bins(code_ids, ts)
    earliest, latest = float(bins.min()), float(bins.max())
    assert earliest <= 2, (
        f"earliest retained bin is {earliest} of {T_BINS}; the start of the stay "
        "was discarded, which is what tail truncation did"
    )
    assert latest >= T_BINS - 3, f"latest retained bin is {latest}; the end was discarded"


@pytest.mark.parametrize("density", [0.15, 0.35])
def test_coverage_spans_essentially_the_entire_stay(density: float) -> None:
    vals, obs = _dense_stay(density)
    code_ids, _, ts = unpack(vals, obs, None, MAX_EVENTS, 16384)
    bins = _surviving_bins(code_ids, ts)
    covered = (float(bins.max()) - float(bins.min()) + 1) / T_BINS
    assert covered > 0.95, f"only {covered:.0%} of the stay is represented"


def test_events_stay_in_chronological_order() -> None:
    """The trunk adds a time embedding and attends over the sequence; shuffling
    the order would silently scramble the trajectory."""
    vals, obs = _dense_stay(0.35)
    code_ids, _, ts = unpack(vals, obs, None, MAX_EVENTS, 16384)
    bins = _surviving_bins(code_ids, ts)
    assert torch.all(bins[1:] >= bins[:-1]), "subsampling broke chronological order"


def test_the_subsample_is_deterministic() -> None:
    """Evaluation must be reproducible. An earlier defect in this codebase seeded
    eval RNG from batch size and drifted ~10%; a random subsample here would be
    the same class of bug."""
    vals, obs = _dense_stay(0.35)
    a = unpack(vals, obs, None, MAX_EVENTS, 16384)
    b = unpack(vals, obs, None, MAX_EVENTS, 16384)
    for left, right in zip(a, b, strict=True):
        assert torch.equal(left, right), "two identical calls disagreed"


def test_the_budget_is_used_in_full() -> None:
    """Subsampling must not quietly return fewer events than the budget allows."""
    vals, obs = _dense_stay(0.35)
    code_ids, _, _ = unpack(vals, obs, None, MAX_EVENTS, 16384)
    kept = int((code_ids[0] > 0).sum())
    assert kept >= MAX_EVENTS - 1, f"only {kept} of {MAX_EVENTS} slots filled"


# --- behaviour that must not regress ----------------------------------------


def test_a_stay_within_budget_is_kept_whole() -> None:
    """No subsampling when everything fits; this path must be untouched."""
    g = torch.Generator().manual_seed(3)
    obs = torch.zeros(1, T_BINS, N_FEAT, dtype=torch.bool)
    obs[0, ::16, :4] = True  # 8 bins x 4 features = 32 observations
    vals = torch.randn(1, T_BINS, N_FEAT, generator=g)
    n = int(obs.sum())
    assert n < MAX_EVENTS
    code_ids, _, _ = unpack(vals, obs, None, MAX_EVENTS, 16384)
    assert int((code_ids[0] > 0).sum()) == n, "an in-budget stay lost observations"


def test_a_stay_with_no_observations_still_yields_one_valid_event() -> None:
    """Attention pooling divides by the valid count, so an all-empty row must not
    reach the trunk with zero valid events."""
    vals = torch.zeros(1, T_BINS, N_FEAT)
    obs = torch.zeros(1, T_BINS, N_FEAT, dtype=torch.bool)
    code_ids, _, _ = unpack(vals, obs, None, MAX_EVENTS, 16384)
    assert int((code_ids[0] > 0).sum()) >= 1


def test_feature_ids_are_carried_through_the_subsample() -> None:
    """The cross-cohort ids must survive sampling, not be replaced by positions."""
    vals, obs = _dense_stay(0.35)
    toks = torch.arange(1000, 1000 + N_FEAT).unsqueeze(0)
    code_ids, _, _ = unpack(vals, obs, None, MAX_EVENTS, 16384, feature_token_ids=toks)
    kept = code_ids[0][code_ids[0] > 0]
    assert int(kept.min()) >= 1000, "sampled events lost their canonical ids"


def test_values_follow_their_own_events() -> None:
    """A subsample that indexed values with the wrong selection would pair each
    code with another observation's value -- silent, and ruinous."""
    vals = torch.zeros(1, T_BINS, N_FEAT)
    obs = torch.zeros(1, T_BINS, N_FEAT, dtype=torch.bool)
    for t in range(T_BINS):
        for f in range(8):
            obs[0, t, f] = True
            vals[0, t, f] = t * 100 + f  # value encodes its own coordinates
    code_ids, flat_vals, ts = unpack(
        vals,
        obs,
        None,
        MAX_EVENTS,
        16384,
        feature_token_ids=torch.arange(1, N_FEAT + 1).unsqueeze(0),
    )
    n_kept = int((code_ids[0] > 0).sum())
    for i in range(n_kept):
        t_bin = int(ts[0, i])
        f_id = int(code_ids[0, i]) - 1
        assert float(flat_vals[0, i]) == t_bin * 100 + f_id, (
            f"event {i} pairs code {f_id} at bin {t_bin} with value {float(flat_vals[0, i])}"
        )
