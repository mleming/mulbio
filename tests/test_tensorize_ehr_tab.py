"""Golden fixtures for the two `ehr_tab` tensorizer paths.

`ehr_tab` reaches Tier-3 by one of two routes, and nothing tested either:

  * an `ehr_tab_schema.json` at the Tier-2 root with per-subject `visits.npz`
    and `static.npz` (eicu, hirid), standardised by a scaler fitted once across
    the cohort;
  * an `ehr_tab_feature_spec.json` with per-encounter CSVs (mimic_iv), z-scored
    against means and standard deviations the preprocessor already computed.

The first route carries the sharpest hazard in the repository. A scaler fitted
across every subject rather than the training subjects alone leaks the held-out
distribution into training, and nothing about the resulting tensors looks wrong:
they have the right shape, the right dtype, plausible values, and every
downstream stage runs. The only visible symptom is a validation score that is
quietly too good, which is the one failure mode a benchmark cannot self-report.
`fit_leakage_free_tab_scaler` exists to prevent exactly that and had no test.

Everything here runs against a Tier-2 tree in `tmp_path`, with `preproc_dir` and
`out_dir` always passed, so none of it can read or write the repository's own
`datasets/` tree.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mulbio.data.tensorize import run_cohort_tensorize
from mulbio.data.utils import deterministic_train_subset, format_temporal_filename

DATASET = "tabtest"
T0 = "2015-01-01T00:00:00"

# Two continuous columns then one categorical, in both blocks: the scaler must
# standardise the first two and leave the third alone.
STATIC_NAMES = ["age", "weight_kg", "sex_code"]
DYN_NAMES = ["heart_rate", "lactate", "on_pressor"]
N_STATIC_CONT = 2
N_DYN_CONT = 2


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _timeline(root: Path, sid: str) -> None:
    _write_json(
        root / sid / "subject_timeline.json",
        {"dataset": DATASET, "subject_id": sid, "t0_iso": T0, "t0_source": "tier2_timeline"},
    )


# --- the ICU npz route ------------------------------------------------------


def _schema(root: Path) -> None:
    _write_json(
        root / "ehr_tab_schema.json",
        {
            "static_feature_names": STATIC_NAMES,
            "dynamic_feature_names": DYN_NAMES,
            "static_continuous_count": N_STATIC_CONT,
            "dynamic_continuous_count": N_DYN_CONT,
            "bin_hours": 1.0,
        },
    )


def _npz_subject(
    root: Path,
    sid: str,
    *,
    static_values: list[float],
    dyn_values: list[list[float]],
    static_mask: list[bool] | None = None,
    dyn_mask: list[list[bool]] | None = None,
) -> None:
    _timeline(root, sid)
    out = root / sid / "ehr_tab"
    out.mkdir(parents=True, exist_ok=True)

    sv = np.asarray(static_values, dtype=np.float32)
    sm = np.asarray(static_mask if static_mask is not None else [True] * len(sv), dtype=bool)
    np.savez(out / "static.npz", values=sv, obs_mask=sm)

    vv = np.asarray(dyn_values, dtype=np.float32)
    vm = np.asarray(
        dyn_mask if dyn_mask is not None else np.ones_like(vv, dtype=bool), dtype=bool
    )
    steps = vv.shape[0]
    np.savez(
        out / "visits.npz",
        values=vv,
        obs_mask=vm,
        obs_count=np.ones_like(vv, dtype=np.int32),
        days_from_t0=np.arange(steps, dtype=np.float32),
        stay_ids=np.zeros(steps, dtype=np.int64),
        # A unicode dtype, not object: `np.load` refuses pickled object arrays,
        # and the preprocessors write these as strings.
        acq_dates_iso=np.asarray(
            [f"2015-01-0{min(9, i + 1)}T12:00:00" for i in range(steps)]
        ),
    )


def _icu_cohort(root: Path, n: int = 10, *, outlier_sids: set[str] | None = None) -> list[str]:
    """`n` ordinary subjects; any in `outlier_sids` carry extreme values instead."""
    _schema(root)
    sids = [f"S{i:02d}" for i in range(n)]
    for i, sid in enumerate(sids):
        extreme = sid in (outlier_sids or set())
        base = 1_000_000.0 if extreme else float(10 + i)
        _npz_subject(
            root, sid,
            static_values=[base, base + 1.0, float(i % 2)],
            dyn_values=[[base, base + 2.0, 1.0], [base + 1.0, base + 3.0, 0.0]],
        )
    return sids


def _run(tier2: Path, tier3: Path, **over: Any) -> dict[str, int]:
    kwargs: dict[str, Any] = {
        "dataset": DATASET,
        "preproc_dir": tier2,
        "out_dir": tier3,
        "modalities": ["ehr_tab"],
        "skip_manifest": True,
    }
    kwargs.update(over)
    return run_cohort_tensorize(**kwargs)


@pytest.fixture
def tier2(tmp_path: Path) -> Path:
    root = tmp_path / "2_preprocessed"
    root.mkdir(parents=True)
    return root


@pytest.fixture
def tier3(tmp_path: Path) -> Path:
    return tmp_path / "3_tensor"


def test_the_scaler_ignores_subjects_outside_the_training_split(
    tier2: Path, tier3: Path, tmp_path: Path
) -> None:
    """The one defect here that no downstream stage can surface.

    A scaler fitted over every subject leaks the held-out distribution into
    training. The tensors still have the right shape and plausible values, every
    later stage runs, and the only symptom is a validation score that is quietly
    too good. So this compares a cohort against the same cohort with a held-out
    subject's values made absurd: if the scaler moves at all, it saw them.
    """
    sids = [f"S{i:02d}" for i in range(10)]
    train = deterministic_train_subset(sids, DATASET, seed=42, train_ratio=0.8, tier_root=tier3)
    held_out = sorted(set(sids) - train)
    assert held_out, "fixture produced no held-out subjects, so this proves nothing"

    _icu_cohort(tier2, 10)
    _run(tier2, tier3)
    clean = torch.load(tier3 / "ehr_tab_scaler.pt", weights_only=True)

    other2 = tmp_path / "poisoned_2"
    other3 = tmp_path / "poisoned_3"
    other2.mkdir(parents=True)
    _icu_cohort(other2, 10, outlier_sids={held_out[0]})
    _run(other2, other3)
    poisoned = torch.load(other3 / "ehr_tab_scaler.pt", weights_only=True)

    for key in ("static_mean", "static_std", "dynamic_mean", "dynamic_std"):
        torch.testing.assert_close(
            clean[key], poisoned[key], rtol=0, atol=0,
            msg=lambda default, k=key: (
                f"{k} moved when a HELD-OUT subject's values changed, so the scaler is "
                f"fitted across the whole cohort and the split leaks.\n{default}"
            ),
        )


def test_a_training_subject_does_move_the_scaler(tier2: Path, tier3: Path, tmp_path: Path) -> None:
    """Control: the test above must be capable of failing."""
    sids = [f"S{i:02d}" for i in range(10)]
    train = sorted(deterministic_train_subset(sids, DATASET, seed=42, train_ratio=0.8, tier_root=tier3))

    _icu_cohort(tier2, 10)
    _run(tier2, tier3)
    clean = torch.load(tier3 / "ehr_tab_scaler.pt", weights_only=True)

    other2 = tmp_path / "shifted_2"
    other3 = tmp_path / "shifted_3"
    other2.mkdir(parents=True)
    _icu_cohort(other2, 10, outlier_sids={train[0]})
    _run(other2, other3)
    shifted = torch.load(other3 / "ehr_tab_scaler.pt", weights_only=True)

    assert not torch.allclose(clean["static_mean"], shifted["static_mean"]), (
        "changing a TRAINING subject left the scaler unchanged, so the leakage test above "
        "would pass even if the scaler read nothing at all"
    )


def test_only_the_continuous_columns_are_standardised(tier2: Path, tier3: Path) -> None:
    """A categorical code must survive as itself, not as a z-score of itself."""
    _icu_cohort(tier2, 10)
    _run(tier2, tier3)
    scaler = torch.load(tier3 / "ehr_tab_scaler.pt", weights_only=True)

    assert float(scaler["static_mean"][N_STATIC_CONT]) == 0.0
    assert float(scaler["static_std"][N_STATIC_CONT]) == 1.0
    assert float(scaler["dynamic_mean"][N_DYN_CONT]) == 0.0
    assert float(scaler["dynamic_std"][N_DYN_CONT]) == 1.0
    assert float(scaler["static_std"][0]) != 1.0, "a continuous column was left unscaled"


def test_an_unobserved_value_does_not_enter_the_statistics(tier2: Path, tier3: Path) -> None:
    """`obs_mask` is the difference between a missing value and a real zero."""
    _schema(tier2)
    for i in range(10):
        # Every subject carries a huge number in `weight_kg`, masked off as unobserved.
        _npz_subject(
            tier2, f"S{i:02d}",
            static_values=[float(10 + i), 1e6, 0.0],
            static_mask=[True, False, True],
            dyn_values=[[float(i), 1.0, 0.0]],
        )
    _run(tier2, tier3)
    scaler = torch.load(tier3 / "ehr_tab_scaler.pt", weights_only=True)

    assert float(scaler["static_mean"][1]) == 0.0, (
        "a value marked unobserved was averaged into the scaler, so masked cells are "
        "being read as real measurements"
    )


def test_a_constant_column_gets_unit_scale_not_zero(tier2: Path, tier3: Path) -> None:
    """Dividing by a zero standard deviation would put infinities in every tensor."""
    _schema(tier2)
    for i in range(10):
        _npz_subject(
            tier2, f"S{i:02d}",
            static_values=[7.0, 7.0, 0.0],
            dyn_values=[[3.0, 3.0, 1.0]],
        )
    _run(tier2, tier3)
    scaler = torch.load(tier3 / "ehr_tab_scaler.pt", weights_only=True)

    assert float(scaler["static_std"][0]) == 1.0
    assert float(scaler["dynamic_std"][0]) == 1.0
    static = torch.load(tier3 / "S00" / "ehr_tab" / "static_ehr_tab.pt", weights_only=False)
    assert torch.isfinite(static["values"].float()).all(), "a constant column produced non-finite output"


def test_the_subject_tensors_carry_their_feature_names(tier2: Path, tier3: Path) -> None:
    _icu_cohort(tier2, 10)
    counts = _run(tier2, tier3)
    assert counts["ehr_tab"] > 0, counts

    static = torch.load(tier3 / "S00" / "ehr_tab" / "static_ehr_tab.pt", weights_only=False)
    assert static["is_static"] is True
    assert list(static["feature_names"]) == STATIC_NAMES
    assert static["obs_mask"].shape == (len(STATIC_NAMES),)

    shards = sorted(
        p for p in (tier3 / "S00" / "ehr_tab").glob("*.pt") if p.name != "static_ehr_tab.pt"
    )
    assert shards, "no dynamic shards were written"
    shard = torch.load(shards[0], weights_only=False)
    assert shard["values"].shape == (len(DYN_NAMES),)


def test_the_scaler_is_reused_until_a_rebuild_is_asked_for(tier2: Path, tier3: Path) -> None:
    """Refitting per run would silently change what every earlier tensor meant."""
    _icu_cohort(tier2, 10)
    _run(tier2, tier3)
    scaler_path = tier3 / "ehr_tab_scaler.pt"
    stamped = torch.load(scaler_path, weights_only=True)["static_mean"].clone()

    # Change a training subject, then re-run without asking for a rebuild.
    _npz_subject(
        tier2, "S00",
        static_values=[1e6, 1e6, 0.0],
        dyn_values=[[1e6, 1e6, 0.0]],
    )
    _run(tier2, tier3, overwrite=True)
    assert torch.equal(torch.load(scaler_path, weights_only=True)["static_mean"], stamped), (
        "the scaler was refitted without `rebuild_scaler`, so tensors written before and "
        "after this run are on different scales with nothing recording it"
    )

    _run(tier2, tier3, overwrite=True, rebuild_scaler=True)
    assert not torch.equal(
        torch.load(scaler_path, weights_only=True)["static_mean"], stamped
    ), "`rebuild_scaler=True` did not refit"


# --- the CSV feature-spec route ---------------------------------------------


def _feature_spec(root: Path) -> None:
    _write_json(
        root / "ehr_tab_feature_spec.json",
        {
            "features": [
                {"feature_key": "heart_rate", "mean": 80.0, "std": 10.0},
                {"feature_key": "lactate", "mean": 2.0, "std": 0.5},
                {"feature_key": "flat", "mean": 1.0, "std": 0.0},
            ]
        },
    )


def _encounter_csv(root: Path, sid: str, rows: list[tuple[str, str, float]]) -> Path:
    """`rows` are `(feature_key, charttime_iso, valuenum)`."""
    _timeline(root, sid)
    name = format_temporal_filename(rows[0][1], T0, "encounter", ".csv")
    out = root / sid / "ehr_tab" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["feature_key,charttime_iso,valuenum"]
    lines += [f"{k},{t},{v}" for k, t, v in rows]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def test_a_csv_encounter_is_binned_and_z_scored(tier2: Path, tier3: Path) -> None:
    _feature_spec(tier2)
    src = _encounter_csv(
        tier2, "S1",
        [("heart_rate", "2015-01-02T00:00:00", 90.0), ("lactate", "2015-01-02T00:10:00", 3.0)],
    )
    counts = _run(tier2, tier3, bin_hours=1.0)
    assert counts["ehr_tab"] == 1, counts

    payload = torch.load(tier3 / "S1" / "ehr_tab" / f"{src.stem}.pt", weights_only=False)
    # Both readings fall in the first hour, so one step with both features observed.
    assert payload["values"].shape == (1, 3)
    assert payload["obs_mask"][0, 0] and payload["obs_mask"][0, 1]
    assert not payload["obs_mask"][0, 2], "a feature with no rows was marked observed"
    assert float(payload["values"][0, 0]) == pytest.approx((90.0 - 80.0) / 10.0, abs=1e-3)
    assert float(payload["values"][0, 1]) == pytest.approx((3.0 - 2.0) / 0.5, abs=1e-3)


def test_values_in_one_bin_are_averaged(tier2: Path, tier3: Path) -> None:
    _feature_spec(tier2)
    src = _encounter_csv(
        tier2, "S1",
        [("heart_rate", "2015-01-02T00:00:00", 70.0), ("heart_rate", "2015-01-02T00:30:00", 90.0)],
    )
    _run(tier2, tier3, bin_hours=1.0)
    payload = torch.load(tier3 / "S1" / "ehr_tab" / f"{src.stem}.pt", weights_only=False)
    assert payload["values"].shape[0] == 1, "two readings in one hour produced two steps"
    assert float(payload["values"][0, 0]) == pytest.approx((80.0 - 80.0) / 10.0, abs=1e-3)


def test_an_extreme_value_is_clipped_not_passed_through(tier2: Path, tier3: Path) -> None:
    """A transcription error of 9999 must not become a z-score of 991."""
    _feature_spec(tier2)
    src = _encounter_csv(tier2, "S1", [("heart_rate", "2015-01-02T00:00:00", 9999.0)])
    _run(tier2, tier3, bin_hours=1.0)
    payload = torch.load(tier3 / "S1" / "ehr_tab" / f"{src.stem}.pt", weights_only=False)
    assert float(payload["values"][0, 0]) == pytest.approx(10.0, abs=1e-3)


def test_a_zero_variance_feature_in_the_spec_does_not_divide_by_zero(
    tier2: Path, tier3: Path
) -> None:
    _feature_spec(tier2)
    src = _encounter_csv(tier2, "S1", [("flat", "2015-01-02T00:00:00", 5.0)])
    _run(tier2, tier3, bin_hours=1.0)
    payload = torch.load(tier3 / "S1" / "ehr_tab" / f"{src.stem}.pt", weights_only=False)
    assert torch.isfinite(payload["values"].float()).all()
    assert float(payload["values"][0, 2]) == pytest.approx(4.0, abs=1e-3)


def test_an_unknown_feature_key_is_skipped(tier2: Path, tier3: Path) -> None:
    _feature_spec(tier2)
    src = _encounter_csv(
        tier2, "S1",
        [("heart_rate", "2015-01-02T00:00:00", 90.0), ("not_in_spec", "2015-01-02T00:00:00", 5.0)],
    )
    _run(tier2, tier3, bin_hours=1.0)
    payload = torch.load(tier3 / "S1" / "ehr_tab" / f"{src.stem}.pt", weights_only=False)
    assert payload["values"].shape == (1, 3), "an unknown feature widened the matrix"
    assert int(payload["obs_mask"].sum()) == 1


def test_a_csv_with_nothing_usable_writes_no_tensor(tier2: Path, tier3: Path) -> None:
    """An empty tensor would read downstream as a patient with no measurements."""
    _feature_spec(tier2)
    _encounter_csv(tier2, "S1", [("not_in_spec", "2015-01-02T00:00:00", 5.0)])
    counts = _run(tier2, tier3, bin_hours=1.0)
    assert counts["ehr_tab"] == 0, counts
    assert not list(tier3.rglob("*.pt")), "a tensor was written for an encounter with no data"


def test_only_the_most_recent_bins_are_kept(tier2: Path, tier3: Path) -> None:
    _feature_spec(tier2)
    rows = [("heart_rate", f"2015-01-02T{h:02d}:00:00", 80.0 + h) for h in range(6)]
    src = _encounter_csv(tier2, "S1", rows)
    _run(tier2, tier3, bin_hours=1.0, max_time_bins=3)

    payload = torch.load(tier3 / "S1" / "ehr_tab" / f"{src.stem}.pt", weights_only=False)
    assert payload["values"].shape[0] == 3, payload["values"].shape
    # Hours 3, 4 and 5 -- the tail, not the head.
    assert float(payload["values"][0, 0]) == pytest.approx((83.0 - 80.0) / 10.0, abs=1e-3)
    assert float(payload["values"][-1, 0]) == pytest.approx((85.0 - 80.0) / 10.0, abs=1e-3)


def test_hourly_readings_land_in_consecutive_bins(tier2: Path, tier3: Path) -> None:
    """Bin assignment has to survive the float error in a parsed timestamp.

    Day offsets come from parsed ISO timestamps, so a reading exactly on a bin
    boundary lands a few ulp below it. With bare floor division that put the
    2 a.m. reading in bin 1 alongside 1 a.m., left bin 2 empty, and did the same
    every third hour -- averaging measurements an hour apart and shortening the
    series. Nothing downstream could see it: the tensor was well-formed, just
    describing a patient whose vitals were taken at different times than they were.
    """
    _feature_spec(tier2)
    rows = [("heart_rate", f"2015-01-02T{h:02d}:00:00", 80.0 + h) for h in range(12)]
    src = _encounter_csv(tier2, "S1", rows)
    _run(tier2, tier3, bin_hours=1.0, max_time_bins=128)

    payload = torch.load(tier3 / "S1" / "ehr_tab" / f"{src.stem}.pt", weights_only=False)
    assert payload["values"].shape[0] == 12, (
        f"12 hourly readings produced {payload['values'].shape[0]} bins, so some were "
        "merged: a reading on a bin boundary is being floored into the bin below it"
    )
    # Each bin holds exactly its own reading, so the z-scores step by 1/10.
    for hour in range(12):
        assert float(payload["values"][hour, 0]) == pytest.approx(hour / 10.0, abs=1e-3), (
            f"bin {hour} does not hold the hour-{hour} reading alone"
        )


def test_half_hourly_readings_also_land_in_their_own_bins(tier2: Path, tier3: Path) -> None:
    """The same error, at a bin width where it struck even more often."""
    _feature_spec(tier2)
    rows = [
        ("heart_rate", f"2015-01-02T{h // 2:02d}:{(h % 2) * 30:02d}:00", 80.0 + h)
        for h in range(8)
    ]
    src = _encounter_csv(tier2, "S1", rows)
    _run(tier2, tier3, bin_hours=0.5, max_time_bins=128)

    payload = torch.load(tier3 / "S1" / "ehr_tab" / f"{src.stem}.pt", weights_only=False)
    assert payload["values"].shape[0] == 8, (
        f"8 half-hourly readings produced {payload['values'].shape[0]} bins"
    )
