"""The visits-only `ehr_tab` route.

A third `ehr_tab` shape, next to the ICU and ADNI ones: cohorts whose tabular
record is a sequence of visits rather than an ICU stay. It is the route where
standardisation leakage would be easiest to introduce and hardest to see -- the
scaler is fitted here, inside the tensorizer, and a fit over every subject rather
than the training split would quietly move held-out subjects toward the mean of a
set that includes them.

The other thing pinned here is the schema filename. This route reads
`ehr_tab_features.json`, while the ICU route reads `ehr_tab_schema.json`; a
rename of either would leave feature names silently empty rather than failing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mulbio.data.tensorize import _compile_visits_only_npz_ehr_tab

DATASET = "visitstest"
N_FEAT = 4
SIDS = [f"S{i:02d}" for i in range(12)]


def _write_subject(
    tier2_root: Path,
    sid: str,
    *,
    values: np.ndarray,
    dates: list[str],
    obs_mask: np.ndarray | None = None,
    t0_iso: str | None = None,
    timeline_t0: str | None = None,
) -> None:
    out = tier2_root / sid / "ehr_tab"
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "values": values.astype(np.float32),
        "obs_mask": (
            np.ones_like(values, dtype=np.float32) if obs_mask is None else obs_mask
        ).astype(np.float32),
        "dates_iso": np.array(dates, dtype="<U32"),
    }
    if t0_iso is not None:
        payload["t0_iso"] = np.array([t0_iso], dtype="<U32")
    np.savez(out / "visits.npz", **payload)
    if timeline_t0 is not None:
        (tier2_root / sid / "subject_timeline.json").write_text(
            json.dumps({"dataset": DATASET, "subject_id": sid, "t0_iso": timeline_t0}),
            encoding="utf-8",
        )


def _cohort(
    tier2_root: Path,
    *,
    features: list[str] | None = None,
    scale: dict[str, float] | None = None,
) -> None:
    """Twelve subjects, three visits each, with per-subject value scales."""
    if features is not None:
        (tier2_root / "ehr_tab_features.json").parent.mkdir(parents=True, exist_ok=True)
        (tier2_root / "ehr_tab_features.json").write_text(
            json.dumps({"feature_names": features}), encoding="utf-8"
        )
    rng = np.random.default_rng(7)
    for i, sid in enumerate(SIDS):
        mult = (scale or {}).get(sid, 1.0)
        vals = (rng.normal(10.0, 2.0, size=(3, N_FEAT)) * mult).astype(np.float32)
        _write_subject(
            tier2_root,
            sid,
            values=vals,
            dates=[f"2015-01-0{d}T00:00:00" for d in (1, 5, 9)],
            t0_iso="2015-01-01T00:00:00",
        )
        del i


def _run(tier2_root: Path, tier3_root: Path, **over: object) -> int:
    kwargs: dict[str, object] = {
        "dataset": DATASET,
        "tier2_root": tier2_root,
        "tier3_root": tier3_root,
        "target_sids": list(SIDS),
        "all_visit_sids": list(SIDS),
        "seed": 1234,
        "z_clip": 5.0,
        "out_dtype": torch.float32,
        "min_free_gb": 0.0,
        "overwrite": True,
        "dry_run": False,
    }
    kwargs.update(over)
    return _compile_visits_only_npz_ehr_tab(**kwargs)  # type: ignore[arg-type]


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    t2, t3 = tmp_path / "2_preprocessed", tmp_path / "3_tensor"
    t2.mkdir(parents=True)
    return t2, t3


# --- the leakage boundary ---------------------------------------------------


def test_the_scaler_ignores_subjects_outside_the_training_split(
    roots: tuple[Path, Path], tmp_path: Path
) -> None:
    """The decisive test for this route.

    The same cohort is tensorized twice. Between runs, only the *held-out*
    subjects' values change -- by a factor of 50, enough to move any statistic
    computed over them. If the fitted mean and standard deviation move at all,
    the scaler saw data it is evaluated on.
    """
    t2, t3 = roots
    from mulbio.data.utils import deterministic_train_subset

    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    train = set(
        deterministic_train_subset(
            SIDS, DATASET, seed=1234, train_ratio=0.8, tier_root=t3
        )
    )
    held_out = [s for s in SIDS if s not in train]
    assert held_out, "the split left nothing held out, so this test proves nothing"

    _run(t2, t3)
    first = torch.load(t3 / "ehr_tab_train_stats.pt", weights_only=False)
    base_mean, base_std = first["mean"].clone(), first["std"].clone()

    t2b, t3b = tmp_path / "2b", tmp_path / "3b"
    t2b.mkdir()
    _cohort(
        t2b,
        features=[f"f{i}" for i in range(N_FEAT)],
        scale={sid: 50.0 for sid in held_out},
    )
    _run(t2b, t3b)
    second = torch.load(t3b / "ehr_tab_train_stats.pt", weights_only=False)

    assert torch.allclose(base_mean, second["mean"], atol=1e-5), (
        f"held-out subjects {held_out} moved the fitted mean: "
        f"{base_mean.tolist()} -> {second['mean'].tolist()}"
    )
    assert torch.allclose(
        base_std, second["std"], atol=1e-5
    ), "held-out subjects moved the fitted standard deviation"


def test_the_training_statistics_are_written_once_at_the_cohort_root(
    roots: tuple[Path, Path],
) -> None:
    """Per-subject stats would be per-subject normalisation -- no shared scale."""
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    _run(t2, t3)
    stats_path = t3 / "ehr_tab_train_stats.pt"
    assert stats_path.is_file()
    stats = torch.load(stats_path, weights_only=False)
    assert stats["mean"].shape == (N_FEAT,)
    assert stats["feature_names"] == [f"f{i}" for i in range(N_FEAT)]
    assert float(stats["obs_count"].min()) > 0, "no observations were counted"
    assert not list(t3.glob("*/ehr_tab/ehr_tab_train_stats.pt"))


# --- standardisation --------------------------------------------------------


def test_the_values_are_standardised_not_passed_through(
    roots: tuple[Path, Path],
) -> None:
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    _run(t2, t3)
    pooled = torch.cat(
        [
            torch.load(p, weights_only=False)["values"].flatten()
            for p in sorted(t3.glob("*/ehr_tab/visits.pt"))
        ]
    )
    assert float(pooled.abs().max()) < 6.0, "values look unstandardised"
    assert abs(float(pooled.mean())) < 1.0, "the cohort is not centred"


def test_an_extreme_reading_is_clipped_not_propagated(roots: tuple[Path, Path]) -> None:
    """A mis-keyed lab value at 1e6 would otherwise dominate its whole feature."""
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    vals = np.full((3, N_FEAT), 10.0, dtype=np.float32)
    vals[0, 0] = 1e6
    _write_subject(
        t2,
        SIDS[0],
        values=vals,
        dates=[f"2015-01-0{d}T00:00:00" for d in (1, 5, 9)],
        t0_iso="2015-01-01T00:00:00",
    )
    _run(t2, t3, z_clip=3.0)
    got = torch.load(t3 / SIDS[0] / "ehr_tab" / "visits.pt", weights_only=False)
    assert float(got["values"].abs().max()) <= 3.0 + 1e-4


def test_an_unobserved_cell_is_marked_as_such(roots: tuple[Path, Path]) -> None:
    """A missing lab must stay flagged; standardised to 0.0 with the mask set
    would read as a perfectly average measurement that was never taken."""
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    mask = np.ones((3, N_FEAT), dtype=np.float32)
    mask[1, 2] = 0.0
    _write_subject(
        t2,
        SIDS[0],
        values=np.full((3, N_FEAT), 10.0, dtype=np.float32),
        dates=[f"2015-01-0{d}T00:00:00" for d in (1, 5, 9)],
        obs_mask=mask,
        t0_iso="2015-01-01T00:00:00",
    )
    _run(t2, t3)
    got = torch.load(t3 / SIDS[0] / "ehr_tab" / "visits.pt", weights_only=False)
    assert float(got["obs_mask"][1, 2]) == 0.0
    assert float(got["obs_mask"][0, 2]) == 1.0


# --- placing the visits in time ---------------------------------------------


def test_visit_days_are_measured_from_the_subject_origin(
    roots: tuple[Path, Path],
) -> None:
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    _run(t2, t3)
    got = torch.load(t3 / SIDS[0] / "ehr_tab" / "visits.pt", weights_only=False)
    assert got["days_from_t0"].tolist() == pytest.approx([0.0, 4.0, 8.0])
    assert got["acq_dates_iso"][0] == "2015-01-01T00:00:00"


def test_the_timeline_file_outranks_the_npz_origin(roots: tuple[Path, Path]) -> None:
    """One origin per subject, shared across modalities, or `im` and `ehr_tab`
    offsets would be measured from different zeros."""
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    _write_subject(
        t2,
        SIDS[0],
        values=np.full((3, N_FEAT), 10.0, dtype=np.float32),
        dates=[f"2015-01-0{d}T00:00:00" for d in (1, 5, 9)],
        t0_iso="2015-01-01T00:00:00",
        timeline_t0="2014-12-27T00:00:00",
    )
    _run(t2, t3)
    got = torch.load(t3 / SIDS[0] / "ehr_tab" / "visits.pt", weights_only=False)
    assert got["days_from_t0"].tolist() == pytest.approx([5.0, 9.0, 13.0])


def test_the_placeholder_date_is_not_read_as_a_real_visit(
    roots: tuple[Path, Path],
) -> None:
    """`1900-01-01` is how the ETL writes 'no date recorded'. Taken literally it
    would place the visit about 42,000 days before the subject's origin."""
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    _write_subject(
        t2,
        SIDS[0],
        values=np.full((3, N_FEAT), 10.0, dtype=np.float32),
        dates=["1900-01-01T00:00:00", "2015-01-05T00:00:00", "2015-01-09T00:00:00"],
        t0_iso="2015-01-01T00:00:00",
    )
    _run(t2, t3)
    days = torch.load(t3 / SIDS[0] / "ehr_tab" / "visits.pt", weights_only=False)[
        "days_from_t0"
    ].tolist()
    assert days[0] == 0.0, f"the placeholder date was taken literally: {days[0]}"
    assert days[1:] == pytest.approx([4.0, 8.0])


# --- the schema file and the write loop -------------------------------------


def test_feature_names_come_from_the_features_file(roots: tuple[Path, Path]) -> None:
    """This route reads `ehr_tab_features.json`; the ICU route reads
    `ehr_tab_schema.json`. Pinned so a rename fails here rather than silently
    writing unnamed features."""
    t2, t3 = roots
    _cohort(t2, features=["sodium", "creatinine", "wbc", "hct"])
    _run(t2, t3)
    got = torch.load(t3 / SIDS[0] / "ehr_tab" / "visits.pt", weights_only=False)
    assert got["feature_names"] == ["sodium", "creatinine", "wbc", "hct"]


def test_a_cohort_without_a_features_file_still_tensorizes(
    roots: tuple[Path, Path],
) -> None:
    """Names are a convenience; their absence must not cost the values."""
    t2, t3 = roots
    _cohort(t2, features=None)
    assert _run(t2, t3) == len(SIDS)
    got = torch.load(t3 / SIDS[0] / "ehr_tab" / "visits.pt", weights_only=False)
    assert got["feature_names"] == []
    assert tuple(got["values"].shape) == (3, N_FEAT)


def test_a_subject_without_visits_is_skipped_not_fatal(
    roots: tuple[Path, Path],
) -> None:
    """One absent file must not cost the other eleven subjects."""
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    (t2 / SIDS[3] / "ehr_tab" / "visits.npz").unlink()
    assert _run(t2, t3) == len(SIDS) - 1
    assert not (t3 / SIDS[3] / "ehr_tab" / "visits.pt").exists()


def test_existing_output_is_kept_unless_overwrite_is_asked_for(
    roots: tuple[Path, Path],
) -> None:
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    _run(t2, t3)
    stamp = (t3 / SIDS[0] / "ehr_tab" / "visits.pt").stat().st_mtime_ns
    assert _run(t2, t3, overwrite=False) == 0
    assert (t3 / SIDS[0] / "ehr_tab" / "visits.pt").stat().st_mtime_ns == stamp


def test_a_dry_run_writes_nothing(roots: tuple[Path, Path]) -> None:
    t2, t3 = roots
    _cohort(t2, features=[f"f{i}" for i in range(N_FEAT)])
    assert _run(t2, t3, dry_run=True) == len(SIDS)
    assert not t3.exists() or not list(t3.rglob("*.pt"))
