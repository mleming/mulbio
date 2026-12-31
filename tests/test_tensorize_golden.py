"""End-to-end cover for the shared tensorizer: Tier-2 in, Tier-3 out.

`mulbio.data.tensorize` replaced ten per-cohort tensorizers with one generic
path, and it produces every tensor every model in this repository trains on. It
had no test of its own. Nothing anywhere built a `2_preprocessed` tree and ran
step 3 over it, which is why a consolidation that moved two public functions
could go green on everything except the two tests that happened to load a cohort
script by file path.

An untested tensorizer is worse than an untested model. A model defect announces
itself -- the loss diverges, a shape mismatch throws. A tensorizer defect writes
a plausible tensor, and every stage downstream trains, evaluates and reports a
number that is simply wrong. The genomic loci bug, the 64-cubed grid ceiling and
the smoke checkpoints written under production filenames were all of that shape:
nothing failed, and each needed a deliberate measurement to find.

These build a Tier-2 tree in `tmp_path` and run the real entry point over it.
`preproc_dir` and `out_dir` are always passed, so nothing here can read or write
the repository's own `datasets/` tree.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mulbio.data.tensorize import run_cohort_tensorize
from mulbio.data.utils import format_temporal_filename

DATASET = "goldentest"
GRID = 16
# Byte tokenization keeps this deterministic and offline; the wordpiece path is a
# network download and its own refusal-to-fall-back test already covers it.
BYTE = "byte"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _note(
    root: Path,
    sid: str,
    descriptor: str,
    *,
    text: str,
    charttime_iso: str,
    t0_iso: str = "2015-01-01T00:00:00",
    category: str = "discharge",
    raw_name: str | None = None,
) -> Path:
    """Write a Tier-2 note under the repo's own `YYYY-MM-DD_d+NNNNN_<desc>` convention.

    `raw_name` writes a non-conforming name instead, which the tensorizer treats
    differently on re-runs -- see the two idempotence tests.
    """
    name = raw_name or format_temporal_filename(charttime_iso, t0_iso, descriptor, ".json")
    out = root / sid / "ehr_txt" / name
    _write_json(out, {"text": text, "charttime_iso": charttime_iso, "note_category": category})
    return out


def _timeline(
    root: Path,
    sid: str,
    *,
    t0_iso: str = "2015-01-01T00:00:00",
    age: float | None = 62.0,
    censoring: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "dataset": DATASET,
        "subject_id": sid,
        "t0_iso": t0_iso,
        "t0_source": "tier2_timeline",
        "static_covariates": {} if age is None else {"anchor_age": age},
    }
    if censoring is not None:
        payload["censoring"] = censoring
    _write_json(root / sid / "subject_timeline.json", payload)


def _nifti(
    root: Path,
    sid: str,
    series: str = "T1w",
    *,
    shape: tuple[int, int, int] = (12, 14, 10),
    acq_iso: str = "2015-01-03T00:00:00",
    t0_iso: str = "2015-01-01T00:00:00",
    endianness: str = "<",
) -> Path:
    """A Tier-2 volume named as `2_preprocess.py` names them.

    The tensorizer refuses a NIfTI that carries neither the temporal prefix nor a
    `mulbio_acq_date_iso` sidecar, because it has no way to place the scan in
    time -- so the fixture has to use the real convention, not an arbitrary name.
    """
    nib = pytest.importorskip("nibabel", reason="writing a Tier-2 NIfTI fixture needs nibabel")
    rng = np.random.default_rng(0)
    # Structured, not pure noise: a constant block would make the foreground
    # normalisation degenerate and hide a resize bug behind a flat volume.
    arr = rng.normal(size=shape).astype(np.float32)
    arr[2:8, 2:8, 2:6] += 5.0
    affine = np.diag([1.5, 1.5, 2.0, 1.0]).astype(np.float32)
    name = format_temporal_filename(acq_iso, t0_iso, series, ".nii.gz")
    out = root / sid / "im" / "brain" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    header = nib.Nifti1Header(endianness=endianness)
    nib.save(nib.Nifti1Image(arr.astype(f"{endianness}f4"), affine, header=header), str(out))
    return out


def _run(tier2: Path, tier3: Path, **over: Any) -> dict[str, int]:
    kwargs: dict[str, Any] = {
        "dataset": DATASET,
        "preproc_dir": tier2,
        "out_dir": tier3,
        "tokenizer": BYTE,
        "max_seq_len": 64,
        "grid_size": GRID,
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


# --- ehr_txt ----------------------------------------------------------------


def test_a_note_becomes_a_tensor_carrying_its_age_and_offset(tier2: Path, tier3: Path) -> None:
    _timeline(tier2, "S1", t0_iso="2015-01-01T00:00:00", age=62.0)
    src = _note(tier2, "S1", "note", text="acute kidney injury", charttime_iso="2015-01-03T12:00:00")

    counts = _run(tier2, tier3, modalities=["ehr_txt"])
    assert counts["ehr_txt"] == 1, f"expected one note tensorized, got {counts}"

    # d+00002, not 3: the offset is 2.5 days and `format_temporal_filename`
    # rounds it, which is banker's rounding in Python.
    assert src.name == "2015-01-03_d+00002_note.json", src.name
    out = tier3 / "S1" / "ehr_txt" / f"{src.stem}.pt"
    assert out.is_file(), f"no tensor written; tree held {sorted(p.name for p in tier3.rglob('*'))}"
    payload = torch.load(out, weights_only=False)

    assert payload["input_ids"].dtype == torch.long
    assert payload["tokenizer"] == "utf8-byte-v1"
    assert payload["age_prefix"] == "[age 62 y] ", payload["age_prefix"]
    assert payload["age_prefix_enabled"] is True
    assert float(payload["days_from_t0"]) == pytest.approx(2.5, abs=1e-3)
    assert float(payload["age_years_at_note"]) == pytest.approx(62.0, abs=0.02)
    assert payload["acq_date_iso"] == "2015-01-03T12:00:00"


def test_the_age_prefix_reaches_the_token_ids(tier2: Path, tier3: Path) -> None:
    """The prefix is only worth anything if the trunk sees it.

    `age_prefix` recording the string while the ids carry the bare note would
    look correct in every field of the payload and teach the trunk nothing.
    """
    _timeline(tier2, "S1", age=71.0)
    src = _note(tier2, "S1", "note", text="chest pain", charttime_iso="2015-01-01T00:00:00")
    _run(tier2, tier3, modalities=["ehr_txt"])

    payload = torch.load(tier3 / "S1" / "ehr_txt" / f"{src.stem}.pt", weights_only=False)
    ids = payload["input_ids"]
    # The byte tokenizer is `[BOS] + byte + 4 ... + [EOS]`, so the prefix is recoverable.
    decoded = bytes(int(i) - 4 for i in ids.tolist() if int(i) >= 4).decode("utf-8", "replace")
    assert decoded.startswith("[age 71 y] chest pain"), decoded[:60]


def test_each_note_is_aged_at_its_own_charttime(tier2: Path, tier3: Path) -> None:
    """A note two years later must not carry the baseline age."""
    _timeline(tier2, "S1", t0_iso="2015-01-01T00:00:00", age=62.0)
    e_src = _note(tier2, "S1", "early", text="admit", charttime_iso="2015-01-01T00:00:00")
    l_src = _note(tier2, "S1", "late", text="follow up", charttime_iso="2017-01-01T00:00:00")
    _run(tier2, tier3, modalities=["ehr_txt"])

    early = torch.load(tier3 / "S1" / "ehr_txt" / f"{e_src.stem}.pt", weights_only=False)
    late = torch.load(tier3 / "S1" / "ehr_txt" / f"{l_src.stem}.pt", weights_only=False)
    assert early["age_prefix"] == "[age 62 y] "
    assert late["age_prefix"] == "[age 64 y] ", late["age_prefix"]


def test_an_unknown_age_produces_no_prefix_rather_than_a_fabricated_one(
    tier2: Path, tier3: Path
) -> None:
    _timeline(tier2, "S1", age=None)
    src = _note(tier2, "S1", "note", text="no age on file", charttime_iso="2015-01-01T00:00:00")
    _run(tier2, tier3, modalities=["ehr_txt"])

    payload = torch.load(tier3 / "S1" / "ehr_txt" / f"{src.stem}.pt", weights_only=False)
    assert payload["age_prefix"] == ""
    assert torch.isnan(payload["age_years_at_note"]), "a missing age must not become a number"


def test_the_age_prefix_flag_turns_it_off_end_to_end(tier2: Path, tier3: Path) -> None:
    _timeline(tier2, "S1", age=62.0)
    src = _note(tier2, "S1", "note", text="chest pain", charttime_iso="2015-01-01T00:00:00")
    _run(tier2, tier3, modalities=["ehr_txt"], age_prefix=False)

    payload = torch.load(tier3 / "S1" / "ehr_txt" / f"{src.stem}.pt", weights_only=False)
    assert payload["age_prefix"] == ""
    assert payload["age_prefix_enabled"] is False
    ids = payload["input_ids"]
    decoded = bytes(int(i) - 4 for i in ids.tolist() if int(i) >= 4).decode("utf-8", "replace")
    assert decoded.startswith("chest pain"), decoded[:40]


# --- the subject timeline ---------------------------------------------------


def test_censoring_survives_the_trip_from_tier_2_to_tier_3(tier2: Path, tier3: Path) -> None:
    """Survival analysis reads censoring off the Tier-3 timeline.

    If the tensorizer drops it, every subject looks event-free, `event_observed`
    is 0 everywhere, and a survival run reports a C-index on a cohort in which
    nothing ever happened -- without erroring anywhere.
    """
    _timeline(
        tier2, "S1", age=62.0,
        censoring={"event_observed": 1, "time_to_event_days": 410.0, "last_followup_days": 410.0},
    )
    _note(tier2, "S1", "note", text="admit", charttime_iso="2015-01-01T00:00:00")
    _run(tier2, tier3, modalities=["ehr_txt"])

    tl_path = tier3 / "S1" / "subject_timeline.json"
    assert tl_path.is_file(), "no Tier-3 subject timeline was written"
    tl = json.loads(tl_path.read_text(encoding="utf-8"))
    assert tl["censoring"]["event_observed"] == 1
    assert tl["censoring"]["time_to_event_days"] == pytest.approx(410.0)
    assert tl["static_covariates"]["anchor_age"] == pytest.approx(62.0)
    assert "ehr_txt" in tl["modalities_present"]
    assert tl["t0_iso"] == "2015-01-01T00:00:00"


# --- imaging ----------------------------------------------------------------


def test_a_volume_is_resized_to_the_grid_and_normalised(tier2: Path, tier3: Path) -> None:
    _timeline(tier2, "S1", age=62.0)
    _nifti(tier2, "S1", shape=(12, 14, 10))

    counts = _run(tier2, tier3, modalities=["im"])
    assert counts["im"] == 1, counts

    written = sorted((tier3 / "S1" / "im").rglob("*.pt"))
    assert len(written) == 1, [str(p) for p in written]
    payload = torch.load(written[0], weights_only=False)

    assert tuple(payload["volume"].shape) == (1, GRID, GRID, GRID), payload["volume"].shape
    assert payload["volume"].dtype == torch.float16
    assert tuple(payload["orig_shape"].tolist()) == (12, 14, 10), "the pre-resize shape is lost"
    assert payload["body_part"] == "brain"
    # Foreground-standardised, so the block planted in the fixture must survive.
    assert float(payload["volume"].float().std()) > 0.1, "volume collapsed to a constant"


@pytest.mark.parametrize("endianness", ["<", ">"])
def test_the_pure_nifti_reader_agrees_with_nibabel(tier2: Path, endianness: str) -> None:
    """`_load_nifti1_pure` is the fallback when nibabel is absent, and it is the
    only reader some installs will ever use. If the two disagree, a cohort's
    tensors depend on which optional dependency happened to be installed.
    """
    nib = pytest.importorskip("nibabel")
    from mulbio.data.tensorize import _load_nifti1_pure

    # Both byte orders. NIfTI stores its own endianness and the reader derives it
    # from the header's magic field; on a little-endian host the big-endian case
    # is the only one that exercises that branch at all.
    path = _nifti(tier2, "S1", shape=(9, 11, 7), endianness=endianness)
    assert nib.load(str(path)).header.endianness == endianness, "fixture byte order not applied"
    pure_arr, pure_aff, pure_zooms = _load_nifti1_pure(path)
    img = nib.load(str(path))

    np.testing.assert_allclose(
        pure_arr, np.asarray(img.get_fdata(dtype=np.float32)), rtol=1e-5, atol=1e-5,
        err_msg="the pure NIfTI reader and nibabel disagree on voxel data",
    )
    np.testing.assert_allclose(pure_aff, np.asarray(img.affine), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(pure_zooms), np.asarray(img.header.get_zooms()[:3]), rtol=1e-5, atol=1e-5
    )


# --- the run itself ---------------------------------------------------------


def test_a_dry_run_counts_without_writing(tier2: Path, tier3: Path) -> None:
    _timeline(tier2, "S1", age=62.0)
    _note(tier2, "S1", "note", text="admit", charttime_iso="2015-01-01T00:00:00")

    counts = _run(tier2, tier3, modalities=["ehr_txt"], dry_run=True)
    assert counts["ehr_txt"] == 1, counts
    assert not list(tier3.rglob("*.pt")), "a dry run wrote tensors"


def test_a_second_run_does_not_redo_the_first(tier2: Path, tier3: Path) -> None:
    """Re-running over a part-built tree is the normal case, not the exception."""
    _timeline(tier2, "S1", age=62.0)
    _note(tier2, "S1", "note", text="admit", charttime_iso="2015-01-01T00:00:00")

    first = _run(tier2, tier3, modalities=["ehr_txt"])
    written = sorted(p.name for p in tier3.rglob("*.pt"))
    second = _run(tier2, tier3, modalities=["ehr_txt"])

    assert first["ehr_txt"] == 1
    assert second["ehr_txt"] == 0, "an already-tensorized note was redone"
    assert sorted(p.name for p in tier3.rglob("*.pt")) == written


def test_a_file_outside_the_naming_convention_is_rejected(tier2: Path, tier3: Path) -> None:
    """A Tier-2 name is load-bearing, so an unreadable one is an error, not a shrug.

    `YYYY-MM-DD_d+NNNNN_<desc>` carries the acquisition date and the offset from
    t0, which is what lets a re-run recognise an existing Tier-3 tensor as the
    same event. Accepting a name outside it meant the file was silently rebuilt
    on every run, with nothing anywhere saying why.
    """
    _timeline(tier2, "S1", age=62.0)
    _note(
        tier2, "S1", "note", text="admit", charttime_iso="2015-01-01T00:00:00",
        raw_name="0001_note.json",
    )

    with pytest.raises(ValueError, match="not named to the convention") as excinfo:
        _run(tier2, tier3, modalities=["ehr_txt"])

    message = str(excinfo.value)
    assert "0001_note.json" in message, "the error does not say which file is wrong"
    assert (
        "format_temporal_filename" in message
    ), "the error does not say how to produce a valid name"


def test_a_static_file_is_exempt_from_the_temporal_convention(tier2: Path, tier3: Path) -> None:
    """A germline set or a per-subject aggregate has no acquisition time to encode."""
    _timeline(tier2, "S1", age=62.0)
    _note(
        tier2, "S1", "note", text="baseline summary", charttime_iso="2015-01-01T00:00:00",
        raw_name="static_summary.json",
    )

    assert _run(tier2, tier3, modalities=["ehr_txt"])["ehr_txt"] == 1
    assert (tier3 / "S1" / "ehr_txt" / "static_summary.pt").is_file()


def test_a_hidden_or_partial_file_is_skipped_not_rejected(tier2: Path, tier3: Path) -> None:
    """An interrupted write leaves `.tmp_` behind; that must not fail the next run."""
    _timeline(tier2, "S1", age=62.0)
    _note(tier2, "S1", "note", text="admit", charttime_iso="2015-01-01T00:00:00")
    _note(
        tier2, "S1", "junk", text="half-written", charttime_iso="2015-01-01T00:00:00",
        raw_name=".tmp_partial.json",
    )

    counts = _run(tier2, tier3, modalities=["ehr_txt"])
    assert counts["ehr_txt"] == 1, "the partial file was tensorized or blocked the good one"


def test_subject_selection_is_honoured(tier2: Path, tier3: Path) -> None:
    for sid in ("S1", "S2", "S3"):
        _timeline(tier2, sid, age=62.0)
        _note(tier2, sid, "note", text="admit", charttime_iso="2015-01-01T00:00:00")

    counts = _run(tier2, tier3, modalities=["ehr_txt"], subjects=["S1", "S3"])
    assert counts["ehr_txt"] == 2, counts
    assert sorted(p.name for p in tier3.iterdir() if p.is_dir()) == ["S1", "S3"]


def test_a_missing_tier2_tree_says_which_step_to_run(tier2: Path, tier3: Path) -> None:
    with pytest.raises(FileNotFoundError, match="2_preprocess"):
        _run(tier2.parent / "nope", tier3, modalities=["ehr_txt"])
