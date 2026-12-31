"""`run_cohort_tensorize` as an orchestrator, rather than its individual writers.

The per-modality compilers have their own tests. What is pinned here is the
dispatch layer around them: which subjects are selected, which of the three
`ehr_tab` arms is chosen, how `dry_run` and `overwrite` propagate, whether the
per-modality counts add up, and whether the Tier-3 manifest is rebuilt.

That layer is where a refactor does its damage. Every one of these behaviours is
expressed as control flow inside one long function, none of it returns a value
anyone inspects, and a subject silently dropped from the selection or an
`ehr_tab` arm chosen wrongly produces a cohort that is merely smaller or
differently normalised -- never one that fails.

`DATA_ROOT` is a module constant with no environment override, so these redirect
it rather than writing into the repository's own `datasets/` tree. Using the
default roots (instead of the `preproc_dir`/`out_dir` overrides) is deliberate:
it is the only way to reach the `gen` arm, which resolves its own paths, and the
manifest step, which only runs when Tier-3 is the cohort's default location.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import mulbio.data.utils as data_utils
from mulbio.data.tensorize import run_cohort_tensorize
from mulbio.data.utils import format_temporal_filename

DATASET = "orchtest"
T0 = "2015-01-01T00:00:00"
GRID = 8
BYTE = "byte"
SIDS = ["sub_A", "sub_B", "ctrl_C", "ctrl_D"]


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setattr(data_utils, "DATA_ROOT", tmp_path)
    tier2 = tmp_path / DATASET / "2_preprocessed"
    tier3 = tmp_path / DATASET / "3_tensor"
    tier2.mkdir(parents=True, exist_ok=True)
    return tier2, tier3


# --- Tier-2 fixture writers -------------------------------------------------


def _timeline(tier2: Path, sid: str, *, age: float = 61.0) -> None:
    (tier2 / sid).mkdir(parents=True, exist_ok=True)
    (tier2 / sid / "subject_timeline.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "subject_id": sid,
                "t0_iso": T0,
                "static_covariates": {"anchor_age": age},
                "events": [],
            }
        ),
        encoding="utf-8",
    )


def _nifti(tier2: Path, sid: str, *, acq_iso: str = "2015-01-03T00:00:00") -> Path:
    nib = pytest.importorskip("nibabel", reason="a Tier-2 NIfTI fixture needs nibabel")
    out = tier2 / sid / "im"
    out.mkdir(parents=True, exist_ok=True)
    name = format_temporal_filename(acq_iso, T0, "t1", ".nii.gz")
    arr = np.random.default_rng(0).random((10, 12, 9)).astype("<f4")
    path = out / name
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))
    return path


def _radiograph(tier2: Path, sid: str, *, acq_iso: str = "2015-01-04T00:00:00") -> Path:
    pytest.importorskip("PIL", reason="a Tier-2 radiograph fixture needs Pillow")
    from PIL import Image

    out = tier2 / sid / "im"
    out.mkdir(parents=True, exist_ok=True)
    name = format_temporal_filename(acq_iso, T0, "cxr", ".png")
    arr = np.zeros((40, 36), dtype=np.uint8)
    arr[6:-6, 6:-6] = np.random.default_rng(1).integers(90, 210, (28, 24))
    path = out / name
    Image.fromarray(arr, mode="L").save(path)
    return path


def _note(tier2: Path, sid: str, *, acq_iso: str = "2015-01-02T00:00:00") -> Path:
    out = tier2 / sid / "ehr_txt"
    out.mkdir(parents=True, exist_ok=True)
    name = format_temporal_filename(acq_iso, T0, "note", ".json")
    path = out / name
    path.write_text(
        json.dumps({"text": "acute kidney injury", "charttime_iso": acq_iso}),
        encoding="utf-8",
    )
    return path


def _visits(tier2: Path, sid: str, *, n_feat: int = 3) -> None:
    out = tier2 / sid / "ehr_tab"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(sid)) % 2**31)
    np.savez(
        out / "visits.npz",
        values=rng.normal(10.0, 2.0, (3, n_feat)).astype(np.float32),
        obs_mask=np.ones((3, n_feat), dtype=np.float32),
        dates_iso=np.array(
            ["2015-01-01T00:00:00", "2015-01-05T00:00:00", "2015-01-09T00:00:00"],
            dtype="<U32",
        ),
        t0_iso=np.array([T0], dtype="<U32"),
    )


def _variants(tier2: Path, sid: str, sites: list[tuple[int, int]]) -> None:
    out = tier2 / sid / "gen"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "static_variants.npz",
        chrom_id=np.ones(len(sites), dtype=np.int32),
        pos=np.asarray([p for _, p in sites], dtype=np.int64),
        allele_hash=np.asarray([h for h, _ in sites], dtype=np.int64),
        dosage=np.ones(len(sites), dtype=np.float32),
    )


def _cohort(tier2: Path, sids: list[str] | None = None) -> list[str]:
    """Every subject carries all four modalities."""
    chosen = sids if sids is not None else SIDS
    for i, sid in enumerate(chosen):
        _timeline(tier2, sid)
        _nifti(tier2, sid)
        _radiograph(tier2, sid)
        _note(tier2, sid)
        _visits(tier2, sid)
        # Two variants every subject shares plus one of its own, so the grammar
        # has something common to tokenize and something rare to route elsewhere.
        _variants(tier2, sid, [(11, 1000), (12, 1200), (500 + i, 2000 + i)])
    return chosen


def _run(**over: Any) -> dict[str, int]:
    kwargs: dict[str, Any] = {
        "dataset": DATASET,
        "tokenizer": BYTE,
        "max_seq_len": 64,
        "grid_size": GRID,
        "min_free_gb": 0.0,
    }
    kwargs.update(over)
    return run_cohort_tensorize(**kwargs)


def _written(tier3: Path) -> set[str]:
    """Subject-scoped tensors only.

    Cohort-level artefacts (`ehr_tab_train_stats.pt`, the manifest) sit at the
    Tier-3 root and are checked by name where they matter.
    """
    rel = (p.relative_to(tier3).as_posix() for p in sorted(tier3.rglob("*.pt")))
    return {r for r in rel if "/" in r}


# --- the counts and what lands on disk --------------------------------------


def test_every_modality_is_written_and_the_counts_match_the_files(
    roots: tuple[Path, Path],
) -> None:
    """The returned counts are the only report a caller gets; nothing else
    reconciles them against the tree."""
    tier2, tier3 = roots
    _cohort(tier2)
    counts = _run()

    assert set(counts) == {"im", "ehr_tab", "ehr_txt", "gen"}
    assert all(v > 0 for v in counts.values()), counts

    on_disk = _written(tier3)
    # One NIfTI and one radiograph per subject.
    assert counts["im"] == 2 * len(SIDS)
    assert len([p for p in on_disk if p.split("/")[1] == "im"]) == counts["im"]
    assert (
        len([p for p in on_disk if p.split("/")[1] == "ehr_txt"]) == counts["ehr_txt"]
    )
    assert len([p for p in on_disk if p.endswith("gen/static_gen.pt")]) == counts["gen"]


def test_a_radiograph_and_a_scan_land_under_their_body_parts(
    roots: tuple[Path, Path],
) -> None:
    """The flat-vs-nested output rule differs between the two imaging readers,
    and nothing downstream would notice a scan filed under the wrong part."""
    tier2, tier3 = roots
    _cohort(tier2, ["sub_A"])
    _run(modalities=["im"])
    paths = _written(tier3)
    assert any(p.startswith("sub_A/im/chest/") and "cxr" in p for p in paths), paths
    assert any("t1" in p for p in paths), paths


def test_restricting_the_modalities_writes_only_those(roots: tuple[Path, Path]) -> None:
    tier2, tier3 = roots
    _cohort(tier2)
    counts = _run(modalities=["ehr_txt"])
    assert counts["ehr_txt"] > 0
    assert counts["im"] == 0 and counts["gen"] == 0 and counts["ehr_tab"] == 0
    assert all("/ehr_txt/" in p for p in _written(tier3)), _written(tier3)


# --- subject selection ------------------------------------------------------


def test_an_explicit_subject_list_excludes_everyone_else(
    roots: tuple[Path, Path],
) -> None:
    tier2, tier3 = roots
    _cohort(tier2)
    _run(subjects=["sub_A"], modalities=["im", "ehr_txt"])
    assert {p.split("/")[0] for p in _written(tier3)} == {"sub_A"}


def test_a_subject_prefix_selects_its_group(roots: tuple[Path, Path]) -> None:
    """Prefix filtering is how a cohort is split by site or arm; dropping it
    would silently widen a run to the whole cohort."""
    tier2, tier3 = roots
    _cohort(tier2)
    _run(subject_prefixes=["ctrl"], modalities=["im", "ehr_txt"])
    assert {p.split("/")[0] for p in _written(tier3)} == {"ctrl_C", "ctrl_D"}


def test_the_subject_cap_limits_how_many_are_processed(
    roots: tuple[Path, Path],
) -> None:
    tier2, tier3 = roots
    _cohort(tier2)
    _run(max_subjects=2, modalities=["im", "ehr_txt"])
    assert len({p.split("/")[0] for p in _written(tier3)}) == 2


@pytest.mark.parametrize(
    ("part", "kept", "dropped"), [("brain", "t1", "cxr"), ("chest", "cxr", "t1")]
)
def test_a_body_part_filter_keeps_only_that_part(
    roots: tuple[Path, Path], part: str, kept: str, dropped: str
) -> None:
    """The subject has an MRI (brain by default) and a radiograph (chest), so the
    filter has to discriminate rather than merely empty the selection -- a filter
    that silently passed everything would look identical on a one-part cohort."""
    tier2, tier3 = roots
    _cohort(tier2, ["sub_A"])
    counts = _run(modalities=["im"], body_part=part)
    paths = _written(tier3)
    assert counts["im"] == 1, f"{part}: expected one image, got {counts['im']}"
    assert any(kept in p for p in paths), f"{part} dropped the {kept} image: {paths}"
    assert not any(dropped in p for p in paths), f"{part} kept the {dropped} image"


# --- dry run and overwrite --------------------------------------------------


def test_a_dry_run_reports_work_without_doing_any(roots: tuple[Path, Path]) -> None:
    tier2, tier3 = roots
    _cohort(tier2)
    counts = _run(dry_run=True)
    assert counts["im"] > 0 and counts["ehr_txt"] > 0
    assert not _written(tier3), "a dry run wrote tensors"


def test_a_second_run_leaves_finished_work_alone(roots: tuple[Path, Path]) -> None:
    """Re-running a cohort is routine; redoing it would cost hours and rewrite
    tensors other runs may already be reading."""
    tier2, tier3 = roots
    _cohort(tier2)
    _run(modalities=["im", "ehr_txt"])
    before = {p: p.stat().st_mtime_ns for p in tier3.rglob("*.pt")}
    again = _run(modalities=["im", "ehr_txt"])
    assert again["im"] == 0 and again["ehr_txt"] == 0, again
    after = {p: p.stat().st_mtime_ns for p in tier3.rglob("*.pt")}
    assert before == after


def test_overwrite_redoes_the_work(roots: tuple[Path, Path]) -> None:
    tier2, tier3 = roots
    _cohort(tier2)
    first = _run(modalities=["im", "ehr_txt"])
    again = _run(modalities=["im", "ehr_txt"], overwrite=True)
    assert again["im"] == first["im"] and again["ehr_txt"] == first["ehr_txt"]


# --- the three ehr_tab arms -------------------------------------------------


def test_the_visits_arm_is_chosen_when_no_schema_is_present(
    roots: tuple[Path, Path],
) -> None:
    tier2, tier3 = roots
    _cohort(tier2)
    counts = _run(modalities=["ehr_tab"])
    assert counts["ehr_tab"] == len(SIDS)
    assert all(p.endswith("ehr_tab/visits.pt") for p in _written(tier3))
    assert (tier3 / "ehr_tab_train_stats.pt").is_file()


def test_the_feature_spec_arm_is_chosen_over_the_visits_arm(
    roots: tuple[Path, Path],
) -> None:
    """Dispatch is by which schema file exists at the Tier-2 root. The arms
    normalise differently, so picking the wrong one is a silent rescaling."""
    tier2, tier3 = roots
    _cohort(tier2)
    (tier2 / "ehr_tab_feature_spec.json").write_text(
        json.dumps(
            {
                "features": [
                    {"feature_key": "hr", "mean": 80.0, "std": 10.0},
                    {"feature_key": "map", "mean": 70.0, "std": 8.0},
                    {"feature_key": "spo2", "mean": 97.0, "std": 2.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    for sid in SIDS:
        csv_name = format_temporal_filename(
            "2015-01-02T00:00:00", T0, "encounter", ".csv"
        )
        (tier2 / sid / "ehr_tab" / csv_name).write_text(
            "charttime_iso,feature_key,valuenum\n"
            "2015-01-02T00:00:00,hr,88\n"
            "2015-01-02T01:00:00,map,72\n"
            "2015-01-02T02:00:00,spo2,96\n",
            encoding="utf-8",
        )
    _run(modalities=["ehr_tab"])
    written = _written(tier3)
    assert written, "the feature-spec arm wrote nothing"
    assert not any(
        p.endswith("visits.pt") for p in written
    ), f"the visits arm ran despite a feature spec being present: {written}"


# --- the manifest -----------------------------------------------------------


def test_the_tier3_manifest_is_rebuilt_after_a_real_run(
    roots: tuple[Path, Path],
) -> None:
    """The manifest is what every loader indexes; stale after a run, new tensors
    are invisible to training."""
    tier2, tier3 = roots
    _cohort(tier2)
    _run(modalities=["im"])
    assert list(tier3.glob("manifest.*")), sorted(p.name for p in tier3.iterdir())


def test_the_manifest_is_skipped_when_asked(roots: tuple[Path, Path]) -> None:
    tier2, tier3 = roots
    _cohort(tier2)
    _run(modalities=["im"], skip_manifest=True)
    assert not list(tier3.glob("manifest.*"))


def test_a_dry_run_does_not_touch_the_manifest(roots: tuple[Path, Path]) -> None:
    tier2, tier3 = roots
    _cohort(tier2)
    _run(dry_run=True)
    assert not list(tier3.glob("manifest.*"))


# --- timelines --------------------------------------------------------------


def test_each_written_subject_gets_a_tier3_timeline(roots: tuple[Path, Path]) -> None:
    """Tier-3 timelines are what `index_tier3_subjects` reads; a subject with
    tensors but no timeline is invisible to evaluation.

    Each modality syncs the timeline itself, so this runs one modality at a time:
    with two of them enabled, either one covers for the other and a broken sync
    in one goes unnoticed.

    Caveat on `gen`: disabling its Tier-3 sweep entirely leaves this assertion
    passing, because `run_genomics_tensorize` already produces the timelines on
    its own. The sweep's distinct job is rewriting `rel_path` entries, which this
    fixture does not exercise -- so `gen` is covered here only for the timeline
    existing, not for the sweep doing anything.
    """
    tier2, tier3 = roots
    _cohort(tier2)
    for mod in ("im", "ehr_txt", "ehr_tab", "gen"):
        for p in tier3.rglob("subject_timeline.json"):
            p.unlink()
        _run(modalities=[mod], overwrite=True)
        for sid in SIDS:
            assert (
                tier3 / sid / "subject_timeline.json"
            ).is_file(), (
                f"{mod} wrote tensors for {sid} without syncing its Tier-3 timeline"
            )


# --- failure modes ----------------------------------------------------------


def test_a_missing_tier2_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_utils, "DATA_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="2_preprocess"):
        run_cohort_tensorize(dataset="nosuchcohort", preproc_dir=tmp_path / "absent")


def test_an_empty_cohort_produces_zero_counts(roots: tuple[Path, Path]) -> None:
    tier2, tier3 = roots
    counts = _run()
    assert counts == {"im": 0, "ehr_tab": 0, "ehr_txt": 0, "gen": 0}


def test_a_subject_missing_one_modality_still_gets_the_others(
    roots: tuple[Path, Path],
) -> None:
    """Real cohorts are ragged; one absent folder must not cost the subject."""
    tier2, tier3 = roots
    _cohort(tier2)
    import shutil

    shutil.rmtree(tier2 / "sub_A" / "ehr_txt")
    counts = _run(modalities=["im", "ehr_txt"])
    assert counts["ehr_txt"] == len(SIDS) - 1
    assert any(p.startswith("sub_A/im/") for p in _written(tier3))


def test_the_dtype_argument_reaches_the_written_tensors(
    roots: tuple[Path, Path],
) -> None:
    tier2, tier3 = roots
    _cohort(tier2, ["sub_A"])
    _run(modalities=["im"], dtype="float32")
    scan = next(p for p in tier3.rglob("*.pt") if "t1" in p.name)
    assert torch.load(scan, weights_only=False)["volume"].dtype == torch.float32
