"""Published-split handling: parsing, provenance, and the guards that keep it honest.

The failure this file exists to prevent is a run that *looks* comparable to published
baselines but silently used a local split -- because the published file was missing,
because its identifiers did not join, or because a stale split file was reused.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from mulbio.data.dataset import TensorEventRecord
from mulbio.data.official_splits import (
    OfficialSplitUnavailable,
    find_official_split_file,
    has_official_split,
    load_official_assignment,
    official_split_source,
    overlap_with_cohort,
)
from mulbio.data.splits import (
    SubjectSplitAssignment,
    build_stratified_subject_splits,
    resolve_official_split,
)

SPLIT_NAME = "mimic-cxr-2.0.0-split.csv.gz"
HEADER = "dicom_id,study_id,subject_id,split\n"


def write_split(path: Path, rows: list[tuple[str, str]]) -> Path:
    """`rows` are `(subject_id, split)`; one DICOM row each unless repeated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = HEADER + "".join(
        f"d{i},s{i},{sid},{fold}\n" for i, (sid, fold) in enumerate(rows)
    )
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(body.encode()))
    else:
        path.write_text(body, encoding="utf-8")
    return path


def records_for(subject_ids: list[str], tmp_path: Path) -> list[TensorEventRecord]:
    return [
        TensorEventRecord(
            dataset="mimic_iv",
            subject_id=sid,
            modality="ehr_tab",
            t0_iso="2000-01-01",
            acq_date_iso="2000-01-01",
            days_from_t0=0.0,
            is_static=False,
            rel_path=f"{sid}/ehr_tab/e.pt",
            abs_path=tmp_path / sid / "ehr_tab" / "e.pt",
        )
        for sid in subject_ids
    ]


# --------------------------------------------------------------------------- parsing


def test_registry_only_lists_cohorts_that_publish_a_split() -> None:
    assert has_official_split("mimic_iv")
    assert official_split_source("mimic_iv") == "mimic_cxr_2.0.0"
    for cohort in ("oasis", "adni", "abide", "openneuro", "eicu", "1000_genomes"):
        assert not has_official_split(cohort), f"{cohort} publishes no split"
        assert official_split_source(cohort) is None


def test_validate_fold_is_renamed_to_val(tmp_path: Path) -> None:
    write_split(
        tmp_path / SPLIT_NAME, [("1", "train"), ("2", "validate"), ("3", "test")]
    )
    got = load_official_assignment("mimic_iv", raw_dir=tmp_path)
    assert got == {"1": "train", "2": "val", "3": "test"}


def test_plain_csv_is_accepted(tmp_path: Path) -> None:
    write_split(tmp_path / "mimic-cxr-2.0.0-split.csv", [("1", "train")])
    assert load_official_assignment("mimic_iv", raw_dir=tmp_path) == {"1": "train"}


def test_found_in_the_mimic_cxr_jpg_subdirectory(tmp_path: Path) -> None:
    write_split(tmp_path / "mimic_cxr_jpg" / SPLIT_NAME, [("1", "train")])
    found = find_official_split_file("mimic_iv", tmp_path)
    assert found is not None and found.parent.name == "mimic_cxr_jpg"


def test_many_dicom_rows_per_subject_collapse_to_one_fold(tmp_path: Path) -> None:
    write_split(tmp_path / SPLIT_NAME, [("7", "train")] * 5 + [("8", "test")] * 3)
    assert load_official_assignment("mimic_iv", raw_dir=tmp_path) == {
        "7": "train",
        "8": "test",
    }


def test_subject_in_two_folds_is_rejected(tmp_path: Path) -> None:
    write_split(tmp_path / SPLIT_NAME, [("7", "train"), ("7", "test")])
    with pytest.raises(OfficialSplitUnavailable, match="more than one fold"):
        load_official_assignment("mimic_iv", raw_dir=tmp_path)


def test_unknown_fold_label_is_rejected(tmp_path: Path) -> None:
    write_split(tmp_path / SPLIT_NAME, [("7", "holdout")])
    with pytest.raises(OfficialSplitUnavailable, match="unrecognised split label"):
        load_official_assignment("mimic_iv", raw_dir=tmp_path)


def test_wrong_columns_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "mimic-cxr-2.0.0-split.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(OfficialSplitUnavailable, match="missing column"):
        load_official_assignment("mimic_iv", raw_dir=tmp_path)


def test_missing_file_raises_with_an_actionable_message(tmp_path: Path) -> None:
    with pytest.raises(OfficialSplitUnavailable) as exc:
        load_official_assignment("mimic_iv", raw_dir=tmp_path)
    text = str(exc.value)
    assert "1_download.py" in text and "use_official_split" in text


def test_cohort_without_a_published_split_cannot_be_asked_for_one() -> None:
    with pytest.raises(OfficialSplitUnavailable, match="publishes no official split"):
        load_official_assignment("oasis")


# ----------------------------------------------------------------------- resolution


def test_resolve_is_inert_for_cohorts_without_a_published_split() -> None:
    assert resolve_official_split("oasis", use_official_split=True) == (
        "hash",
        None,
        {},
    )


def test_resolve_is_inert_when_switched_off() -> None:
    assert resolve_official_split("mimic_iv", use_official_split=False) == (
        "hash",
        None,
        {},
    )


def test_resolve_reports_provenance(tmp_path: Path) -> None:
    write_split(tmp_path / SPLIT_NAME, [("1", "train"), ("2", "train"), ("3", "test")])
    source, assignment, prov = resolve_official_split(
        "mimic_iv", True, raw_dir=tmp_path
    )
    assert source == "mimic_cxr_2.0.0"
    assert assignment == {"1": "train", "2": "train", "3": "test"}
    assert prov["published_subjects"] == 3
    assert prov["published_folds"] == {"train": 2, "test": 1}
    assert prov["source_file"] == SPLIT_NAME


# -------------------------------------------------------------------- the splitter


def test_published_folds_are_honoured_verbatim(tmp_path: Path) -> None:
    sids = [str(10000000 + i) for i in range(12)]
    external = {s: "test" for s in sids}  # every subject published as test
    out = build_stratified_subject_splits(
        dataset="mimic_iv",
        records=records_for(sids, tmp_path),
        external_assignment=external,
        split_source="mimic_cxr_2.0.0",
    )
    assert set(out.test) == set(sids)
    assert out.train == () and out.val == ()
    out.verify_disjoint()


def test_ratios_apply_only_to_subjects_the_published_split_omits(
    tmp_path: Path,
) -> None:
    published = [f"p{i}" for i in range(4)]
    local = [f"L{i}" for i in range(20)]
    external = {s: "test" for s in published}
    out = build_stratified_subject_splits(
        dataset="mimic_iv",
        records=records_for(published + local, tmp_path),
        ratios=(0.5, 0.25, 0.25),
        external_assignment=external,
        split_source="mimic_cxr_2.0.0",
    )
    # every published subject in test, and the 20 local ones cut 50/25/25 among themselves
    assert set(published) <= set(out.test)
    assert sum(1 for s in out.train if s.startswith("L")) == 10
    assert (
        len(out.train) == 10
    ), "published subjects must not inflate the local train cut"
    out.verify_disjoint()


def test_identifier_mismatch_raises_instead_of_falling_back(tmp_path: Path) -> None:
    """The silent-degradation case: a real file whose ids do not join."""
    cohort = [f"OAS2_{i:04d}" for i in range(6)]
    external = {str(10000000 + i): "train" for i in range(6)}
    with pytest.raises(ValueError, match="different identifier formats"):
        build_stratified_subject_splits(
            dataset="mimic_iv",
            records=records_for(cohort, tmp_path),
            external_assignment=external,
            split_source="mimic_cxr_2.0.0",
        )


def test_bad_fold_name_in_an_external_assignment_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown fold"):
        build_stratified_subject_splits(
            dataset="mimic_iv",
            records=records_for(["1", "2"], tmp_path),
            external_assignment={
                "1": "validate"
            },  # must already be normalised to "val"
        )


def test_partial_coverage_counts_are_recorded(tmp_path: Path) -> None:
    out = build_stratified_subject_splits(
        dataset="mimic_iv",
        records=records_for([f"s{i}" for i in range(10)], tmp_path),
        external_assignment={"s0": "test", "s1": "test"},
        split_source="mimic_cxr_2.0.0",
    )
    assert out.split_provenance["external_subjects"] == 2
    assert out.split_provenance["local_subjects"] == 8


# ----------------------------------------------------------- the stale-file guard


def test_split_source_round_trips(tmp_path: Path) -> None:
    out = build_stratified_subject_splits(
        dataset="mimic_iv",
        records=records_for([f"s{i}" for i in range(6)], tmp_path),
        external_assignment={"s0": "test"},
        split_source="mimic_cxr_2.0.0",
        split_provenance={"published_subjects": 1},
    )
    path = tmp_path / "split.json"
    out.save_json(path)
    assert json.loads(path.read_text())["split_source"] == "mimic_cxr_2.0.0"
    back = SubjectSplitAssignment.load_json(path, expect_source="mimic_cxr_2.0.0")
    assert back.split_source == "mimic_cxr_2.0.0"
    assert back.split_provenance["published_subjects"] == 1


def test_a_stale_hash_split_is_rejected_when_the_published_one_is_requested(
    tmp_path: Path,
) -> None:
    """Without this, switching the default on would reuse the old file and change nothing."""
    out = build_stratified_subject_splits(
        dataset="mimic_iv", records=records_for([f"s{i}" for i in range(6)], tmp_path)
    )
    path = tmp_path / "split.json"
    out.save_json(path)
    assert out.split_source == "hash"
    with pytest.raises(ValueError, match="split_source"):
        SubjectSplitAssignment.load_json(path, expect_source="mimic_cxr_2.0.0")


def test_a_published_split_is_rejected_when_the_local_one_is_requested(
    tmp_path: Path,
) -> None:
    out = build_stratified_subject_splits(
        dataset="mimic_iv",
        records=records_for([f"s{i}" for i in range(6)], tmp_path),
        external_assignment={"s0": "test"},
        split_source="mimic_cxr_2.0.0",
    )
    path = tmp_path / "split.json"
    out.save_json(path)
    with pytest.raises(ValueError, match="split_source"):
        SubjectSplitAssignment.load_json(path, expect_source="hash")


def test_split_files_predating_provenance_load_as_hash(tmp_path: Path) -> None:
    legacy = {
        "dataset": "mimic_iv",
        "seed": 42,
        "ratios": [0.8, 0.1, 0.1],
        "splits": {"train": ["a"], "val": ["b"], "test": ["c"]},
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = SubjectSplitAssignment.load_json(path, expect_source="hash")
    assert loaded.split_source == "hash"
    assert loaded.split_provenance == {}


# ------------------------------------------------------------------------- helpers


def test_overlap_with_cohort_counts_matches() -> None:
    assert overlap_with_cohort({"a": "train", "b": "test"}, ["a", "b", "c"]) == (2, 3)
    assert overlap_with_cohort({}, ["a"]) == (0, 1)


# ------------------------------------------------- the dataset/seed/ratios guard
# These expectations were previously never passed at the production call sites, so a
# changed seed was silently ignored despite the docstring promising otherwise.


def _frozen(
    tmp_path: Path, seed: int = 42, ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
):
    import torch

    sids = [f"s{i}" for i in range(20)]
    for s in sids:
        d = tmp_path / s / "ehr_tab"
        d.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"values": torch.zeros(2, 3), "days_from_t0": torch.zeros(2)}, d / "e.pt"
        )
    recs = [
        TensorEventRecord(
            dataset="oasis",
            subject_id=s,
            modality="ehr_tab",
            t0_iso="2000-01-01",
            acq_date_iso="2000-01-01",
            days_from_t0=0.0,
            is_static=False,
            rel_path=f"{s}/ehr_tab/e.pt",
            abs_path=tmp_path / s / "ehr_tab" / "e.pt",
        )
        for s in sids
    ]
    path = tmp_path / "splits_seed42.json"
    build_stratified_subject_splits(
        dataset="oasis", records=recs, seed=seed, ratios=ratios
    ).save_json(path)
    return path


def test_a_matching_configuration_is_accepted(tmp_path: Path) -> None:
    from mulbio.data.splits import build_subject_dataset_splits

    path = _frozen(tmp_path)
    _, assignment = build_subject_dataset_splits(
        dataset="oasis",
        tier_root=tmp_path,
        split_file=path,
        seed=42,
        ratios=(0.8, 0.1, 0.1),
    )
    assert len(assignment.train) + len(assignment.val) + len(assignment.test) == 20


def test_a_changed_seed_no_longer_passes_silently(tmp_path: Path) -> None:
    from mulbio.data.splits import build_subject_dataset_splits

    path = _frozen(tmp_path)
    with pytest.raises(ValueError, match="seed: file=42 requested=1337"):
        build_subject_dataset_splits(
            dataset="oasis",
            tier_root=tmp_path,
            split_file=path,
            seed=1337,
            ratios=(0.8, 0.1, 0.1),
        )


def test_changed_ratios_are_rejected(tmp_path: Path) -> None:
    from mulbio.data.splits import build_subject_dataset_splits

    path = _frozen(tmp_path)
    with pytest.raises(ValueError, match="ratios"):
        build_subject_dataset_splits(
            dataset="oasis",
            tier_root=tmp_path,
            split_file=path,
            seed=42,
            ratios=(0.7, 0.15, 0.15),
        )


def test_equivalent_unnormalized_ratios_are_not_a_mismatch(tmp_path: Path) -> None:
    """`[8, 1, 1]` describes the same split as `[0.8, 0.1, 0.1]`; the file stores the
    normalized form, so comparing raw against stored would reject a valid config."""
    from mulbio.data.splits import build_subject_dataset_splits

    path = _frozen(tmp_path)
    _, assignment = build_subject_dataset_splits(
        dataset="oasis",
        tier_root=tmp_path,
        split_file=path,
        seed=42,
        ratios=(8.0, 1.0, 1.0),
    )
    assert assignment.ratios == pytest.approx((0.8, 0.1, 0.1))


def test_normalize_ratios_rejects_degenerate_input() -> None:
    from mulbio.data.splits import normalize_ratios

    assert normalize_ratios((8.0, 1.0, 1.0)) == pytest.approx((0.8, 0.1, 0.1))
    with pytest.raises(ValueError, match="positive"):
        normalize_ratios((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="non-negative"):
        normalize_ratios((-1.0, 1.0, 1.0))
