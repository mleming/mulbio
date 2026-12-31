"""`"dataset": "auto"` must find cohorts on disk, and must never resolve to nothing.

Every stage config repeating the same cohort list goes stale the moment one is
tensorized or removed. The Tier-3 layout makes the list derivable, but discovery
introduces two failure modes worse than a stale list: resolving to an empty set (the
run trains on nothing and still reports a loss) and leaving no record of what was
resolved (the run cannot be reproduced once the directory changes).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mulbio.data.discovery import (
    AUTO,
    DiscoveryError,
    describe_discovery,
    discover_cohorts,
    is_auto,
    resolve_datasets,
)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    layout = {
        "adni": ["im/brain", "gen"],
        "oasis": ["im/brain"],
        "abide": ["im/brain"],
        "openneuro": ["im/brain"],
        "mimic_iv": ["im/chest", "ehr_tab", "ehr_txt"],
        "eicu": ["ehr_tab"],
        "1000_genomes": ["gen"],
        "untensorized": [],
    }
    for cohort, mods in layout.items():
        for subject in ("sub001", "sub002"):
            for mod in mods:
                (tmp_path / cohort / "3_tensor" / subject / mod).mkdir(parents=True)
        if not mods:
            (tmp_path / cohort / "1_raw").mkdir(parents=True)
    return tmp_path


def test_discovery_finds_the_right_cohorts(tree: Path) -> None:
    assert discover_cohorts("im/brain", tree) == ["abide", "adni", "oasis", "openneuro"]
    assert discover_cohorts("im/chest", tree) == ["mimic_iv"]
    assert discover_cohorts("gen", tree) == ["1000_genomes", "adni"]
    assert discover_cohorts("ehr_tab", tree) == ["eicu", "mimic_iv"]


def test_a_cohort_without_tier3_is_skipped(tree: Path) -> None:
    assert "untensorized" not in discover_cohorts("gen", tree)


def test_results_are_sorted_so_splits_stay_reproducible(tree: Path) -> None:
    hits = discover_cohorts("im/brain", tree)
    assert hits == sorted(hits)


def test_several_modalities_intersect_rather_than_union(tree: Path) -> None:
    """A config naming two modalities describes subjects that have both."""
    assert resolve_datasets(["ehr_tab", "ehr_txt"], tree) == ["mimic_iv"]
    assert resolve_datasets(["gen"], tree) == ["1000_genomes", "adni"]
    # adni has gen and im/brain; nothing else has both
    assert resolve_datasets(["gen", "im/brain"], tree) == ["adni"]


def test_resolving_to_nothing_raises_rather_than_training_on_an_empty_set(
    tree: Path,
) -> None:
    with pytest.raises(DiscoveryError, match="no tensorized cohort"):
        resolve_datasets(["im/abdomen"], tree)


def test_the_error_names_what_was_found_per_modality(tree: Path) -> None:
    with pytest.raises(DiscoveryError) as exc:
        resolve_datasets(["gen", "im/chest"], tree)
    text = str(exc.value)
    assert "gen:" in text and "im/chest:" in text, text


def test_an_unknown_modality_is_caught_immediately(tree: Path) -> None:
    """A typo would otherwise look identical to a cohort that was never tensorized."""
    with pytest.raises(DiscoveryError, match="Unknown modality"):
        discover_cohorts("ehr_tabb", tree)


def test_a_mistyped_body_part_is_caught_by_the_empty_guard(tree: Path) -> None:
    """Body parts are open-ended, so there is no list to check them against."""
    assert discover_cohorts("im/brian", tree) == []
    with pytest.raises(DiscoveryError, match="no tensorized cohort"):
        resolve_datasets(["im/brian"], tree)


def test_auto_without_modalities_is_rejected(tree: Path) -> None:
    with pytest.raises(DiscoveryError, match="no data.modalities"):
        resolve_datasets([], tree)


def test_is_auto_accepts_the_forms_a_config_might_use() -> None:
    assert is_auto("auto") and is_auto("AUTO") and is_auto(" auto ")
    assert is_auto(["auto"])
    assert not is_auto("adni")
    assert not is_auto(["adni", "oasis"])
    assert not is_auto(None)
    assert AUTO == "auto"


def test_the_resolution_is_recorded_for_reproducibility(tree: Path) -> None:
    resolved = resolve_datasets(["gen"], tree)
    record = describe_discovery(["gen"], resolved, tree)
    assert record["resolved_cohorts"] == ["1000_genomes", "adni"]
    assert record["n_resolved"] == 2
    assert record["dataset_spec"] == "auto"
    assert str(tree) == record["data_root"]


def test_probing_stops_early_rather_than_walking_every_subject(tree: Path) -> None:
    """A cohort either tensorized a modality or it did not."""
    big = tree / "huge" / "3_tensor"
    for i in range(50):
        (big / f"sub{i:03d}").mkdir(parents=True)
    (big / "sub000" / "gen").mkdir()
    assert "huge" in discover_cohorts("gen", tree, max_probe=4)
    # present only on a late subject: not found with a small probe, found with a big one
    (big / "sub049" / "ehr_tab").mkdir()
    assert "huge" not in discover_cohorts("ehr_tab", tree, max_probe=4)
    assert "huge" in discover_cohorts("ehr_tab", tree, max_probe=60)


def test_a_missing_data_root_yields_nothing_without_crashing(tmp_path: Path) -> None:
    assert discover_cohorts("gen", tmp_path / "nope") == []
