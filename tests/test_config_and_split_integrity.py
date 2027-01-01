"""Config resolution and split-integrity tests.

Nothing in the suite previously loaded a config file or exercised `trainer.py`, so configs
could drift onto keys the trainer does not read and silently train on synthetic fallback
data. These tests pin both the config contract and the split invariants.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest
import torch

from mulbio.data.discovery import DiscoveryError, discover_cohorts, is_auto
from mulbio.data.splits import SubjectSplitAssignment, build_stratified_subject_splits
from mulbio.data.utils import deterministic_train_subset

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATHS = sorted((REPO_ROOT / "configs").glob("*.json"))


def _load_trainer():
    spec = importlib.util.spec_from_file_location(
        "mulbio_trainer", REPO_ROOT / "src/mulbio/training/trainer.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mulbio_trainer"] = mod
    spec.loader.exec_module(mod)
    return mod


def _modality_absent_from_checkout(data_cfg: dict) -> bool:
    """True when nothing under datasets/ holds any modality this config asks for.

    Deliberately per-modality rather than "is there any Tier-3 data at all": a checkout
    holding brain volumes but no genomes must still exercise the imaging configs, and a
    global check would wave all four through the moment one cohort was tensorized.
    """
    mods = [str(m) for m in data_cfg.get("modalities", []) if str(m).strip()]
    if not mods:
        return False
    try:
        return not any(discover_cohorts(m, REPO_ROOT / "datasets") for m in mods)
    except DiscoveryError:
        return False


def test_configs_exist() -> None:
    assert CONFIG_PATHS, "no configs found"


@pytest.mark.parametrize("config_path", CONFIG_PATHS, ids=lambda p: p.name)
def test_config_resolves_a_cohort(config_path: Path) -> None:
    """Every config must name a Tier-3 cohort the trainer can actually resolve."""
    trainer = _load_trainer()
    data_cfg = json.loads(config_path.read_text(encoding="utf-8")).get("data", {})
    try:
        resolved = trainer._resolve_tier3_dataset_name(data_cfg)
    except DiscoveryError:
        # A `dataset: "auto"` config resolves against whatever has been tensorized, so a
        # checkout with no Tier-3 data has nothing to find. Raising there is the intended
        # behaviour -- the alternative is training on an empty set and still reporting a
        # loss -- so it is a failure only when data is actually present to discover.
        if is_auto(data_cfg.get("dataset")) and _modality_absent_from_checkout(
            data_cfg
        ):
            pytest.skip(
                "this modality is not tensorized here; discovery raised, as designed"
            )
        raise
    assert resolved, (
        f"{config_path.name} resolves no cohort, so the trainer skips Tier-3 entirely "
        "and silently falls back to synthetic data"
    )
    if isinstance(resolved, list):
        assert len(resolved) >= 2
        assert all(isinstance(c, str) and c for c in resolved)


@pytest.mark.parametrize("config_path", CONFIG_PATHS, ids=lambda p: p.name)
def test_config_uses_no_keys_the_trainer_ignores(config_path: Path) -> None:
    trainer = _load_trainer()
    import logging

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    logger = logging.getLogger("test_cfg")
    raised = trainer.warn_misplaced_config_keys(cfg, config_path, logger)
    assert not raised, f"{config_path.name} sets keys the trainer never reads: {raised}"


@pytest.mark.parametrize("config_path", CONFIG_PATHS, ids=lambda p: p.name)
def test_config_modality_is_declared_where_the_trainer_reads_it(
    config_path: Path,
) -> None:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    resolved = str(
        model_cfg.get("modality") or (data_cfg.get("modalities") or ["gen"])[0]
    )
    assert resolved in {
        "gen",
        "im",
        "ehr",
        "ehr_tab",
        "ehr_txt",
    }, f"{config_path.name} resolves modality={resolved!r}"


def _assignment(train, val, test, dataset="c", seed=42, ratios=(0.8, 0.1, 0.1)):
    return SubjectSplitAssignment(
        dataset=dataset,
        seed=seed,
        ratios=ratios,
        train=tuple(train),
        val=tuple(val),
        test=tuple(test),
        stratum_counts={},
    )


def test_empty_split_is_never_written(tmp_path: Path) -> None:
    """A run against a cohort with no tensors must not leave a poisoned split file behind."""
    empty = _assignment([], [], [])
    with pytest.raises(ValueError, match="Refusing to write an empty split"):
        empty.save_json(tmp_path / "splits_seed42.json")
    assert not (tmp_path / "splits_seed42.json").exists()


def test_empty_split_is_rejected_on_load(tmp_path: Path) -> None:
    path = tmp_path / "splits_seed42.json"
    path.write_text(
        json.dumps(
            {
                "dataset": "c",
                "seed": 42,
                "ratios": [0.8, 0.1, 0.1],
                "splits": {"train": [], "val": [], "test": []},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contains no subjects"):
        SubjectSplitAssignment.load_json(path)


def test_split_file_mismatch_is_rejected(tmp_path: Path) -> None:
    """Reusing a split file under a different seed or ratios must fail loudly."""
    path = tmp_path / "splits_seed42.json"
    _assignment(["a", "b", "c"], ["d"], ["e"]).save_json(path)

    assert (
        SubjectSplitAssignment.load_json(path, expect_dataset="c", expect_seed=42).seed
        == 42
    )
    with pytest.raises(ValueError, match="seed"):
        SubjectSplitAssignment.load_json(path, expect_seed=1337)
    with pytest.raises(ValueError, match="ratios"):
        SubjectSplitAssignment.load_json(path, expect_ratios=(0.7, 0.15, 0.15))
    with pytest.raises(ValueError, match="dataset"):
        SubjectSplitAssignment.load_json(path, expect_dataset="other")


def _build_cohort(root: Path, n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    sids: list[str] = []
    for i in range(n):
        sid = f"P{i:05d}"
        sids.append(sid)
        mods = ["ehr_tab"] + (["ehr_txt"] if rng.random() < 0.45 else [])
        n_visits = 1 if rng.random() < 0.35 else rng.randint(2, 5)
        for m in mods:
            d = root / sid / m
            d.mkdir(parents=True, exist_ok=True)
            for v in range(n_visits):
                torch.save(
                    {
                        "code_ids": torch.ones(2, dtype=torch.long),
                        "values": torch.zeros(2),
                        "timestamps": torch.zeros(2),
                        "days_from_t0": torch.tensor(float(v)),
                    },
                    d / f"2010-01-{v + 1:02d}_d+{v:05d}_v.pt",
                )
    return sids


@pytest.mark.parametrize("ratios", [(0.8, 0.1, 0.1), (0.7, 0.15, 0.15)])
def test_preprocessing_fit_subjects_never_reach_val_or_test(
    tmp_path: Path, ratios
) -> None:
    """Subjects that shaped vocabularies and scalers must be pinned to train.

    Preprocessing runs before any split exists and uses a flat cut; the trainer uses a
    stratified one. Without the recorded manifest the two disagree, and the disagreement
    is a held-out subject whose data is already baked into the feature scaler.
    """
    root = tmp_path / "3_tensor"
    sids = _build_cohort(root, 160, seed=3)

    fitted = deterministic_train_subset(
        sorted(sids), "c", seed=42, train_ratio=0.8, tier_root=root
    )
    assert (root / "preprocessing_fit_manifest.json").is_file()

    assignment = build_stratified_subject_splits(
        dataset="c",
        tier_root=root,
        index_source="scan",
        ratios=ratios,
        seed=42,
        modalities=["ehr_tab", "ehr_txt"],
    )
    held_out = set(assignment.val) | set(assignment.test)
    leaked = fitted & held_out
    assert (
        not leaked
    ), f"{len(leaked)} fitted subject(s) landed in val/test: {sorted(leaked)[:5]}"
    assert set(assignment.train) >= fitted


def test_split_without_fit_manifest_is_still_disjoint(tmp_path: Path) -> None:
    root = tmp_path / "3_tensor"
    _build_cohort(root, 60, seed=11)
    a = build_stratified_subject_splits(
        dataset="c",
        tier_root=root,
        index_source="scan",
        ratios=(0.8, 0.1, 0.1),
        seed=42,
        modalities=["ehr_tab", "ehr_txt"],
    )
    a.verify_disjoint()
    assert len(a.train) + len(a.val) + len(a.test) == 60
