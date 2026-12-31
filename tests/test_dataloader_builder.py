"""`mulbio.data.builder` turns a JSON config into the loaders a run trains on.

It had no test, which is how its `pin_memory` default came to be changed without
anything exercising it. The checks here are the ones that fail loudly in CI
rather than quietly in a run: a malformed `ratios`, an unknown `mode`, a
`pin_memory` default that pins on hardware where pinning only costs, and the
MLflow parameter flattening that decides what a published run records about
itself.

`flatten_config_for_mlflow` deliberately drops `split_file` and `tier_root`,
because those are absolute paths on whatever machine trained the model and would
otherwise be published with the run.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from mulbio.data.builder import (
    build_dataloaders_from_config,
    flatten_config_for_mlflow,
    load_experiment_config,
)
from mulbio.device import default_pin_memory


def _cfg(**data_over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"dataset": "nowhere", "mode": "subject", "ratios": [0.8, 0.1, 0.1]}
    data.update(data_over)
    return {"seed": 42, "data": data}


# --- config loading ---------------------------------------------------------


def test_a_config_loads_from_a_path_or_a_mapping(tmp_path: Path) -> None:
    payload = {"seed": 7, "data": {"dataset": "x"}}
    path = tmp_path / "exp.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_experiment_config(path) == payload
    assert load_experiment_config(str(path)) == payload
    assert load_experiment_config(payload) == payload


def test_loading_a_mapping_returns_a_copy(tmp_path: Path) -> None:
    """The loaded config is mutated downstream; the caller's must not change with it."""
    original = {"seed": 7, "data": {"dataset": "x", "ratios": [0.8, 0.1, 0.1]}}
    loaded = load_experiment_config(original)
    loaded["data"]["dataset"] = "mutated"
    assert original["data"]["dataset"] == "x", "the caller's config was modified in place"


# --- validation -------------------------------------------------------------


def test_a_malformed_ratio_list_is_refused(tmp_path: Path) -> None:
    """Two ratios would silently drop the test split."""
    with pytest.raises(ValueError, match="3 elements"):
        build_dataloaders_from_config(_cfg(ratios=[0.9, 0.1], tier_root=str(tmp_path)))


def test_an_unknown_mode_names_the_modes_that_exist(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="subject.*pair|pair.*subject"):
        build_dataloaders_from_config(_cfg(mode="triplet", tier_root=str(tmp_path)))


def test_a_missing_dataset_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        build_dataloaders_from_config({"seed": 1, "data": {"mode": "subject"}})


# --- the loader defaults ----------------------------------------------------


def test_pinned_memory_is_off_unless_the_copy_is_to_cuda() -> None:
    """Pinning only helps a CUDA host-to-device copy.

    Switched on elsewhere it costs a page-locked staging copy per batch and makes
    PyTorch warn on every loader, which is what the default used to do.
    """
    assert default_pin_memory(torch.device("cpu")) is False
    assert default_pin_memory(torch.device("mps")) is False
    assert default_pin_memory(torch.device("cuda")) is True
    # With no device named it follows the machine, so a CPU-only box stays off.
    assert default_pin_memory() is torch.cuda.is_available()


# --- what a run publishes about itself --------------------------------------


def test_flattening_drops_machine_local_paths() -> None:
    """`tier_root` and `split_file` are absolute paths on the training machine."""
    flat = flatten_config_for_mlflow(
        {
            "data": {
                "dataset": "mimic_iv",
                "tier_root": "/home/someone/private/datasets",
                "split_file": "/home/someone/private/splits.json",
            }
        }
    )
    joined = " ".join(f"{k}={v}" for k, v in flat.items())
    assert "private" not in joined, f"a local filesystem path reached the run params: {joined}"
    assert "data.dataset" in flat


def test_flattening_keeps_the_short_names_the_exporter_expects() -> None:
    flat = flatten_config_for_mlflow(
        {
            "model": {"model_arch": "jepa", "embed_dim": 512, "predictor_depth": 3},
            "optim": {"lr": 0.001, "epochs": 40},
            "data": {"modalities": ["im", "gen"], "loader": {"batch_size": 8}},
        }
    )
    assert flat["model_arch"] == "jepa"
    assert flat["embed_dim"] == 512
    assert flat["lr"] == 0.001
    assert flat["epochs"] == 40
    assert flat["batch_size"] == 8
    assert flat["modalities"] == "im+gen", "a list must flatten to one scalar param"


def test_flattening_falls_back_to_context_modalities_in_pair_mode() -> None:
    flat = flatten_config_for_mlflow(
        {"data": {"mode": "pair", "context_modalities": ["im", "ehr_txt"]}}
    )
    assert flat["modalities"] == "im+ehr_txt"


def test_nested_keys_are_dotted_and_scalars_survive() -> None:
    flat = flatten_config_for_mlflow({"a": {"b": {"c": 3}}, "flag": True, "name": "x"})
    assert flat["a.b.c"] == 3
    assert flat["flag"] is True
    assert flat["name"] == "x"


def test_a_value_mlflow_cannot_store_is_dropped_not_stringified() -> None:
    """`log_params` takes scalars; a dict arriving as `\"{...}\"` is noise in the UI."""
    flat = flatten_config_for_mlflow({"ok": 1, "nested_empty": {}, "nothing": None})
    assert flat["ok"] == 1
    assert "nothing" not in flat
    assert "nested_empty" not in flat


# --- the loaders a run actually gets ----------------------------------------


def _tier3(tmp_path: Path, n_subjects: int = 6) -> Path:
    """A real Tier-3 tree, built by the tensorizer rather than hand-written."""
    from mulbio.data.tensorize import run_cohort_tensorize
    from mulbio.data.utils import format_temporal_filename

    t0 = "2015-01-01T00:00:00"
    tier2, tier3 = tmp_path / "2_preprocessed", tmp_path / "3_tensor"
    for i in range(n_subjects):
        sid = f"S{i}"
        (tier2 / sid / "ehr_txt").mkdir(parents=True)
        (tier2 / sid / "subject_timeline.json").write_text(
            json.dumps(
                {
                    "dataset": "loadertest", "subject_id": sid, "t0_iso": t0,
                    "t0_source": "tier2_timeline",
                    "static_covariates": {"anchor_age": 60.0},
                }
            ),
            encoding="utf-8",
        )
        for k in range(2):
            acq = f"2015-01-0{k + 2}T00:00:00"
            name = format_temporal_filename(acq, t0, f"note{k}", ".json")
            (tier2 / sid / "ehr_txt" / name).write_text(
                json.dumps(
                    {"text": f"note {k}", "charttime_iso": acq, "note_category": "discharge"}
                ),
                encoding="utf-8",
            )
    run_cohort_tensorize(
        dataset="loadertest", preproc_dir=tier2, out_dir=tier3, modalities=["ehr_txt"],
        tokenizer="byte", max_seq_len=32, skip_manifest=True,
    )
    return tier3


def _loader_cfg(tier3: Path, **loader_over: Any) -> dict[str, Any]:
    loader: dict[str, Any] = {"batch_size": 2, "num_workers": 0}
    loader.update(loader_over)
    return {
        "seed": 42,
        "data": {
            "dataset": "loadertest", "mode": "subject", "tier_root": str(tier3),
            "ratios": [0.6, 0.2, 0.2], "modalities": ["ehr_txt"], "loader": loader,
        },
    }


def test_the_builder_uses_the_device_aware_pin_memory_default(tmp_path: Path) -> None:
    """Testing the helper is not enough; the builder has to call it.

    The previous default pinned unconditionally, which on a CPU or MPS box costs
    a page-locked staging copy per batch and makes PyTorch warn on every loader.
    """
    loaders, _ = build_dataloaders_from_config(_loader_cfg(_tier3(tmp_path)))
    expected = default_pin_memory()
    for name, loader in loaders.items():
        assert loader.pin_memory is expected, (
            f"{name} loader pinned memory {loader.pin_memory} on a device where the "
            f"default is {expected}; the builder is not using `default_pin_memory`"
        )


def test_an_explicit_pin_memory_setting_still_wins(tmp_path: Path) -> None:
    loaders, _ = build_dataloaders_from_config(
        _loader_cfg(_tier3(tmp_path), pin_memory=True)
    )
    assert loaders["train"].pin_memory is True


def test_only_the_training_split_is_shuffled(tmp_path: Path) -> None:
    """Shuffling validation would make a run's metrics depend on iteration order."""
    loaders, _ = build_dataloaders_from_config(_loader_cfg(_tier3(tmp_path)))
    assert type(loaders["train"].sampler).__name__ == "RandomSampler"
    for split in ("val", "test"):
        assert type(loaders[split].sampler).__name__ == "SequentialSampler", (
            f"the {split} split is being shuffled"
        )


def test_dropping_the_last_batch_applies_to_training_only(tmp_path: Path) -> None:
    tier3 = _tier3(tmp_path, n_subjects=10)
    loaders, _ = build_dataloaders_from_config(
        _loader_cfg(tier3, drop_last_train=True, batch_size=2)
    )
    assert loaders["train"].drop_last is True
    assert loaders["val"].drop_last is False
    assert loaders["test"].drop_last is False


def test_a_split_smaller_than_one_batch_keeps_its_data(tmp_path: Path) -> None:
    """`drop_last` on a split of one would train on nothing at all."""
    tier3 = _tier3(tmp_path, n_subjects=6)
    loaders, _ = build_dataloaders_from_config(
        _loader_cfg(tier3, drop_last_train=True, batch_size=64)
    )
    assert loaders["train"].drop_last is False, (
        "drop_last stayed on for a split smaller than one batch, so the loader yields "
        "no batches and the run trains on nothing"
    )


def test_every_subject_lands_in_exactly_one_split(tmp_path: Path) -> None:
    loaders, assignment = build_dataloaders_from_config(_loader_cfg(_tier3(tmp_path)))
    sizes = {name: len(loader.dataset) for name, loader in loaders.items()}
    assert sum(sizes.values()) == 6, f"subjects lost or duplicated across splits: {sizes}"
    assert sizes["train"] > 0 and sizes["val"] > 0, sizes
    assert assignment is not None
