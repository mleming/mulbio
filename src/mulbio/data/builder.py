"""
mulbio/data/builder.py

Declarative JSON config adapter that builds stratified train/val/test
PyTorch DataLoaders for `LongitudinalSubjectDataset` and `LongitudinalPairDataset`,
and flattens experiment JSON configs for MLflow parameter logging.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from mulbio.data.collate import (
    collate_longitudinal_pairs,
    collate_longitudinal_subjects,
)
from mulbio.data.splits import (
    SubjectSplitAssignment,
    build_pair_dataset_splits,
    build_subject_dataset_splits,
)
from mulbio.device import default_pin_memory


def load_experiment_config(
    config_or_path: str | Path | Mapping[str, Any],
) -> dict[str, Any]:
    """Load an experiment specification from a `.json` path or mapping."""
    if isinstance(config_or_path, (str, Path)):
        path = Path(config_or_path)
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(json.dumps(dict(config_or_path)))


def build_dataloaders_from_config(
    exp_cfg: Mapping[str, Any],
) -> tuple[dict[str, DataLoader[Any]], SubjectSplitAssignment]:
    """
    Instantiate `{"train": DataLoader, "val": DataLoader, "test": DataLoader}`
    and the underlying `SubjectSplitAssignment` directly from a parsed JSON config.
    """
    seed = int(exp_cfg.get("seed", 42))
    data_cfg = dict(exp_cfg["data"])

    mode = str(data_cfg.get("mode", "subject")).lower()
    dataset_name = str(data_cfg["dataset"])
    index_source = data_cfg.get("index_source", "auto")

    raw_ratios = data_cfg.get("ratios", [0.8, 0.1, 0.1])
    if len(raw_ratios) != 3:
        raise ValueError(
            f"`data.ratios` must have 3 elements [train, val, test], got {raw_ratios!r}"
        )
    ratios = (float(raw_ratios[0]), float(raw_ratios[1]), float(raw_ratios[2]))

    tier_root = Path(data_cfg["tier_root"]) if data_cfg.get("tier_root") else None
    split_file = Path(data_cfg["split_file"]) if data_cfg.get("split_file") else None
    weights_only = bool(data_cfg.get("weights_only", True))

    if mode == "subject":
        datasets, assignment = build_subject_dataset_splits(
            dataset=dataset_name,
            tier_root=tier_root,
            index_source=index_source,
            ratios=ratios,
            seed=seed,
            split_file=split_file,
            modalities=data_cfg.get("modalities"),
            min_dynamic_events=int(data_cfg.get("min_dynamic_events", 1)),
            max_events_per_subject=data_cfg.get("max_events_per_subject"),
            weights_only=weights_only,
        )
        collate_fn = collate_longitudinal_subjects
    elif mode == "pair":
        ctx_mods = tuple(
            data_cfg.get("context_modalities", ("im", "ehr_txt", "ehr_tab"))
        )
        tgt_mods = tuple(
            data_cfg.get("target_modalities", ("im", "ehr_txt", "ehr_tab"))
        )
        datasets, assignment = build_pair_dataset_splits(  # type: ignore[assignment]
            dataset=dataset_name,
            tier_root=tier_root,
            index_source=index_source,
            ratios=ratios,
            seed=seed,
            split_file=split_file,
            context_modalities=ctx_mods,
            target_modalities=tgt_mods,
            min_delta_days=float(data_cfg.get("min_delta_days", 0.0)),
            max_delta_days=float(data_cfg.get("max_delta_days", 3650.0)),
            allow_same_event=bool(data_cfg.get("allow_same_event", False)),
            weights_only=weights_only,
        )
        collate_fn = collate_longitudinal_pairs
    else:
        raise ValueError(
            f"Unsupported `data.mode` {mode!r}; expected 'subject' or 'pair'."
        )

    loader_cfg = dict(data_cfg.get("loader", {}))
    batch_size = int(loader_cfg.get("batch_size", 4))
    num_workers = int(loader_cfg.get("num_workers", 2))
    # Pinning only helps a CUDA host-to-device copy; on CPU or MPS it costs a
    # page-locked staging copy per batch and makes PyTorch warn on every loader.
    pin_memory = bool(loader_cfg.get("pin_memory", default_pin_memory()))
    drop_last_train = bool(loader_cfg.get("drop_last_train", False))

    loaders: dict[str, DataLoader[Any]] = {}
    for split_name, ds in datasets.items():
        is_train = split_name == "train"
        # Guard against shuffle=True on an empty split during tiny 1-subject debug runs
        has_items = len(ds) > 0
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(is_train and has_items),
            num_workers=num_workers if has_items else 0,
            pin_memory=pin_memory,
            drop_last=(drop_last_train and is_train and len(ds) >= batch_size),
            collate_fn=collate_fn,
        )

    return loaders, assignment


def flatten_config_for_mlflow(
    exp_cfg: Mapping[str, Any],
) -> dict[str, str | int | float | bool]:
    """
    Extract both top-level allowlisted keys (matching `scripts/export_mlflow_public.py`)
    and dot-separated nested keys for `mlflow.log_params(...)`.
    """
    flat: dict[str, str | int | float | bool] = {}

    def _walk(prefix: str, obj: Any) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                # Skip filesystem paths so internal VM paths don't clutter params
                if k in {"split_file", "tier_root"}:
                    continue
                next_key = f"{prefix}.{k}" if prefix else str(k)
                _walk(next_key, v)
        elif isinstance(obj, (list, tuple)):
            flat[prefix] = "+".join(str(x) for x in obj)
        elif isinstance(obj, (str, int, float, bool)):
            flat[prefix] = obj

    _walk("", exp_cfg)

    # Mirror short names expected by `ALLOWED_PARAMS` in scripts/export_mlflow_public.py
    model_cfg = exp_cfg.get("model", {})
    optim_cfg = exp_cfg.get("optim", {})
    data_cfg = exp_cfg.get("data", {})
    if isinstance(model_cfg, Mapping):
        for k in ("model_arch", "embed_dim", "jepa_ema", "predictor_depth"):
            if k in model_cfg:
                flat[k] = model_cfg[k]
    if isinstance(optim_cfg, Mapping):
        for k in ("lr", "epochs"):
            if k in optim_cfg:
                flat[k] = optim_cfg[k]
    if isinstance(data_cfg, Mapping):
        mods = data_cfg.get("modalities") or data_cfg.get("context_modalities")
        if isinstance(mods, (list, tuple)):
            flat["modalities"] = "+".join(str(m) for m in mods)
        loader_cfg = data_cfg.get("loader", {})
        if isinstance(loader_cfg, Mapping) and "batch_size" in loader_cfg:
            flat["batch_size"] = loader_cfg["batch_size"]

    return flat
