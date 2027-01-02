#!/usr/bin/env python3
"""
Top-level MulBio JEPA trainer driven by a JSON configuration file, with optional
MLflow experiment tracking (experiment name automatically set to the config stem,
e.g. `mulbio-train example1.json` -> MLflow experiment `"example1"`).

Supports:
  1. Tier-3 longitudinal datasets (`data/<dataset>/3_tensor/`) with deterministic
     stratified subject-level train/val/test splits (`mode`: `"subject"` or `"pair"`)
     across `im`, `ehr_txt`, `ehr_tab`, and `gen`.
  2. Legacy `PreprocessedDirectoryDataset` configs.

Usage:
    mulbio-train example1.json
    mulbio-train configs/adni_im.json
    mulbio-train configs/mimic_ehr_tab.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from collections.abc import Sized
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from mulbio.config_schema import validate_trainer_config
from mulbio.data.collate import (
    collate_longitudinal_pairs,
    collate_longitudinal_subjects,
    collate_visit_views,
)
from mulbio.data.dataset import VisitViewDataset
from mulbio.data.discovery import is_auto, resolve_datasets
from mulbio.data.ehr_tab_vocab import (
    DEFAULT_EHR_TAB_VOCAB_SIZE,
)
from mulbio.data.splits import (
    SubjectSplitAssignment,
    build_pair_dataset_splits,
    build_subject_dataset_splits,
)
from mulbio.data.utils import (
    DATA_ROOT,
    get_tier_dir,
    verify_age_prefix_consistency,
    verify_ehr_tab_vocab_consistency,
    verify_text_tokenizer_consistency,
)
from mulbio.data.utils import format_dataset_label as _tr_format_dataset_label
from mulbio.data.utils import parse_dataset_list as _tr_parse_dataset_list
from mulbio.device import configure_backend, describe_device, maybe_compile
from mulbio.device import resolve_device as _resolve_device
from mulbio.dims import DEFAULT_LATENT_DIM
from mulbio.distributed import (
    DistributedContext,
    JEPADispatch,
    init_distributed,
    jepa_call,
    shutdown_distributed,
    unwrap,
)
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.provenance import make_provenance
from mulbio.training.loops import cosine_ema_momentum

try:
    from safetensors.torch import save_file as _save_safetensors  # type: ignore[import-not-found]

    _HAS_SAFETENSORS = True
except ImportError:
    _save_safetensors = None  # type: ignore[assignment]
    _HAS_SAFETENSORS = False


def save_checkpoint(
    model: torch.nn.Module, stem_path: Path, provenance: dict[str, Any] | None = None
) -> Path:
    """Save model weights as `.safetensors` when installed, falling back to `.pt`.

    Args:
        model: The trunk whose `state_dict` is written. A DDP-wrapped model
            should be unwrapped first, or every key carries a `module.` prefix.
        stem_path: Destination without a suffix; the suffix reflects which
            format was used.
        provenance: What the weights were trained on. Stamped into the payload so
            a checkpoint trained on simulated data cannot later be reported as a
            real result -- the evaluation scripts refuse one unless explicitly
            allowed.

    Returns:
        The path actually written, suffix included.


    `provenance` records what the weights were trained on and travels with the file, so
    a loader can refuse a simulated checkpoint on a real-data path. Without it the two
    are indistinguishable apart from the weights themselves, which is how a smoke run's
    output could once be evaluated as though it were a trained model.

    safetensors stores only tensors, so the block goes in its string metadata; the `.pt`
    fallback wraps the state_dict in the shape the loaders already understand.
    """
    if _HAS_SAFETENSORS and _save_safetensors is not None:
        out = stem_path.with_suffix(".safetensors")
        metadata = {"data_provenance": json.dumps(provenance)} if provenance else None
        _save_safetensors(model.state_dict(), str(out), metadata=metadata)
        return out
    out = stem_path.with_suffix(".pt")
    payload: dict[str, Any] = {"state_dict": model.state_dict()}
    if provenance:
        payload["data_provenance"] = provenance
    torch.save(payload, out)
    return out



try:
    from mulbio.data.preprocessed import PreprocessedDirectoryDataset

    _HAS_LEGACY_PREPROCESSED = True
except ImportError:
    PreprocessedDirectoryDataset = None  # type: ignore[assignment,misc]
    _HAS_LEGACY_PREPROCESSED = False

try:
    import mlflow  # type: ignore[import-not-found]

    _HAS_MLFLOW = True
except ImportError:
    mlflow = None
    _HAS_MLFLOW = False

TrainerModality = Literal["gen", "im", "ehr", "ehr_tab", "ehr_txt"]
VALID_TRAINER_MODALITIES: set[str] = {"gen", "im", "ehr", "ehr_tab", "ehr_txt"}


def setup_logger(log_file: Path | None = None) -> logging.Logger:
    """Configure console (and optional file) logging.

    Args:
        log_file: Path to mirror console output into. None logs to the console
            only, which is what an interactive run wants; a detached run should
            pass one, since its console output is not retained.

    Returns:
        The configured logger, which the rest of the run threads through rather
        than reaching for the root logger.
    """
    logger = logging.getLogger("mulbio.trainer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs.

    Seeding all three matters because the pipeline draws from each: Python's
    `random` for split assignment, NumPy inside the tensorizer, and torch for
    initialization and augmentation.

    Args:
        seed: The seed applied to every generator. Note that this alone does not
            make a CUDA run bit-reproducible -- non-deterministic kernels remain
            so unless torch's deterministic algorithms are also enabled.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Select `"cuda"`, `"mps"`, or `"cpu"` when `requested="auto"`.

    Kept as a re-export so `trainer.resolve_device` stays importable; the single
    implementation lives in `mulbio.device`, which every other entry point now
    calls too. It used to live here and have one caller, which is how `mps`
    ended up unreachable from every path but this one.

    Args:
        requested: `"auto"` to probe, or an explicit device string to use as
            given. An explicit device that is unavailable is an error rather
            than a silent fall back to CPU, because a run that quietly drops to
            CPU looks like a very slow GPU run.

    Returns:
        The resolved device.
    """
    return _resolve_device(requested)


def flatten_config(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested JSON config keys for MLflow param logging.

    Args:
        d: The nested config.
        prefix: Prefix for the current level, used by the recursion. Callers
            pass nothing.

    Returns:
        A flat mapping with dotted keys, such as `model.embed_dim` and
        `training.lr`.
    """
    flat: dict[str, Any] = {}
    for k, v in d.items():
        if k in {"split_file", "tier_root", "preprocessed_root"}:
            continue
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(flatten_config(v, prefix=key))
        elif isinstance(v, (list, tuple)):
            flat[key] = ",".join(str(x) for x in v)
        else:
            flat[key] = v
    return flat


def build_model(modality: str, model_cfg: dict[str, Any]) -> torch.nn.Module:
    """Instantiate GenomicJEPA, ImagingJEPA, or EHRJEPA from the `model` JSON section.

    Args:
        modality: Which trunk to build -- `gen`, `im`, `ehr_tab` or `ehr_txt`.
            The two EHR modalities share `EHRJEPA` and differ in what their ids
            mean, not in the class.
        model_cfg: The config's `model` section. Keys it does not recognise are
            ignored here and reported by `warn_misplaced_config_keys`, so a
            misspelled hyperparameter is visible rather than silently inert.

    Returns:
        The constructed trunk, on CPU; moving it to the device is the caller's
        job.

    Raises:
        ValueError: If `modality` names no known trunk.
    """
    embed_dim = int(model_cfg.get("embed_dim", DEFAULT_LATENT_DIM))
    num_heads = int(model_cfg.get("num_heads", 4))
    depth = int(model_cfg.get("depth", 3))

    if modality == "gen":
        return GenomicJEPA(
            embed_dim=embed_dim,
            block_size=int(model_cfg.get("block_size", 64)),
            num_heads=num_heads,
            depth=depth,
            predictor_depth=int(model_cfg.get("predictor_depth", 2)),
            vocab_size=int(model_cfg.get("vocab_size", 65536)),
            ntv3_dim=int(model_cfg.get("ntv3_dim", 64)),
            num_window_set_queries=int(model_cfg.get("num_window_set_queries", 4)),
            num_global_set_tokens=int(model_cfg.get("num_global_set_tokens", 4)),
            decomp_weight=float(model_cfg.get("decomp_weight", 0.5)),
            good_view_weight=float(model_cfg.get("good_view_weight", 0.5)),
        )
    if modality == "im":
        return ImagingJEPA(
            in_channels=int(model_cfg.get("in_channels", 1)),
            patch_size=int(model_cfg.get("patch_size", 8)),
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
        )
    if modality in {"ehr", "ehr_tab", "ehr_txt"}:
        default_vocab = (
            32768 if modality == "ehr_txt" else DEFAULT_EHR_TAB_VOCAB_SIZE
        )
        # Opt-in: absent `model.text_encoder` keeps the from-scratch trunk, so existing
        # ehr_txt checkpoints load unchanged and `transformers` stays out of the path.
        text_name = model_cfg.get("text_encoder")
        text_embedder = None
        if text_name:
            if modality == "ehr_tab":
                raise ValueError(
                    "`model.text_encoder` applies to ehr_txt (token ids), not ehr_tab "
                    "(binned numeric features). Remove it from this config."
                )
            from mulbio.models.text_encoder import PretrainedTextEmbedder

            text_embedder = PretrainedTextEmbedder(
                str(text_name),
                embed_dim=embed_dim,
                trainable=bool(model_cfg.get("text_encoder_trainable", False)),
            )
        return EHRJEPA(
            vocab_size=int(model_cfg.get("vocab_size", default_vocab)),
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            text_embedder=text_embedder,
        )
    raise ValueError(
        f"Unsupported modality '{modality}'. Expected one of: {sorted(VALID_TRAINER_MODALITIES)}."
    )


# ---------------------------------------------------------------------------
# Tier-3 Longitudinal & Legacy DataLoader Builders
# ---------------------------------------------------------------------------


def _cohort_dir_is_populated(cohort: str) -> bool:
    t3_dir = DATA_ROOT / cohort / "3_tensor"
    return t3_dir.is_dir() and any(
        p.is_dir() and not p.name.startswith(".") for p in t3_dir.iterdir()
    )


def _resolve_cohort_alias(cand: str) -> str:
    """Map a declared cohort onto a populated `datasets/<cohort>/3_tensor/`, both ways.

    Configs say `mimic` while the ETL writes `datasets/mimic_iv/`, and vice versa. The
    declared name is returned unchanged when nothing matches, so the eventual error
    names the directory the config actually asked for.
    """
    cand = str(cand).strip()
    if not cand:
        return cand
    aliases = [cand]
    if cand.endswith("_iv"):
        aliases.append(cand[: -len("_iv")])
    else:
        aliases.append(f"{cand}_iv")
    for alias in aliases:
        if _cohort_dir_is_populated(alias):
            return alias
    return cand


def _resolve_tier3_dataset_name(data_cfg: dict[str, Any]) -> str | list[str] | None:
    """Resolve the configured cohort(s) for `datasets/<cohort>/3_tensor/`.

    Accepts a single name, a comma-separated string, or a list under any of
    `data.dataset`, `data.datasets` or `data.tier3_dataset`, and returns a list when
    more than one cohort is configured so multi-cohort pooling reaches the loaders.
    """
    for key in ("dataset", "datasets", "tier3_dataset"):
        raw = data_cfg.get(key)
        if raw is None:
            continue
        if is_auto(raw):
            # Read the cohorts off disk rather than from a list that goes stale as
            # soon as one is tensorized or removed. Raises instead of resolving to
            # nothing, which would train on an empty set and still report a loss.
            resolved_auto = resolve_datasets(
                data_cfg.get("modalities") or [], data_cfg.get("tier_root")
            )
            print(
                f"[DATA] dataset=auto resolved to {len(resolved_auto)} cohort(s) for "
                f"{data_cfg.get('modalities')}: {resolved_auto}"
            )
            return resolved_auto[0] if len(resolved_auto) == 1 else resolved_auto
        try:
            cohorts = [c for c in _tr_parse_dataset_list(raw) if str(c).strip()]
        except (TypeError, ValueError):
            continue
        if not cohorts:
            continue
        resolved = [_resolve_cohort_alias(c) for c in cohorts]
        return resolved[0] if len(resolved) == 1 else resolved
    return None


def build_dataloaders(
    modality: str,
    data_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    logger: logging.Logger,
    distributed: DistributedContext | None = None,
) -> tuple[dict[str, DataLoader[Any]], SubjectSplitAssignment | None]:
    """
    Build `{"train": DataLoader, "val": DataLoader, "test": DataLoader}` from Tier-3
    longitudinal tensors (`LongitudinalSubjectDataset` or `LongitudinalPairDataset`),
    falling back to the legacy `PreprocessedDirectoryDataset`.

    Under `torchrun` each split is given a `DistributedSampler`, without which
    every rank would iterate the whole epoch and the effective batch size would
    be a multiple of what the config says.

    Args:
        modality: Which trunk the loaders feed.
        data_cfg: The `data` config section -- cohorts, tier root, split policy,
            event budget. `dataset: "auto"` discovers every populated cohort.
        model_cfg: The `model` section, read where a loader's shape depends on
            the trunk.
        train_cfg: The `training` section, read for batch size and workers.
        seed: Seed for the split assignment, so the same config reproduces the
            same subject-level splits.
        device: Target device, used to decide pinning.
        logger: Where cohort resolution and split sizes are reported.

    Returns:
        A `(loaders, assignment)` pair. `loaders` maps split name to loader; a
        split with no subjects maps to an empty loader rather than being
        omitted. `assignment` records which subject went to which split, or
        None on the legacy path.
    """
    loader_sub = (
        data_cfg.get("loader", {}) if isinstance(data_cfg.get("loader"), dict) else {}
    )
    batch_size = int(loader_sub.get("batch_size", train_cfg.get("batch_size", 8)))
    num_workers = int(loader_sub.get("num_workers", train_cfg.get("num_workers", 0)))
    pin_memory = bool(loader_sub.get("pin_memory", device.type == "cuda"))
    drop_last_train = bool(loader_sub.get("drop_last_train", False))

    tier3_dataset = _resolve_tier3_dataset_name(data_cfg)
    tier_root = Path(data_cfg["tier_root"]) if data_cfg.get("tier_root") else None

    if tier3_dataset is not None:
        # `isinstance` in the branch itself rather than a precomputed flag, so the
        # single-cohort branch below is statically known to hold a `str`.
        is_pooled = isinstance(tier3_dataset, list)
        if isinstance(tier3_dataset, list):
            # Per-cohort Tier-3 roots are resolved inside build_*_dataset_splits.
            check_root = tier_root
            logger.info(
                "Pooling %d cohorts: %s",
                len(tier3_dataset),
                _tr_format_dataset_label(tier3_dataset),
            )
        else:
            check_root = (
                tier_root
                if tier_root is not None
                else get_tier_dir(tier3_dataset, "3_tensor")
            )
        tier_mods = ["ehr_tab", "ehr_txt"] if modality == "ehr" else [modality]
        if "ehr_tab" in tier_mods:
            # A feature's hashed id depends on the vocabulary size, so tensors
            # built under an older size read under the wrong ids with no error.
            _tab_roots = (
                [get_tier_dir(c, "3_tensor") for c in tier3_dataset]
                if is_pooled
                else [check_root]
            )
            _vocab = verify_ehr_tab_vocab_consistency(
                [r for r in _tab_roots if r is not None]
            )
            if _vocab is not None:
                logger.info("ehr_tab vocabulary: %d", _vocab)
        if "ehr_txt" in tier_mods:
            # Byte ids and wordpiece ids are indistinguishable once tensorized, so
            # check the provenance string each payload carries before training on a
            # silent mixture of the two.
            _txt_roots = (
                [get_tier_dir(c, "3_tensor") for c in tier3_dataset]
                if is_pooled
                else [check_root]
            )
            _roots = [r for r in _txt_roots if r is not None]
            _age_mode = verify_age_prefix_consistency(_roots)
            if _age_mode is not None:
                logger.info("ehr_txt age prefix: %s", "on" if _age_mode else "off")
            _tok_id = verify_text_tokenizer_consistency(_roots)
            if _tok_id:
                logger.info("ehr_txt tokenizer: %s", _tok_id)
            _text_enc = model_cfg.get("text_encoder")
            if _text_enc and _tok_id and str(_text_enc) != _tok_id:
                # A pretrained trunk only makes sense on ids from its own tokenizer.
                raise ValueError(
                    f"`model.text_encoder` is {str(_text_enc)!r} but these ehr_txt tensors "
                    f"were tokenized with {_tok_id!r}. The id spaces differ, so the trunk's "
                    "embeddings would be meaningless. Re-tensorize with "
                    f"`--tokenizer {_text_enc}`, or set `model.text_encoder` to {_tok_id!r}."
                )
        mode = str(data_cfg.get("mode", "subject")).lower()
        index_source = data_cfg.get("index_source", "auto")

        raw_ratios = data_cfg.get("ratios", [0.8, 0.1, 0.1])
        if len(raw_ratios) != 3:
            raise ValueError(
                f"`data.ratios` must have 3 floats [train, val, test], got {raw_ratios!r}"
            )
        ratios = (float(raw_ratios[0]), float(raw_ratios[1]), float(raw_ratios[2]))
        split_file = (
            Path(data_cfg["split_file"]) if data_cfg.get("split_file") else None
        )
        weights_only = bool(data_cfg.get("weights_only", True))
        # Default on: honour a cohort's published split so results stay comparable to
        # baselines evaluated on it. Cohorts publishing no split are unaffected.
        use_official_split = bool(data_cfg.get("use_official_split", True))

        # Each `mode` branch yields a different dataset class behind this one
        # name -- subject, pair, or visit-view -- so it is declared once as the
        # union rather than suppressed at each rebinding.
        splits_ds: dict[str, Any]

        if mode == "subject":
            splits_ds, assignment = build_subject_dataset_splits(
                # `build_*_dataset_splits` is re-bound further down `splits.py` to
                # an `*args` wrapper that accepts a cohort list; mypy only sees the
                # narrow pre-wrapper signature.
                dataset=tier3_dataset,  # type: ignore[arg-type]
                tier_root=check_root,
                index_source=index_source,
                ratios=ratios,
                seed=seed,
                split_file=split_file,
                use_official_split=use_official_split,
                modalities=data_cfg.get("modalities")
                or (
                    [f"im/{data_cfg['body_part']}"]
                    if modality == "im" and data_cfg.get("body_part")
                    else tier_mods
                ),
                min_dynamic_events=int(
                    data_cfg.get("min_dynamic_events", 0 if modality == "gen" else 1)
                ),
                max_events_per_subject=data_cfg.get("max_events_per_subject"),
                weights_only=weights_only,
            )
            if modality == "gen":
                from mulbio.data.genomic_views import (
                    GenomicWindowViewConfig,
                    StochasticGenomicViewCompiler,
                )

                if check_root is None:
                    # Pooled runs resolve Tier-3 roots per cohort, so there is no
                    # single root to read a compiled grammar from. Previously this
                    # fell through to `None / "..."` and died with a TypeError
                    # several frames away from the cause.
                    raise ValueError(
                        "Genomic training across pooled cohorts needs an explicit "
                        "`data.tier_root` pointing at the cohort whose compiled "
                        "grammar should be used; none was configured."
                    )
                grammar_pt = check_root / "gen_grammar_compiled.pt"
                view_cfg = GenomicWindowViewConfig(
                    num_windows=int(data_cfg.get("num_windows", 256)),
                    max_tokens_per_window=int(
                        data_cfg.get("max_tokens_per_window", 16)
                    ),
                    ntv3_dim=int(model_cfg.get("ntv3_dim", 64)),
                    student_p_split=float(data_cfg.get("student_p_split", 0.25)),
                    student_p_ntv3=float(data_cfg.get("student_p_ntv3", 0.15)),
                    teacher_p_split=float(data_cfg.get("teacher_p_split", 0.05)),
                    teacher_p_ntv3=float(data_cfg.get("teacher_p_ntv3", 0.0)),
                )
                for sp_name, sp_ds in splits_ds.items():
                    compiler = StochasticGenomicViewCompiler(
                        grammar_pt_path=grammar_pt,
                        cfg=view_cfg,
                        is_train=(sp_name == "train"),
                    )
                    sp_ds.transform = compiler
                    if grammar_pt.is_file():
                        model_cfg.setdefault(
                            "vocab_size", max(4096, compiler.vocab_size + 16)
                        )
                        model_cfg["ntv3_dim"] = compiler.k_dim
            if modality == "im":
                from mulbio.data.image_augment import Stage1SubjectImageTransform

                im_aug_cfg = _resolve_im_augment_config(model_cfg, data_cfg)
                if im_aug_cfg.enabled and im_aug_cfg.device == "cpu":
                    splits_ds["train"].transform = Stage1SubjectImageTransform(im_aug_cfg)
                    logger.info(
                        "Attached CPU worker image augmentation: preset=%s (max_shift=%d, rot=%.1f deg)",
                        im_aug_cfg.preset,
                        im_aug_cfg.max_shift_voxels,
                        im_aug_cfg.max_rotation_deg,
                    )
            collate_fn = collate_longitudinal_subjects
        elif mode == "pair":
            ctx_mods = tuple(data_cfg.get("context_modalities", tier_mods))
            tgt_mods = tuple(data_cfg.get("target_modalities", tier_mods))
            splits_ds, assignment = build_pair_dataset_splits(
                dataset=tier3_dataset,  # type: ignore[arg-type]
                tier_root=check_root,
                index_source=index_source,
                ratios=ratios,
                seed=seed,
                split_file=split_file,
                use_official_split=use_official_split,
                context_modalities=ctx_mods,
                target_modalities=tgt_mods,
                min_delta_days=float(data_cfg.get("min_delta_days", 0.0)),
                max_delta_days=float(data_cfg.get("max_delta_days", 3650.0)),
                allow_same_event=bool(data_cfg.get("allow_same_event", False)),
                weights_only=weights_only,
            )
            collate_fn = collate_longitudinal_pairs
        elif mode == "view":
            default_win = 7.0 if modality == "im" else 1.0
            visit_win = float(data_cfg.get("visit_window_days", default_win))
            sample_unit = str(data_cfg.get("sample_unit", "visit"))
            subj_splits, assignment = build_subject_dataset_splits(
                dataset=tier3_dataset,  # type: ignore[arg-type]
                tier_root=check_root,
                index_source=index_source,
                ratios=ratios,
                seed=seed,
                split_file=split_file,
                use_official_split=use_official_split,
                modalities=data_cfg.get("modalities")
                or (
                    [f"im/{data_cfg['body_part']}"]
                    if modality == "im" and data_cfg.get("body_part")
                    else tier_mods
                ),
                min_dynamic_events=1,
                max_events_per_subject=None,
                weights_only=weights_only,
            )
            splits_ds = {
                sp_name: VisitViewDataset.from_subject_dataset(
                    sp_ds,
                    visit_window_days=visit_win,
                    sample_unit=sample_unit,  # type: ignore[arg-type]
                    is_train=(sp_name == "train"),
                )
                for sp_name, sp_ds in subj_splits.items()
            }
            tr_v = cast(VisitViewDataset, splits_ds["train"])
            logger.info(
                "Visit-view grouping (window=%.1fd, unit=%s): train good-view fraction q=%.3f (%d/%d visits)",
                visit_win,
                sample_unit,
                tr_v.good_view_fraction,
                tr_v.num_good_view_visits,
                len(tr_v.visit_buckets),
            )
            if modality == "im":
                from mulbio.data.image_augment import Stage1ViewImageTransform

                im_aug_cfg = _resolve_im_augment_config(model_cfg, data_cfg)
                if im_aug_cfg.enabled and im_aug_cfg.device == "cpu":
                    splits_ds["train"].transform = Stage1ViewImageTransform(im_aug_cfg)
                    logger.info(
                        "Attached CPU worker view augmentation: preset=%s (max_shift=%d, rot=%.1f deg)",
                        im_aug_cfg.preset,
                        im_aug_cfg.max_shift_voxels,
                        im_aug_cfg.max_rotation_deg,
                    )
            collate_fn = collate_visit_views
        else:
            raise ValueError(
                f"Unsupported `data.mode` {mode!r}; expected 'subject', 'pair', or 'view'."
            )

        total_items = sum(len(ds) for ds in splits_ds.values())
        if total_items > 0 and len(splits_ds["train"]) > 0:
            backend = getattr(splits_ds["train"], "resolved_index_source", index_source)
            logger.info(
                "Loaded Tier-3 longitudinal dataset='%s' (mode=%s, index=%s) | "
                "train=%d, val=%d, test=%d | strata=%s",
                tier3_dataset,
                mode,
                backend,
                len(splits_ds["train"]),
                len(splits_ds["val"]),
                len(splits_ds["test"]),
                assignment.stratum_counts,
            )
            loaders: dict[str, DataLoader[Any]] = {}
            for split_name, ds in splits_ds.items():
                is_train = split_name == "train"
                n_items = len(ds)
                eff_bs = min(batch_size, n_items) if n_items > 0 else batch_size
                # Under torchrun each rank must see a disjoint slice, or every rank
                # trains on the whole epoch and the effective batch is a lie.
                sampler: DistributedSampler[Any] | None = None
                if (
                    distributed is not None
                    and distributed.enabled
                    and is_train
                    and n_items > 0
                ):
                    sampler = DistributedSampler(
                        ds,
                        num_replicas=distributed.world_size,
                        rank=distributed.rank,
                        shuffle=True,
                        seed=seed,
                        drop_last=False,
                    )
                loaders[split_name] = DataLoader(
                    ds,
                    batch_size=max(1, eff_bs),
                    shuffle=(is_train and n_items > 0 and sampler is None),
                    sampler=sampler,
                    num_workers=num_workers if n_items > 0 else 0,
                    pin_memory=pin_memory,
                    drop_last=(drop_last_train and is_train and n_items > eff_bs),
                    collate_fn=collate_fn,
                )
            return loaders, assignment

        logger.warning(
            "Tier-3 directory %s contained 0 eligible '%s' samples (mode=%s).",
            check_root,
            modality,
            mode,
        )

    # Legacy PreprocessedDirectoryDataset fallback (if configured and populated)
    preprocessed_root = Path(data_cfg.get("preprocessed_root", "datasets/preprocessed"))
    datasets_filter = data_cfg.get("datasets")
    genomic_window_size = int(data_cfg.get("genomic_window_size", 1024))
    ehr_max_events = int(data_cfg.get("ehr_max_events", 128))

    if (
        _HAS_LEGACY_PREPROCESSED
        and PreprocessedDirectoryDataset is not None
        and modality in {"gen", "im", "ehr"}
    ):
        legacy_ds = PreprocessedDirectoryDataset(
            modality=modality,  # type: ignore[arg-type]
            preprocessed_root=preprocessed_root,
            datasets=datasets_filter,
            genomic_window_size=genomic_window_size,
            ehr_max_events=ehr_max_events,
        )
        if len(legacy_ds) > 0:
            logger.info(
                "Loaded %d legacy preprocessed '%s' sample(s) from %s",
                len(legacy_ds),
                modality,
                preprocessed_root,
            )
            train_loader = DataLoader(
                legacy_ds,
                batch_size=min(batch_size, len(legacy_ds)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=(len(legacy_ds) > batch_size),
            )
            return {"train": train_loader}, None

    target_desc = (
        f"datasets/{tier3_dataset}/3_tensor"
        if tier3_dataset
        else str(preprocessed_root)
    )
    raise FileNotFoundError(
        f"No Tier-3 or preprocessed subjects found under '{target_desc}' for modality='{modality}'. "
        "Run `2_preprocess.py` and `3_tensorize.py` first.\n"
        "There is deliberately no synthetic fallback: a trunk trained on fabricated "
        "tensors still converges, still reports a loss, and is written to the same "
        "filename a real one would be, so nothing downstream could tell them apart."
    )


# ---------------------------------------------------------------------------
# Payload Adapters: Tier-3 Collated Tensors -> JEPA `forward_jepa` Inputs
# ---------------------------------------------------------------------------


def _extract_modality_payload(modality: str, batch: dict[str, Any]) -> dict[str, Any]:
    """
    Unwrap packed payloads from `collate_longitudinal_subjects` (`batch["modalities"]`
    or `batch["static"]`), `collate_longitudinal_pairs` (`context_by_modality`), or
    return flat legacy/synthetic dicts unchanged.
    """
    candidates = ("ehr_tab", "ehr_txt") if modality == "ehr" else (modality,)

    if "modalities" in batch and isinstance(batch["modalities"], dict):
        for cand in candidates:
            if cand in batch["modalities"]:
                return batch["modalities"][cand]["data"]
    if "static" in batch and isinstance(batch["static"], dict):
        for cand in candidates:
            if cand in batch["static"]:
                return batch["static"][cand]["data"]
    if "context_by_modality" in batch and isinstance(
        batch["context_by_modality"], dict
    ):
        for cand in candidates:
            if cand in batch["context_by_modality"]:
                return batch["context_by_modality"][cand]["data"]

    return batch


def _resolve_im_augment_config(
    model_cfg: dict[str, Any], data_cfg: dict[str, Any]
) -> Any:
    """Resolve Stage-1 imaging augmentation preset (defaults to CPU DataLoader workers)."""
    from mulbio.data.image_augment import ImageAugmentConfig

    default_preset = "stage1_jepa" if str(data_cfg.get("mode", "")).lower() == "view" else "none"
    preset = str(data_cfg.get("augment_preset", default_preset))
    aug_dev = str(data_cfg.get("augment_device", "cpu"))
    overrides = data_cfg.get("augment_params")
    return ImageAugmentConfig.from_preset(
        preset,
        device=aug_dev,
        patch_size=int(model_cfg.get("patch_size", 16)),
        overrides=overrides if isinstance(overrides, dict) else None,
    )


def _volume_to_patches(
    volume: torch.Tensor,
    patch_size: int,
    in_channels: int,
    max_patches: int | None = None,
) -> torch.Tensor:
    """
    Convert Tier-3 `"volume"` tensors (`[N, C, D, H, W]` for 3D ADNI MRI or
    `[N, C, 1, H, W]` / `[N, C, H, W]` for 2D MIMIC CXR) into `[N, N_patches, C * p^3]`
    patch tokens expected by `ImagingJEPA.forward_jepa`.
    """
    if volume.ndim == 4:
        volume = volume.unsqueeze(2)  # [N, C, H, W] -> [N, C, 1, H, W]
    if volume.ndim != 5:
        raise ValueError(
            f"Expected 4D or 5D imaging volume, got shape={tuple(volume.shape)}"
        )

    n_b, c, d, h, w = volume.shape
    pd = 1 if d < patch_size else patch_size
    ph = min(h, patch_size)
    pw = min(w, patch_size)

    # Trim spatial dimensions cleanly to multiples of (pd, ph, pw)
    d_trim = max(pd, (d // pd) * pd)
    h_trim = max(ph, (h // ph) * ph)
    w_trim = max(pw, (w // pw) * pw)
    vol = volume[:, :in_channels, :d_trim, :h_trim, :w_trim].float()

    patches = (
        vol.unfold(2, pd, pd)
        .unfold(3, ph, ph)
        .unfold(4, pw, pw)
        .contiguous()
        .view(n_b, vol.shape[1], -1, pd * ph * pw)
        .permute(0, 2, 1, 3)
        .reshape(n_b, -1, vol.shape[1] * pd * ph * pw)
    )

    target_patch_dim = in_channels * (patch_size**3)
    if patches.shape[-1] < target_patch_dim:
        # Repeat or zero-pad 2D slice patches (D=1) up to 3D patch_dim (C * p^3)
        repeats = target_patch_dim // patches.shape[-1]
        if repeats > 1 and repeats * patches.shape[-1] == target_patch_dim:
            patches = patches.repeat(1, 1, repeats)
        else:
            patches = F.pad(patches, (0, target_patch_dim - patches.shape[-1]))
    elif patches.shape[-1] > target_patch_dim:
        patches = patches[:, :, :target_patch_dim]

    if max_patches is not None and patches.shape[1] > max_patches:
        stride = max(1, patches.shape[1] // max_patches)
        patches = patches[:, ::stride, :][:, :max_patches, :]

    return patches


def _binned_tab_to_event_sequences(
    values: torch.Tensor,
    obs_mask: torch.Tensor,
    step_days: torch.Tensor | None,
    max_events: int,
    vocab_size: int,
    feature_token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Unpack Tier-3 MIMIC `ehr_tab` binned matrices (`values [N, T, F]`, `obs_mask [N, T, F]`)
    into flat `(code_ids [N, L], values [N, L], timestamps_hours [N, L])` for `EHRJEPA`.
    """
    n_b, t_steps, n_feat = values.shape
    device = values.device

    code_ids = torch.zeros((n_b, max_events), dtype=torch.long, device=device)
    flat_vals = torch.zeros((n_b, max_events), dtype=torch.float32, device=device)
    timestamps = torch.zeros((n_b, max_events), dtype=torch.float32, device=device)

    for b in range(n_b):
        t_idx, f_idx = torch.nonzero(obs_mask[b], as_tuple=True)
        if t_idx.numel() == 0:
            # Ensure at least 1 valid dummy event so attention pooling never divides by 0
            code_ids[b, 0] = 1
            continue
        if t_idx.numel() > max_events:
            # Subsample uniformly across the stay rather than keeping the tail.
            # `torch.nonzero` returns row-major order, so these indices are
            # already ascending in time; taking the last `max_events` discarded
            # everything before the final hours (at ICU charting density that was
            # hours 0-119 of 128, i.e. the trunk saw only the last ~8 hours of a
            # five-day stay). This trunk models trajectories, so coverage of the
            # whole stay matters more than resolution at its end. `linspace` is
            # deterministic, so evaluation stays reproducible.
            sel = (
                torch.linspace(
                    0, t_idx.numel() - 1, max_events, device=device
                )
                .round()
                .long()
                .unique()
            )
            t_idx = t_idx[sel]
            f_idx = f_idx[sel]
        k = t_idx.numel()
        # Use canonical cross-cohort feature_token_ids when present; fallback to f_idx + 1
        if feature_token_ids is not None:
            row_toks = feature_token_ids[b] if feature_token_ids.ndim >= 2 else feature_token_ids
            code_ids[b, :k] = row_toks[f_idx].long().clamp(min=1, max=max(1, vocab_size - 1))
        else:
            code_ids[b, :k] = (f_idx + 1).clamp(min=1, max=max(1, vocab_size - 1))
        flat_vals[b, :k] = values[b, t_idx, f_idx].float()
        if step_days is not None:
            t_days = step_days[b, t_idx].float()
            timestamps[b, :k] = (t_days - t_days[0]) * 24.0
        else:
            timestamps[b, :k] = t_idx.float()

    return code_ids, flat_vals, timestamps


def forward_modality_batch(
    modality: str,
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    mask_ratio: float,
    model_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
) -> Any:
    """Route Tier-3 collated or legacy batches into the matching JEPA `forward_jepa` signature.

    Each trunk takes different arguments -- imaging a volume, EHR three parallel
    event tensors, genomics seven window-set tensors -- so this is where a
    collated batch is unpacked into the call the trunk expects.

    Args:
        modality: Which trunk `model` is, selecting the unpacking.
        model: The trunk, already on `device`.
        batch: One collated batch, either Tier-3 or legacy-preprocessed.
        device: Where to place the batch's tensors.
        mask_ratio: Fraction held out as prediction targets, passed through to
            the trunk's own masking.
        model_cfg: The `model` config section, read for trunk-specific options.
        data_cfg: The `data` config section, read for layout options such as the
            event budget.

    Returns:
        The trunk's `JEPAForwardOutput` for this batch.
    """
    if "view1_by_modality" in batch and "view2_by_modality" in batch:
        candidates = ("ehr_tab", "ehr_txt") if modality == "ehr" else (modality,)
        chosen = next((c for c in candidates if c in batch["view1_by_modality"]), None)
        if chosen is None:
            raise KeyError(f"No view payload found for modality={modality!r}")
        p1 = batch["view1_by_modality"][chosen]["data"]
        p2 = batch["view2_by_modality"][chosen]["data"]
        view_mask = float(data_cfg.get("view_mask_ratio", 0.15))

        if modality == "im":
            ps = int(model_cfg.get("patch_size", 16))
            ch = int(model_cfg.get("in_channels", 1))
            mp = int(data_cfg["max_patches"]) if data_cfg.get("max_patches") else 512
            raw_crop = data_cfg.get("crop_scale", [0.40, 0.90])
            crop_scale = (float(raw_crop[0]), float(raw_crop[1]))
            im_aug_cfg = _resolve_im_augment_config(model_cfg, data_cfg)
            gpu_aug = None
            if model.training and im_aug_cfg.enabled and im_aug_cfg.device == "gpu":
                from mulbio.data.image_augment import ImageAugmentor

                gpu_aug = ImageAugmentor(im_aug_cfg)

            if "patches" in p1 and gpu_aug is None:
                x1 = p1["patches"].to(device, non_blocking=True).float()
            else:
                v1_dev = p1["volume"].to(device, non_blocking=True)
                if gpu_aug is not None:
                    v1_dev = gpu_aug.augment_batch(v1_dev)
                x1 = _volume_to_patches(v1_dev, ps, ch, mp)

            if "patches" in p2 and gpu_aug is None:
                x2 = p2["patches"].to(device, non_blocking=True).float()
            else:
                v2_dev = p2["volume"].to(device, non_blocking=True)
                if gpu_aug is not None:
                    v2_dev = gpu_aug.augment_batch(v2_dev)
                x2 = _volume_to_patches(v2_dev, ps, ch, mp)
            return jepa_call(
                model,
                "forward_views",
                x1,
                x2,
                crop_scale=crop_scale,
                mask_ratio=view_mask,
            )

        if modality in {"ehr", "ehr_tab", "ehr_txt"}:
            vocab_size = int(
                model_cfg.get(
                    "vocab_size",
                    32768 if chosen == "ehr_txt" else DEFAULT_EHR_TAB_VOCAB_SIZE,
                )
            )
            max_events = int(data_cfg.get("ehr_max_events", 256))
            raw_trim = data_cfg.get("trim_scale", [0.50, 1.0])
            trim_scale = (float(raw_trim[0]), float(raw_trim[1]))

            def _prep_ehr(
                pl: dict[str, Any],
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                if "code_ids" in pl:
                    return (
                        pl["code_ids"]
                        .to(device, non_blocking=True)
                        .clamp(0, vocab_size - 1),
                        pl["values"].to(device, non_blocking=True).float(),
                        pl["timestamps"].to(device, non_blocking=True).float(),
                    )
                if "input_ids" in pl:
                    c_ids = (
                        pl["input_ids"]
                        .to(device, non_blocking=True)[:, :max_events]
                        .clamp(0, vocab_size - 1)
                    )
                    attn = pl.get("attention_mask")
                    v_t = (
                        attn.to(device, non_blocking=True)[:, : c_ids.shape[1]].float()
                        if isinstance(attn, torch.Tensor)
                        else (c_ids > 0).float()
                    )
                    pos = (
                        torch.arange(c_ids.shape[1], device=device, dtype=torch.float32)
                        .unsqueeze(0)
                        .expand(c_ids.shape[0], -1)
                    )
                    return c_ids, v_t, pos
                s_days = pl.get("step_days_from_t0")
                s_dev = (
                    s_days.to(device, non_blocking=True)
                    if isinstance(s_days, torch.Tensor)
                    else None
                )
                f_toks = pl.get("feature_token_ids")
                f_toks_dev = (
                    f_toks.to(device, non_blocking=True)
                    if isinstance(f_toks, torch.Tensor)
                    else None
                )
                return _binned_tab_to_event_sequences(
                    pl["values"].to(device, non_blocking=True),
                    pl["obs_mask"].to(device, non_blocking=True),
                    s_dev,
                    max_events=max_events,
                    vocab_size=vocab_size,
                    feature_token_ids=f_toks_dev,
                )

            c1, v1, t1 = _prep_ehr(p1)
            c2, v2, t2 = _prep_ehr(p2)
            return jepa_call(
                model,
                "forward_views",
                c1,
                v1,
                t1,
                c2,
                v2,
                t2,
                trim_scale=trim_scale,
                mask_ratio=view_mask,
            )
    payload = _extract_modality_payload(modality, batch)

    if modality == "gen":
        if "student_token_ids" in payload:
            return jepa_call(
                model,
                "forward_window_jepa",
                window_coords=payload["window_coords"].to(device, non_blocking=True),
                window_valid_mask=payload["window_valid_mask"].to(
                    device, non_blocking=True
                ),
                student_token_ids=payload["student_token_ids"].to(
                    device, non_blocking=True
                ),
                student_dosages=payload["student_dosages"].to(
                    device, non_blocking=True
                ),
                student_ntv3_deltas=payload["student_ntv3_deltas"].to(
                    device, non_blocking=True
                ),
                student_is_ntv3_only=payload["student_is_ntv3_only"].to(
                    device, non_blocking=True
                ),
                student_token_mask=payload["student_token_mask"].to(
                    device, non_blocking=True
                ),
                teacher_token_ids=payload["teacher_token_ids"].to(
                    device, non_blocking=True
                ),
                teacher_dosages=payload["teacher_dosages"].to(
                    device, non_blocking=True
                ),
                teacher_ntv3_deltas=payload["teacher_ntv3_deltas"].to(
                    device, non_blocking=True
                ),
                teacher_is_ntv3_only=payload["teacher_is_ntv3_only"].to(
                    device, non_blocking=True
                ),
                teacher_token_mask=payload["teacher_token_mask"].to(
                    device, non_blocking=True
                ),
                mask_ratio=mask_ratio,
            )
        pos = payload["positions"].to(device, non_blocking=True)
        dos = payload["dosages"].to(device, non_blocking=True).float()
        return jepa_call(model, "forward_jepa", pos, dos, mask_ratio=mask_ratio)
    if modality == "im":
        if "patches" in payload:
            patches = payload["patches"].to(device, non_blocking=True).float()
        elif "volume" in payload:
            vol = payload["volume"].to(device, non_blocking=True)
            im_aug_cfg = _resolve_im_augment_config(model_cfg, data_cfg)
            if model.training and im_aug_cfg.enabled and im_aug_cfg.device == "gpu":
                from mulbio.data.image_augment import ImageAugmentor

                vol = ImageAugmentor(im_aug_cfg).augment_batch(vol)
            patches = _volume_to_patches(
                vol,
                patch_size=int(model_cfg.get("patch_size", 16)),
                in_channels=int(model_cfg.get("in_channels", 1)),
                max_patches=(
                    int(data_cfg["max_patches"]) if data_cfg.get("max_patches") else 512
                ),
            )
        else:
            raise KeyError(
                f"Imaging payload missing 'volume' or 'patches'; keys={list(payload.keys())}"
            )
        return jepa_call(model, "forward_jepa", patches, mask_ratio=mask_ratio)

    # EHR modalities: ehr_txt, ehr_tab, or legacy ehr
    vocab_size = int(
        model_cfg.get(
            "vocab_size", 32768 if modality == "ehr_txt" else DEFAULT_EHR_TAB_VOCAB_SIZE
        )
    )
    max_events = int(data_cfg.get("ehr_max_events", 256))

    if "code_ids" in payload:
        codes = (
            payload["code_ids"].to(device, non_blocking=True).clamp(0, vocab_size - 1)
        )
        vals = payload["values"].to(device, non_blocking=True).float()
        times = payload["timestamps"].to(device, non_blocking=True).float()
    elif "input_ids" in payload:
        codes = (
            payload["input_ids"]
            .to(device, non_blocking=True)[:, :max_events]
            .clamp(0, vocab_size - 1)
        )
        attn = payload.get("attention_mask")
        vals = (
            attn.to(device, non_blocking=True)[:, : codes.shape[1]].float()
            if isinstance(attn, torch.Tensor)
            else (codes > 0).float()
        )
        seq_pos = torch.arange(codes.shape[1], device=device, dtype=torch.float32)
        times = seq_pos.unsqueeze(0).expand(codes.shape[0], -1)
    elif "values" in payload and "obs_mask" in payload:
        v_mat = payload["values"].to(device, non_blocking=True)
        m_mat = payload["obs_mask"].to(device, non_blocking=True)
        s_days = payload.get("step_days_from_t0")
        s_days_dev = (
            s_days.to(device, non_blocking=True)
            if isinstance(s_days, torch.Tensor)
            else None
        )
        f_toks = payload.get("feature_token_ids")
        f_toks_dev = (
            f_toks.to(device, non_blocking=True)
            if isinstance(f_toks, torch.Tensor)
            else None
        )
        codes, vals, times = _binned_tab_to_event_sequences(
            v_mat,
            m_mat,
            s_days_dev,
            max_events=max_events,
            vocab_size=vocab_size,
            feature_token_ids=f_toks_dev,
        )
    else:
        raise KeyError(
            f"Unsupported EHR payload keys={list(payload.keys())}; expected "
            "('input_ids'), ('values', 'obs_mask'), or ('code_ids', 'values', 'timestamps')."
        )

    # `_MISPLACED_CONFIG_KEYS` documents data.forecast_horizon_ratio as this value's
    # canonical home, but nothing read it: the EHR forecast horizon was always
    # training.mask_ratio. Three shipped configs set it believing otherwise, and the
    # bug stayed invisible only because they set both to the same number. Falls back
    # to mask_ratio when unset, so behaviour is unchanged for configs that omit it.
    horizon = float(data_cfg.get("forecast_horizon_ratio", mask_ratio))
    return jepa_call(
        model, "forward_jepa", codes, vals, times, forecast_horizon_ratio=horizon
    )


@torch.no_grad()
def evaluate_loader(
    modality: str,
    model: torch.nn.Module,
    val_loader: DataLoader[Any] | None,
    device: torch.device,
    mask_ratio: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    model_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
) -> float | None:
    """Compute mean JEPA validation loss on held-out subjects when `val_loader` is non-empty.

    Args:
        modality: Which trunk `model` is.
        model: The trunk. Left in whatever mode it arrives in apart from the
            no-grad context, so callers that need eval-mode behaviour should set
            it before calling.
        val_loader: The validation loader, or None when the split is empty.
        device: Where to place batches.
        mask_ratio: Masking fraction, which should match training or the
            reported loss is not comparable across epochs.
        use_amp: Whether to run under autocast.
        amp_dtype: The autocast dtype when `use_amp` is set.

    Returns:
        Mean loss over the loader, or None when there is nothing to evaluate --
        distinguishable from a genuine loss of 0.0.
    """
    if val_loader is None or len(val_loader.dataset) == 0:  # type: ignore[arg-type]
        return None

    model.eval()
    loss_sum = 0.0
    n_batches = 0
    for batch in val_loader:
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if use_amp
            else nullcontext()
        )
        with amp_ctx:
            try:
                out = forward_modality_batch(
                    modality, model, batch, device, mask_ratio, model_cfg, data_cfg
                )
            except KeyError:
                continue
        loss_sum += float(out.loss.detach().cpu().item())
        n_batches += 1

    return (loss_sum / n_batches) if n_batches > 0 else None


# Keys that an earlier config schema placed elsewhere. The trainer does not read them,
# so a config using them is silently running on defaults; warn loudly rather than drift.
_MISPLACED_CONFIG_KEYS: tuple[tuple[str, str, str], ...] = (
    ("<root>", "modality", "model.modality"),
    ("<root>", "output_dir", "training.output_dir"),
    ("<root>", "mlflow_experiment", "mlflow.experiment / experiment_name"),
    ("model", "mask_ratio", "training.mask_ratio"),
    ("model", "ema_decay", "training.ema_momentum"),
    ("model", "forecast_horizon_ratio", "data.forecast_horizon_ratio"),
)


def warn_misplaced_config_keys(
    cfg: dict[str, Any], config_path: Path, logger: logging.Logger
) -> list[str]:
    """Log every config key the trainer will ignore.

    A key in the wrong section is inert but looks set, which is how a run silently
    trains with a default the config appears to override.

    Args:
        cfg: The parsed config.
        config_path: Path the config came from, named in the warnings.
        logger: Where to write them.

    Returns:
        The warnings raised, so a caller can fail on them rather than only
        logging.
    """
    raised: list[str] = []
    for section, key, canonical in _MISPLACED_CONFIG_KEYS:
        holder = cfg if section == "<root>" else cfg.get(section)
        if isinstance(holder, dict) and key in holder:
            where = key if section == "<root>" else f"{section}.{key}"
            msg = (
                f"'{config_path.name}' sets `{where}`, which {config_path.stem} does not read. "
                f"Move it to `{canonical}` or it will silently use the default."
            )
            logger.warning(msg)
            raised.append(where)
    return raised


def train_from_config(config_path: Path) -> Path:
    """Run a full MulBio JEPA training job defined by `config_path`.

    The whole job: resolve cohorts, verify that the Tier-3 tensors were built
    consistently, build the trunk and loaders, train, evaluate, and write a
    provenance-stamped checkpoint. This is what `mulbio-train` calls.

    Args:
        config_path: Path to the JSON config. Its stem names the MLflow
            experiment, so `configs/adni_im.json` logs to `adni_im`.

    Returns:
        Path to the final checkpoint.

    Raises:
        ValueError: If the config is invalid, if a cohort's tensors disagree on
            tokenizer, age prefix or tabular vocabulary size, or if pooled
            genomic training is requested without an explicit `data.tier_root`.
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    # Before anything else: a key the trainer will never read is silently dropped
    # otherwise, and the run proceeds on defaults while the file reads as a full spec.
    validate_trainer_config(cfg, source=str(config_path))
    experiment_name = str(cfg.get("experiment_name") or config_path.stem)

    model_cfg: dict[str, Any] = cfg.get("model", {})
    data_cfg: dict[str, Any] = cfg.get("data", {})
    train_cfg: dict[str, Any] = cfg.get("training", cfg.get("optim", {}))
    mlflow_cfg: dict[str, Any] = cfg.get("mlflow", {})

    modality = str(
        model_cfg.get("modality") or (data_cfg.get("modalities") or ["gen"])[0]
    )
    if modality not in VALID_TRAINER_MODALITIES:
        raise ValueError(
            f"Invalid modality {modality!r}; expected one of {sorted(VALID_TRAINER_MODALITIES)}."
        )

    output_dir = Path(train_cfg.get("output_dir", f"checkpoints/{config_path.stem}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(output_dir / "train.log")
    logger.info("Loaded config '%s' -> experiment='%s'", config_path, experiment_name)
    warn_misplaced_config_keys(cfg, config_path, logger)

    seed = int(train_cfg.get("seed", cfg.get("seed", 42)))
    seed_everything(seed)
    device = resolve_device(str(train_cfg.get("device", "auto")))
    dist_ctx, dist_device = init_distributed(requested_device=device)
    if dist_device is not None:
        device = dist_device
    configure_backend(
        device, matmul_precision=str(train_cfg.get("matmul_precision", "high"))
    )
    logger.info("Using device: %s | Modality: %s", describe_device(device), modality)
    if dist_ctx.enabled:
        logger.info(
            "Distributed: rank %d of %d (%s backend)",
            dist_ctx.rank,
            dist_ctx.world_size,
            dist_ctx.backend,
        )

    loaders, split_assignment = build_dataloaders(
        modality=modality,
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        seed=seed,
        device=device,
        logger=logger,
        distributed=dist_ctx,
    )
    train_loader = loaders["train"]
    val_loader = loaders.get("val")

    # The trainer has no synthetic path any more, so anything it saves came from Tier-3
    # tensors. Recording which lets a loader tell a trained trunk from an ablation one
    # without inspecting the weights, which cannot distinguish them.
    _ckpt_cohort = _resolve_tier3_dataset_name(data_cfg)
    ckpt_provenance = make_provenance(
        "tier3_real",
        cohorts=(
            {str(_ckpt_cohort): len(cast(Sized, train_loader.dataset))}
            if _ckpt_cohort
            else None
        ),
        n_subjects=len(cast(Sized, train_loader.dataset)),
        detail=f"modality={modality}",
    )

    if split_assignment is not None and dist_ctx.is_main:
        split_snapshot = output_dir / f"splits_seed{seed}.json"
        split_assignment.save_json(split_snapshot)

    model = build_model(modality, model_cfg).to(device)
    model = maybe_compile(
        model, enabled=bool(train_cfg.get("compile", False)), device=device
    )
    # `step_ema` and every checkpoint must reach the bare trunk; `train_model` is what
    # the forward pass goes through, which is where DDP installs its gradient hooks.
    train_model: torch.nn.Module = model
    if dist_ctx.enabled:
        train_model = DistributedDataParallel(
            JEPADispatch(model),
            device_ids=[dist_ctx.local_rank] if device.type == "cuda" else None,
            find_unused_parameters=bool(
                train_cfg.get("ddp_find_unused_parameters", True)
            ),
        )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable_params)
    logger.info(
        "Initialized %s (%s trainable parameters)",
        model.__class__.__name__,
        f"{num_trainable:,}",
    )

    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    epochs = int(train_cfg.get("epochs", 5))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    base_ema = float(train_cfg.get("ema_momentum", model_cfg.get("jepa_ema", 0.996)))
    mask_ratio = float(train_cfg.get("mask_ratio", 0.25))
    log_every = max(1, int(train_cfg.get("log_every_steps", 5)))
    save_every = max(1, int(train_cfg.get("save_every_epochs", 1)))

    use_amp = bool(train_cfg.get("amp", True)) and (device.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    # GradScaler is only required for fp16; bf16 does not use loss scaling
    use_scaler = use_amp and (amp_dtype == torch.float16)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=lr * 0.05
    )
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_scaler)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_scaler)
    )

    mlflow_enabled = bool(mlflow_cfg.get("enabled", True))
    use_mlflow = False
    if mlflow_enabled:
        if _HAS_MLFLOW:
            tracking_uri = mlflow_cfg.get("tracking_uri")
            if tracking_uri:
                mlflow.set_tracking_uri(str(tracking_uri))
            mlflow.set_experiment(experiment_name)
            use_mlflow = True
            logger.info(
                "MLflow logging ENABLED -> experiment='%s' (uri=%s)",
                experiment_name,
                mlflow.get_tracking_uri(),
            )
        else:
            logger.warning(
                "MLflow is enabled in '%s', but `mlflow` is not installed. "
                "Continuing with local console/file logging (`pip install mlflow` to enable).",
                config_path.name,
            )
    else:
        logger.info("MLflow logging disabled via config (`mlflow.enabled = false`).")

    run_name = (
        mlflow_cfg.get("run_name")
        or cfg.get("run_name")
        or f"{modality}-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    use_mlflow = use_mlflow and dist_ctx.is_main
    run_ctx = mlflow.start_run(run_name=run_name) if use_mlflow else nullcontext()

    global_step = 0
    best_loss = math.inf
    final_ckpt_stem = output_dir / "model_final"

    with run_ctx:
        if use_mlflow:
            mlflow.log_params(flatten_config(cfg))
            mlflow.log_param("model_arch", model.__class__.__name__)
            mlflow.log_param("modalities", modality)
            mlflow.log_param("num_trainable_params", num_trainable)
            mlflow.log_param("resolved_device", str(device))
            mlflow.log_param("train_size", len(train_loader.dataset))  # type: ignore[arg-type]
            if val_loader is not None:
                mlflow.log_param("val_size", len(val_loader.dataset))  # type: ignore[arg-type]
            mlflow.log_artifact(str(config_path))

        for epoch in range(1, epochs + 1):
            sampler = getattr(train_loader, "sampler", None)
            if isinstance(sampler, DistributedSampler):
                sampler.set_epoch(epoch)
            model.train()
            epoch_loss_sum = 0.0
            epoch_batches = 0
            t0 = time.time()

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)

                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=amp_dtype)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    out = forward_modality_batch(
                        modality,
                        train_model,
                        batch,
                        device=device,
                        mask_ratio=mask_ratio,
                        model_cfg=model_cfg,
                        data_cfg=data_cfg,
                    )
                    loss = out.loss

                global_step += 1
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        trainable_params, max_norm=grad_clip
                    ).item()
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                ema_m = cosine_ema_momentum(
                    global_step, total_steps, base_momentum=base_ema
                )
                model.step_ema(momentum=ema_m)  # type: ignore[operator]

                loss_val = float(loss.detach().cpu().item())
                emb = out.pooled_embedding.detach()
                emb_std = (
                    float(emb.std(dim=0).mean().cpu().item())
                    if emb.shape[0] > 1
                    else 0.0
                )
                cur_lr = float(scheduler.get_last_lr()[0])

                epoch_loss_sum += loss_val
                epoch_batches += 1

                if global_step % log_every == 0 or global_step == 1:
                    logger.info(
                        "Epoch %d/%d | Step %d/%d | loss=%.5f | emb_std=%.4f | ema=%.5f | lr=%.2e",
                        epoch,
                        epochs,
                        global_step,
                        total_steps,
                        loss_val,
                        emb_std,
                        ema_m,
                        cur_lr,
                    )
                    if use_mlflow:
                        mlflow.log_metrics(
                            {
                                "train_loss": loss_val,
                                "embedding_std": emb_std,
                                "grad_norm": grad_norm,
                                "ema_momentum": ema_m,
                                "lr": cur_lr,
                            },
                            step=global_step,
                        )

            mean_epoch_loss = epoch_loss_sum / max(1, epoch_batches)
            val_loss = evaluate_loader(
                modality=modality,
                model=model,
                val_loader=val_loader,
                device=device,
                mask_ratio=mask_ratio,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                model_cfg=model_cfg,
                data_cfg=data_cfg,
            )
            elapsed = time.time() - t0

            if val_loss is not None:
                logger.info(
                    "==> Epoch %d/%d complete in %.1fs | train_loss=%.5f | val_loss=%.5f",
                    epoch,
                    epochs,
                    elapsed,
                    mean_epoch_loss,
                    val_loss,
                )
            else:
                logger.info(
                    "==> Epoch %d/%d complete in %.1fs | mean_loss=%.5f",
                    epoch,
                    epochs,
                    elapsed,
                    mean_epoch_loss,
                )

            if use_mlflow:
                epoch_metrics: dict[str, float] = {
                    "epoch_loss": mean_epoch_loss,
                    "epoch_seconds": elapsed,
                }
                if val_loss is not None:
                    epoch_metrics["val_loss"] = val_loss
                mlflow.log_metrics(epoch_metrics, step=epoch)

            tracked_loss = val_loss if val_loss is not None else mean_epoch_loss
            if tracked_loss < best_loss:
                best_loss = tracked_loss
                if dist_ctx.is_main:
                    save_checkpoint(
                        unwrap(model), output_dir / "model_best", ckpt_provenance
                    )

            if epoch % save_every == 0 or epoch == epochs:
                if dist_ctx.is_main:
                    save_checkpoint(
                        unwrap(model),
                        output_dir / f"model_epoch_{epoch:03d}",
                        ckpt_provenance,
                    )

        final_ckpt = (
            save_checkpoint(unwrap(model), final_ckpt_stem, ckpt_provenance)
            if dist_ctx.is_main
            else final_ckpt_stem.with_suffix(
                ".safetensors" if _HAS_SAFETENSORS else ".pt"
            )
        )
        # Stage 2 and 3 discover heads by `jepa_<head>` name, so publish the final weights
        # under that convention as well; without it nothing trainer.py produces is visible
        # to `submit_job.py --stage2-only`.
        head_name = "ehr_tab" if modality == "ehr" else modality
        if dist_ctx.is_main:
            head_ckpt = save_checkpoint(
                unwrap(model), output_dir / f"jepa_{head_name}", ckpt_provenance
            )
            logger.info("Stage-2 discoverable head checkpoint: %s", head_ckpt)
            resolved_cfg_out = output_dir / "config_resolved.json"
            resolved_cfg_out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        if use_mlflow and bool(mlflow_cfg.get("log_checkpoints", False)):
            mlflow.log_artifact(str(final_ckpt))

        logger.info(
            "Training finished! Best loss=%.5f | Final weights: %s",
            best_loss,
            final_ckpt,
        )

    shutdown_distributed(dist_ctx)
    return final_ckpt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line for `mulbio-train`.

    Args:
        argv: Arguments to parse. None reads `sys.argv`.

    Returns:
        The parsed namespace, carrying `config_file`.
    """
    parser = argparse.ArgumentParser(
        prog="trainer.py",
        description="Train a MulBio JEPA model from a JSON config file with optional MLflow tracking.",
    )
    parser.add_argument(
        "config_file",
        type=Path,
        help="Path to JSON configuration file (e.g., example1.json -> logs MLflow experiment 'example1').",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Console entry point for `mulbio-train`.

    Args:
        argv: Command-line arguments. None reads `sys.argv`, which is what the
            installed console script does.
    """
    args = parse_args(argv)
    train_from_config(args.config_file)


if __name__ == "__main__":
    main()
