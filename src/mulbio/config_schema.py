"""Reject config keys the trainer will never read, instead of ignoring them silently.

Training configs are plain dicts read with `.get()`, so a key that is misspelled, or
that names a feature which does not exist, is not an error: it is simply never read.
The run proceeds with defaults while the file on disk reads like a complete
specification, and the difference only shows up as a result nobody can explain.

Real examples from configs drafted against this repo: `vicreg_var_weight` where the
parameter is `var_weight`, and `infonce_weight` / `site_adversarial_weight` for terms
that were never implemented. All three would have been dropped without a word.

The key sets below were extracted from `mulbio.training.trainer` by walking its AST for
`<section>_cfg.get("...")` and `<section>_cfg["..."]`, then adding the aliases that
are reached through a loop variable and so cannot be found that way
(`dataset` / `tier3_dataset`). `tests/test_config_schema.py` re-runs that extraction
and fails if the code reads a key this file does not list, so the schema cannot
quietly fall behind.

Only configs consumed by `mulbio.training.trainer` are validated. Stage-2 and stage-3 configs have
a different shape and different readers; validating them against this schema would
invent errors rather than catch them.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "SECTION_KEYS",
    "TOP_LEVEL_KEYS",
    "ConfigKeyError",
    "unknown_keys",
    "validate_trainer_config",
]

TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {"experiment_name", "model", "data", "training", "optim", "mlflow"}
)

SECTION_KEYS: dict[str, frozenset[str]] = {
    "model": frozenset(
        {
            "block_size",
            "decomp_weight",
            "depth",
            "embed_dim",
            "good_view_weight",
            "in_channels",
            "jepa_ema",
            "modality",
            "ntv3_dim",
            "num_global_set_tokens",
            "num_heads",
            "num_window_set_queries",
            "patch_size",
            "predictor_depth",
            "text_encoder",
            "text_encoder_trainable",
            "vocab_size",
        }
    ),
    "data": frozenset(
        {
            "allow_same_event",
            "augment_device",
            "augment_params",
            "augment_preset",
            "body_part",
            "context_modalities",
            "crop_scale",
            # `dataset` and `tier3_dataset` are read through a loop variable at
            # mulbio/training/trainer.py:315, so an AST scan for literal keys cannot see them.
            "dataset",
            "datasets",
            "tier3_dataset",
            "ehr_max_events",
            "forecast_horizon_ratio",
            "genomic_window_size",
            "grid_size",
            "index_source",
            "loader",
            "max_delta_days",
            "max_events_per_subject",
            "max_patches",
            "max_tokens_per_window",
            "min_delta_days",
            "min_dynamic_events",
            "modalities",
            "mode",
            "num_windows",
            "preprocessed_root",
            "ratios",
            "sample_unit",
            "split_file",
            "student_p_ntv3",
            "student_p_split",
            "synthetic_num_samples",
            "target_modalities",
            "teacher_p_ntv3",
            "teacher_p_split",
            "tier_root",
            "trim_scale",
            "use_official_split",
            "view_mask_ratio",
            "visit_window_days",
            "weights_only",
        }
    ),
    "training": frozenset(
        {
            "amp",
            "batch_size",
            "compile",
            "ddp_find_unused_parameters",
            "device",
            "ema_momentum",
            "epochs",
            "grad_clip_norm",
            "log_every_steps",
            "lr",
            "mask_ratio",
            "matmul_precision",
            "num_workers",
            "output_dir",
            "save_every_epochs",
            "seed",
            "weight_decay",
        }
    ),
    "mlflow": frozenset({"enabled", "log_checkpoints", "run_name", "tracking_uri"}),
}
#: `optim` is accepted as an alias for `training` by `train_from_config`.
SECTION_KEYS["optim"] = SECTION_KEYS["training"]


class ConfigKeyError(ValueError):
    """A config names keys the trainer does not read."""


def _is_documentation(key: str) -> bool:
    """Keys beginning with `_` are notes for humans and are never read."""
    return key.startswith("_")


def _suggest(key: str, known: Iterable[str]) -> str:
    close = difflib.get_close_matches(key, sorted(known), n=2, cutoff=0.6)
    if not close:
        return ""
    if len(close) == 1:
        return f" (did you mean {close[0]!r}?)"
    return f" (did you mean {close[0]!r} or {close[1]!r}?)"


def unknown_keys(cfg: Mapping[str, Any]) -> list[str]:
    """Human-readable complaints about keys the trainer will not read. Empty is good."""
    problems: list[str] = []
    for key in sorted(cfg):
        if _is_documentation(key):
            continue
        if key not in TOP_LEVEL_KEYS:
            problems.append(
                f"top level: unknown key {key!r}{_suggest(key, TOP_LEVEL_KEYS)}"
            )
    for section, known in SECTION_KEYS.items():
        body = cfg.get(section)
        if not isinstance(body, Mapping):
            continue
        for key in sorted(body):
            if _is_documentation(key) or key in known:
                continue
            problems.append(f"{section}.{key}: unknown key{_suggest(key, known)}")
    return problems


def validate_trainer_config(cfg: Mapping[str, Any], source: str | None = None) -> None:
    """Raise `ConfigKeyError` if `cfg` names anything the trainer will not read.

    Raising rather than warning is the point: a warning in a training log is read
    after the run, which is exactly too late for a key that silently did nothing.
    """
    problems = unknown_keys(cfg)
    if not problems:
        return
    where = f" in {source}" if source else ""
    raise ConfigKeyError(
        f"{len(problems)} unreadable config key(s){where}. The trainer reads config "
        "sections with .get(), so these would be ignored in silence and the run would "
        "use defaults:\n  - "
        + "\n  - ".join(problems)
        + "\nPrefix a key with '_' to keep it as a note."
    )
