"""A config key the trainer never reads must be an error, not a silent default.

Training configs are plain dicts read with `.get()`, so a misspelled key, or one
naming a feature that does not exist, is simply never read: the run proceeds on
defaults while the file reads like a complete specification. Real examples drafted
against this repo include `vicreg_var_weight` (the parameter is `var_weight`) and
`infonce_weight` (never implemented).
"""

from __future__ import annotations

import ast
import json
import pathlib

import pytest

from mulbio.config_schema import (
    SECTION_KEYS,
    TOP_LEVEL_KEYS,
    ConfigKeyError,
    unknown_keys,
    validate_trainer_config,
)

GOOD = {
    "experiment_name": "x",
    "model": {"modality": "gen", "embed_dim": 256},
    "data": {"dataset": "adni", "modalities": ["gen"], "use_official_split": True},
    "training": {"lr": 3e-4, "epochs": 30},
    "mlflow": {"enabled": True},
}


def test_a_valid_config_passes() -> None:
    validate_trainer_config(GOOD)
    assert unknown_keys(GOOD) == []


def test_an_unknown_section_key_is_rejected() -> None:
    cfg = {**GOOD, "training": {**GOOD["training"], "vicreg_var_weight": 1.0}}
    with pytest.raises(ConfigKeyError, match="vicreg_var_weight"):
        validate_trainer_config(cfg)


def test_a_near_miss_gets_a_suggestion() -> None:
    cfg = {**GOOD, "training": {**GOOD["training"], "batch_sizes": 8}}
    with pytest.raises(ConfigKeyError, match="did you mean 'batch_size'"):
        validate_trainer_config(cfg)


def test_an_unknown_top_level_key_is_rejected() -> None:
    with pytest.raises(ConfigKeyError, match="top level"):
        validate_trainer_config({**GOOD, "fusion_objective": {"recon_weight": 1.0}})


def test_underscore_keys_are_kept_as_notes() -> None:
    cfg = {
        **GOOD,
        "_comment": "why this exists",
        "data": {**GOOD["data"], "_note": "pooled on purpose"},
    }
    validate_trainer_config(cfg)


def test_optim_is_accepted_as_an_alias_for_training() -> None:
    cfg = {k: v for k, v in GOOD.items() if k != "training"}
    cfg["optim"] = {"lr": 1e-3}
    validate_trainer_config(cfg)


def test_every_problem_is_reported_not_just_the_first() -> None:
    cfg = {
        **GOOD,
        "model": {**GOOD["model"], "infonce_weight": 1.0},
        "training": {**GOOD["training"], "site_adversarial_weight": 0.1},
    }
    problems = unknown_keys(cfg)
    assert len(problems) == 2, f"reported {problems}"


# ------------------------------------------------------------------ anti-drift


def _keys_read_by_trainer() -> dict[str, set[str]]:
    """Literal `<section>_cfg.get("k")` / `<section>_cfg["k"]` reads in trainer.py."""
    # Resolved from this file, not the working directory.
    trainer_py = pathlib.Path(__file__).resolve().parents[1] / "src" / "mulbio" / "training" / "trainer.py"
    tree = ast.parse(trainer_py.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        name = key = None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            name, key = node.func.value.id, node.args[0].value
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            name, key = node.value.id, node.slice.value
        if name and name.endswith("_cfg") and key:
            out.setdefault(name[: -len("_cfg")], set()).add(key)
    return out


def test_the_schema_has_not_fallen_behind_the_trainer() -> None:
    """If the trainer learns to read a key, the schema must learn it too.

    Without this the schema silently becomes a deny-list for new features: someone
    adds `training.warmup_steps`, and every config using it is rejected as unknown.
    """
    for section, read in _keys_read_by_trainer().items():
        known = SECTION_KEYS.get(section)
        if known is None:
            continue
        missing = sorted(read - set(known))
        assert not missing, (
            f"trainer.py reads {section} key(s) {missing} that config_schema does not "
            f"list, so a config using them would be rejected. Add them to SECTION_KEYS."
        )


def test_the_repos_own_configs_validate() -> None:
    """An over-narrow schema would reject configs that are known to be good."""
    for path in sorted(pathlib.Path("configs").glob("*.json")):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or "model" not in cfg:
            continue  # not a trainer config
        problems = unknown_keys(cfg)
        assert not problems, f"{path.name} would be rejected: {problems}"


def test_top_level_keys_cover_every_validated_section() -> None:
    assert set(SECTION_KEYS) <= TOP_LEVEL_KEYS
