"""Every key in a shipped config must be one something actually reads.

The failure this guards is not a crash. A config naming a knob no code reads runs
perfectly, reports a loss, and silently uses the default -- which is how
`data.forecast_horizon_ratio` sat unread through three configs, and how the stage-2
pipeline config came to declare six fusion weights and a set of head checkpoints that
nothing loaded. A test is the only thing that notices.

Deliberately dependency-free: these assertions are made against the source text and
the AST, never by importing the training stack. An earlier version of a sibling test
exec'd a script whose `torch` import sat behind an optional `matplotlib` guard, so it
passed locally and failed in CI, which installs neither.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
PIPELINE_DIR = CONFIG_DIR / "pipeline"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_note(key: str) -> bool:
    """`_`-prefixed keys are notes for humans, as in the trainer configs."""
    return key.startswith("_")


def _argparse_dests(script: Path, function: str) -> set[str]:
    """Destinations `function` declares, read from the AST of `script`.

    Taken from the parser rather than a hand-kept list so this cannot drift from the
    flags themselves.
    """
    tree = ast.parse(script.read_text(encoding="utf-8"))
    fn = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == function
        ),
        None,
    )
    assert fn is not None, f"{function} not found in {script.name}"
    dests: set[str] = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if arg.value.startswith("--"):
                    dests.add(arg.value[2:].replace("-", "_"))
    return dests


# --------------------------------------------------------------------------- stage 1


def _stage1_configs() -> list[Path]:
    return sorted(p for p in CONFIG_DIR.glob("*.json"))


@pytest.mark.parametrize("path", _stage1_configs(), ids=lambda p: p.name)
def test_stage1_config_keys_are_read(path: Path) -> None:
    """Every stage-1 config passes the trainer's own key validation."""
    from mulbio.config_schema import validate_trainer_config

    validate_trainer_config(_load(path), str(path.relative_to(REPO_ROOT)))


def test_the_four_modality_configs_exist_and_use_discovery() -> None:
    """One stage-1 config per modality, each covering every cohort holding it."""
    expected = {
        "stage1_im_brain_auto.json": "im/brain",
        "stage1_gen_auto.json": "gen",
        "stage1_ehr_tab_auto.json": "ehr_tab",
        "stage1_ehr_txt_auto.json": "ehr_txt",
    }
    for name, modality in expected.items():
        path = CONFIG_DIR / name
        assert path.is_file(), f"missing stage-1 config {name}"
        data = _load(path)["data"]
        assert data["dataset"] == "auto", f"{name} should discover cohorts, not name them"
        assert data["modalities"] == [modality], f"{name} should request exactly {modality}"


def test_stage1_modality_configs_do_not_pin_tier_root() -> None:
    """`tier_root` overrides per-cohort resolution, so it silently defeats pooling."""
    for name in ("stage1_gen_auto.json", "stage1_ehr_tab_auto.json", "stage1_ehr_txt_auto.json"):
        data = _load(CONFIG_DIR / name)["data"]
        assert "tier_root" not in data, (
            f"{name} sets data.tier_root, which pins every cohort to one directory and "
            "discards the rest of what discovery found"
        )


# --------------------------------------------------------------------------- stage 2


def test_stage2_config_keys_are_all_real_arguments() -> None:
    """Each key maps to an argument `--stage2-only` parses."""
    dests = _argparse_dests(REPO_ROOT / "scripts" / "submit_job.py", "run_stage2_only")
    assert "head_ckpts" in dests and "im_grid" in dests, "parser scan found nothing"
    for path in sorted(PIPELINE_DIR.glob("stage2_*.json")):
        unread = sorted(k for k in _load(path) if not _is_note(k) and k not in dests)
        assert not unread, (
            f"{path.name} names {unread}, which --stage2-only does not parse. They would "
            "be ignored in silence. Prefix with '_' to keep them as notes."
        )


def test_stage2_entry_point_accepts_a_config() -> None:
    """Without this the stage-2 config is decorative, whatever it contains."""
    dests = _argparse_dests(REPO_ROOT / "scripts" / "submit_job.py", "run_stage2_only")
    assert "config" in dests, "--stage2-only lost its --config argument"


# --------------------------------------------------------------------------- stage 3

# Keys the stage-3 configs once declared that `train_spatial_flow.py` never reads. They
# are kept `_`-prefixed so nobody trusts them; `gate` promised a quality bar nothing
# enforced, and `non_imaging_cvaes` configured decoders that are not wired at all.
STAGE3_UNREAD = (
    "gate",
    "non_imaging_cvaes",
    "fusion_ckpt",
    "decoder_class",
    "detach_z_jepa",
    "ntv3_dim",
    "mlflow",
)


def _keys_anywhere(obj: object) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            found.add(key)
            found |= _keys_anywhere(value)
    elif isinstance(obj, list):
        for value in obj:
            found |= _keys_anywhere(value)
    return found


@pytest.mark.parametrize("name", ("stage3a_spatial_ae", "stage3b_flow_and_decoders"))
def test_stage3_unread_keys_stay_marked(name: str) -> None:
    path = PIPELINE_DIR / f"{name}.json"
    if not path.is_file():
        pytest.skip(f"{name} not present")
    source = (REPO_ROOT / "scripts" / "train_spatial_flow.py").read_text(encoding="utf-8")
    present = _keys_anywhere(_load(path))
    for key in STAGE3_UNREAD:
        if key in present:
            assert key in source, (
                f"{name}.json names {key!r} unprefixed, but train_spatial_flow.py never "
                f"reads it. Prefix it with '_' or wire it up."
            )
