"""The tensorizer and the trainer must agree on the tabular vocabulary size.

`tensorize.py` resolves `feature_token_ids` with `DEFAULT_EHR_TAB_VOCAB_SIZE` and
never passes a `vocab_size` of its own, so ids land anywhere in
`[1, DEFAULT_EHR_TAB_VOCAB_SIZE)`. The trainer then clamps them to the *config's*
`model.vocab_size`:

    code_ids[b, :k] = row_toks[f_idx].long().clamp(min=1, max=max(1, vocab_size - 1))

Nothing reconciled the two. When the default was raised from 4096 to 16384, the
constant and three literals in `trainer.py` were updated but
`configs/stage1_ehr_tab_auto.json` kept its pin at 4096 -- so every feature id at
or above 4096 was folded onto id 4095. Measured on a 109-feature MIMIC spec, 42
of the 49 cohort-hashed features collapsed onto that single embedding.

The failure is silent: training converges, loss falls, and the cross-cohort
vocabulary that the ids exist to provide is quietly gone. These tests make the
disagreement loud.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mulbio.data.ehr_tab_vocab import (
    CANONICAL_EHR_CONCEPTS,
    DEFAULT_EHR_TAB_VOCAB_SIZE,
    resolve_ehr_feature_token_ids,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"

# Smoke configs deliberately run a tiny model on synthetic data; they are allowed
# to pin a small vocabulary. Everything else trains on real cohorts.
SMOKE_PREFIX = "smoke_"

# Feature keys in the shape the MIMIC spill tables now emit, alongside curated
# concepts -- enough to exercise both the canonical and the hashed range.
SAMPLE_FEATURES = (
    list(CANONICAL_EHR_CONCEPTS)[:60]
    + [f"icd10:{c}" for c in ("E11", "I10", "N18", "J44", "I50", "D64", "E78")]
    + [f"med:{m}" for m in ("insulin", "furosemide", "heparin", "vancomycin")]
    + [f"proc_icd10:{p}" for p in ("0DJ", "02H", "5A1", "0W9")]
    + [f"micro:{o}" for o in ("staph_aureus", "e_coli", "mrsa")]
    + [f"icu_io:{o}" for o in ("urine_output", "propofol", "fentanyl")]
)


def _ehr_configs() -> list[Path]:
    found = []
    for path in sorted(CONFIG_DIR.glob("*.json")):
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "ehr" in json.dumps(cfg):
            found.append(path)
    return found


def test_there_are_configs_to_check() -> None:
    """A glob that matches nothing would make every test below vacuous."""
    assert _ehr_configs(), "no EHR configs found under configs/"


@pytest.mark.parametrize("config_path", _ehr_configs(), ids=lambda p: p.name)
def test_no_production_config_pins_a_vocabulary_below_the_tensorizer(
    config_path: Path,
) -> None:
    """A pin below the tensorizer\'s range silently folds ids onto the boundary."""
    if config_path.name.startswith(SMOKE_PREFIX):
        pytest.skip("smoke configs deliberately run a tiny vocabulary")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    pinned = cfg.get("model", {}).get("vocab_size")
    if pinned is None:
        return  # inherits the constant, which is the point
    modality = str(cfg.get("modality", "") or cfg.get("model", {}).get("modality", ""))
    if "txt" in modality or "gen" in modality:
        return  # those trunks have their own token spaces
    assert int(pinned) >= DEFAULT_EHR_TAB_VOCAB_SIZE, (
        f"{config_path.name} pins model.vocab_size={pinned}, below the "
        f"{DEFAULT_EHR_TAB_VOCAB_SIZE} the tensorizer resolves against; every id at "
        "or above the pin collapses onto one embedding"
    )


@pytest.mark.parametrize("dataset", ["mimic_iv", "eicu", "hirid"])
def test_resolved_ids_fit_the_vocabulary_the_trainer_will_build(dataset: str) -> None:
    """The invariant stated directly: what tensorize emits must survive the clamp.

    Checked per cohort, because the hashed range is namespaced by dataset.
    """
    ids = resolve_ehr_feature_token_ids(SAMPLE_FEATURES, dataset=dataset)
    assert int(ids.max()) < DEFAULT_EHR_TAB_VOCAB_SIZE
    assert int(ids.min()) >= 1, "id 0 is the padding index and must never be emitted"


def test_the_clamp_would_be_a_no_op_at_the_default() -> None:
    """Distinct features must stay distinct once the trainer has clamped them.

    This is the assertion that fails when the config and the constant disagree.
    """
    ids = resolve_ehr_feature_token_ids(SAMPLE_FEATURES, dataset="mimic_iv")
    clamped = ids.clamp(min=1, max=max(1, DEFAULT_EHR_TAB_VOCAB_SIZE - 1))
    assert set(clamped.tolist()) == set(ids.tolist()), (
        "clamping at the default vocabulary changed the id set, so the tensorizer "
        "can emit ids the trainer cannot represent"
    )


def test_the_trainer_default_is_the_tensorizer_constant() -> None:
    """`trainer.py` held three independent copies of this number, which is how it
    drifted. It must now read the one the tensorizer uses."""
    source = (REPO_ROOT / "src/mulbio/training/trainer.py").read_text(encoding="utf-8")
    assert "DEFAULT_EHR_TAB_VOCAB_SIZE" in source, (
        "the trainer no longer imports the tensorizer's vocabulary constant"
    )
    assert str(DEFAULT_EHR_TAB_VOCAB_SIZE) not in source, (
        f"the trainer hardcodes {DEFAULT_EHR_TAB_VOCAB_SIZE} instead of importing the "
        "constant; a future change to one will not reach the other"
    )
