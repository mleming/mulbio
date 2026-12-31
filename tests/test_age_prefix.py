"""
Age-in-text for `ehr_txt`.

The text trunk's time channel carries token position, not clinical time, so a
note's age never reached its own encoding: a discharge summary from day 2 and one
from day 900 encoded identically. Prepending the age puts it in the one channel
the trunk actually reads, and survives a pretrained trunk unchanged because
clinical notes already open with age ("72 y/o M presenting with...").
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch

# These used to be loaded out of `datasets/mimic_iv/3_tensorize.py` by file path.
# They now live in the shared tensorizer every cohort calls, so this imports them
# where they are rather than through the wrapper that no longer defines them.
from mulbio.data import tensorize
from mulbio.data.utils import verify_age_prefix_consistency

REPO_ROOT = Path(__file__).resolve().parents[1]


# --- formatting -------------------------------------------------------------


def test_age_is_floored_not_rounded() -> None:
    """Age is years completed, and rounding 89.9 up would collide with the 90+ bucket."""
    assert tensorize.format_age_prefix(89.0) == "[age 89 y] "
    assert tensorize.format_age_prefix(89.9) == "[age 89 y] "


def test_top_coded_ages_are_bucketed_not_stated() -> None:
    """MIMIC caps anchor_age at 91, so a literal age there would assert what the
    data does not contain."""
    assert tensorize.format_age_prefix(90.0) == "[age 90+ y] "
    assert tensorize.format_age_prefix(91.0) == "[age 90+ y] "
    assert tensorize.format_age_prefix(104.0) == "[age 90+ y] "


def test_unknown_or_impossible_age_produces_no_prefix() -> None:
    """A missing age must yield no prefix rather than a fabricated one."""
    assert tensorize.format_age_prefix(None) == ""
    assert tensorize.format_age_prefix(-3.0) == ""
    assert tensorize.format_age_prefix(200.0) == ""


def test_age_at_note_advances_with_the_offset() -> None:
    assert tensorize.age_at_note(62.0, 0.0) == pytest.approx(62.0)
    assert tensorize.age_at_note(62.0, 365.25) == pytest.approx(63.0)
    assert tensorize.age_at_note(None, 900.0) is None


# --- the note payload -------------------------------------------------------


def _note(tmp_path: Path, text: str = "Acute dyspnea with bilateral crackles.") -> Path:
    p = tmp_path / "note.json"
    p.write_text(
        json.dumps(
            {
                "text": text,
                "charttime_iso": "2011-04-02T09:00:00",
                "note_category": "discharge",
            }
        ),
        encoding="utf-8",
    )
    return p


def _capture_encoder():
    seen: dict[str, str] = {}

    def encode(txt: str):
        seen["text"] = txt
        ids = torch.arange(min(len(txt), 32), dtype=torch.long)
        return ids, torch.ones_like(ids, dtype=torch.bool)

    return encode, seen


def test_the_prefix_reaches_the_tokenizer(tmp_path: Path) -> None:
    encode, seen = _capture_encoder()
    out = tensorize.note_json_to_tensor_dict(
        _note(tmp_path), encode, "stub", "2010-01-01T00:00:00", baseline_age_years=62.0
    )
    assert seen["text"].startswith("[age 63 y] "), seen["text"][:40]
    assert out["age_prefix"] == "[age 63 y] "
    assert float(out["age_years_at_note"]) == pytest.approx(63.25, abs=0.01)


def test_the_flag_turns_it_off(tmp_path: Path) -> None:
    encode, seen = _capture_encoder()
    out = tensorize.note_json_to_tensor_dict(
        _note(tmp_path),
        encode,
        "stub",
        "2010-01-01T00:00:00",
        baseline_age_years=62.0,
        age_prefix=False,
    )
    assert not seen["text"].startswith("[age")
    assert out["age_prefix"] == ""
    assert out["age_prefix_enabled"] is False


def test_mode_is_recorded_separately_from_the_literal_prefix(tmp_path: Path) -> None:
    """
    The two cannot be collapsed. An empty prefix means "flag off" OR "age unknown",
    and only the first is a reason to refuse to train.
    """
    encode, _ = _capture_encoder()
    unknown_age = tensorize.note_json_to_tensor_dict(
        _note(tmp_path), encode, "stub", "2010-01-01T00:00:00", baseline_age_years=None
    )
    assert unknown_age["age_prefix"] == ""
    assert (
        unknown_age["age_prefix_enabled"] is True
    ), "the flag was on; the age was missing"


# --- the consistency guard --------------------------------------------------


def _write(root: Path, sid: str, enabled: bool, prefix: str = "") -> None:
    d = root / sid / "ehr_txt"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "input_ids": torch.arange(8),
            "age_prefix": prefix,
            "age_prefix_enabled": enabled,
        },
        d / "a.pt",
    )


def test_unknown_ages_do_not_count_as_a_mixture() -> None:
    root = Path(tempfile.mkdtemp())
    for i in range(4):
        _write(root, f"s{i}", True, "[age 62 y] ")
    _write(root, "s4", True, "")  # age unknown, flag on
    assert verify_age_prefix_consistency(root) is True


def test_a_real_mixture_is_refused() -> None:
    root = Path(tempfile.mkdtemp())
    _write(root, "s0", True, "[age 62 y] ")
    _write(root, "s1", False)
    with pytest.raises(ValueError, match="with and without the age prefix"):
        verify_age_prefix_consistency(root)


def test_tensors_built_before_the_field_existed_still_load() -> None:
    root = Path(tempfile.mkdtemp())
    d = root / "s0" / "ehr_txt"
    d.mkdir(parents=True)
    torch.save({"input_ids": torch.arange(8)}, d / "a.pt")
    assert verify_age_prefix_consistency(root) is None
