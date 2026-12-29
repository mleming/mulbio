"""
Tier-3 `ehr_txt` tensors do not reveal which tokenizer produced them: wordpiece
ids and raw UTF-8 byte ids are both `long [L]` with a plausible attention mask,
and the trunk's embedding table is sized for the larger vocabulary, so a cohort
tokenized two different ways trains without a single error. These tests pin the
two guards against that.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mulbio.data.utils import (
    BYTE_TOKENIZER_ID,
    collect_text_tokenizer_ids,
    verify_text_tokenizer_consistency,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_note(root: Path, subject: str, name: str, tokenizer: str) -> None:
    d = root / subject / "ehr_txt"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "input_ids": torch.arange(8, dtype=torch.long),
            "attention_mask": torch.ones(8, dtype=torch.bool),
            "days_from_t0": torch.tensor(0.0),
            "acq_date_iso": "2020-01-01",
            "tokenizer": tokenizer,
        },
        d / name,
    )


def test_single_tokenizer_passes(tmp_path: Path) -> None:
    for i in range(3):
        _write_note(tmp_path, f"sub-{i}", "a.pt", "emilyalsentzer/Bio_ClinicalBERT")
    assert verify_text_tokenizer_consistency(tmp_path) == "emilyalsentzer/Bio_ClinicalBERT"


def test_mixed_tokenizers_are_rejected(tmp_path: Path) -> None:
    """The exact failure the guard exists for: some subjects tensorized on a box
    with `transformers`, some without."""
    _write_note(tmp_path, "sub-0", "a.pt", "emilyalsentzer/Bio_ClinicalBERT")
    _write_note(tmp_path, "sub-1", "a.pt", BYTE_TOKENIZER_ID)
    with pytest.raises(ValueError, match="different tokenizers"):
        verify_text_tokenizer_consistency(tmp_path)


def test_mixture_within_one_subject_is_found(tmp_path: Path) -> None:
    """Sampling must not stop at the first subject, or a partial re-run is missed."""
    for i in range(12):
        _write_note(tmp_path, f"sub-{i:02d}", "a.pt", "emilyalsentzer/Bio_ClinicalBERT")
    _write_note(tmp_path, "sub-11", "b.pt", BYTE_TOKENIZER_ID)
    with pytest.raises(ValueError, match="different tokenizers"):
        verify_text_tokenizer_consistency(tmp_path)


def test_absent_or_empty_root_is_not_an_error(tmp_path: Path) -> None:
    assert verify_text_tokenizer_consistency(tmp_path / "nope") is None
    assert collect_text_tokenizer_ids(tmp_path) == {}


def test_missing_transformers_raises_instead_of_falling_back() -> None:
    """
    The original code caught every exception and quietly switched to byte
    tokenization, so a missing optional dependency silently changed the data.
    Simulate the absence and require a hard failure that names the fix.
    """
    script = (
        "import sys, importlib.util, builtins\n"
        "real = builtins.__import__\n"
        "def block(name, *a, **k):\n"
        "    if name == 'transformers' or name.startswith('transformers.'):\n"
        "        raise ImportError('No module named transformers')\n"
        "    return real(name, *a, **k)\n"
        "builtins.__import__ = block\n"
        "sys.path.insert(0, 'src'); sys.path.insert(0, 'datasets')\n"
        "spec = importlib.util.spec_from_file_location('t3', 'datasets/mimic_iv/3_tensorize.py')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "try:\n"
        "    m.build_text_tokenizer('emilyalsentzer/Bio_ClinicalBERT', 64)\n"
        "except RuntimeError as e:\n"
        "    assert 'mulbio[text]' in str(e), e\n"
        "    assert '--tokenizer byte' in str(e), e\n"
        "    print('RAISED_AS_EXPECTED')\n"
        "else:\n"
        "    raise AssertionError('silently fell back to byte tokenization')\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert "RAISED_AS_EXPECTED" in r.stdout, f"stdout={r.stdout!r} stderr={r.stderr[-2000:]!r}"


def test_byte_tokenizer_still_available_on_request() -> None:
    """Opting into bytes deliberately must keep working - that is the escape hatch
    the error message points at."""
    script = (
        "import sys, importlib.util\n"
        "sys.path.insert(0, 'src'); sys.path.insert(0, 'datasets')\n"
        "spec = importlib.util.spec_from_file_location('t3', 'datasets/mimic_iv/3_tensorize.py')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "fn, name = m.build_text_tokenizer('byte', 32)\n"
        "ids, attn = fn('acute kidney injury')\n"
        "assert name == 'utf8-byte-v1', name\n"
        "assert ids.dtype.is_floating_point is False and ids.max() < 260\n"
        "print('BYTE_OK')\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert "BYTE_OK" in r.stdout, f"stdout={r.stdout!r} stderr={r.stderr[-2000:]!r}"
