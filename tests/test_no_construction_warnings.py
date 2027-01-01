"""
Building a model should print nothing.

`nn.TransformerEncoder` defaults `enable_nested_tensor=True` and then warns on
every construction when the layer sets `norm_first=True`, because the
nested-tensor fast path cannot apply. Six trunks each emitted one, so a training
run opened with a wall of warnings that said nothing actionable - and real
warnings are easy to miss in that.

The fix is the flag, not a filter: the fast path was never going to be taken, so
declaring it changes no behaviour (asserted below).
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mulbio.models.cvae_decoders import ImagingLatentCVAE
from mulbio.models.text_decoder import LatentTextDecoder
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.imaging_jepa import ImagingJEPA

MODELS_DIR = Path(__file__).resolve().parents[1] / "src" / "mulbio" / "models"


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: ImagingJEPA(), id="ImagingJEPA"),
        pytest.param(lambda: GenomicJEPA(), id="GenomicJEPA"),
        pytest.param(lambda: EHRJEPA(), id="EHRJEPA"),
        pytest.param(
            lambda: ImagingLatentCVAE(jepa_dim=64, nuisance_dim=8),
            id="ImagingLatentCVAE",
        ),
        pytest.param(
            lambda: LatentTextDecoder(latent_dim=64, vocab_size=260), id="LatentTextDecoder"
        ),
    ],
)
def test_constructing_a_model_emits_no_warnings(build) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build()
    assert not caught, "constructing a model warned: " + "; ".join(
        str(w.message) for w in caught
    )


def test_every_transformer_encoder_sets_the_flag() -> None:
    """
    A new trunk added without it would reintroduce the noise, and the per-model
    tests above only cover the trunks that exist today.
    """
    missing = []
    for path in sorted(MODELS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
            if name != "TransformerEncoder":
                continue
            kwargs = {kw.arg for kw in node.keywords}
            if "enable_nested_tensor" not in kwargs:
                missing.append(f"{path.name}:{node.lineno}")
    assert not missing, (
        "nn.TransformerEncoder built without enable_nested_tensor=False at: "
        + ", ".join(missing)
    )


def test_the_flag_does_not_change_the_output() -> None:
    """
    The justification for the fix. norm_first=True already ruled the fast path
    out, so disabling it explicitly must be bit-for-bit identical - otherwise this
    would be a silent behaviour change dressed up as a warning fix.
    """

    def run(enable: bool) -> torch.Tensor:
        torch.manual_seed(0)
        layer = nn.TransformerEncoderLayer(
            64, 4, 128, batch_first=True, norm_first=True
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            enc = nn.TransformerEncoder(
                layer, num_layers=3, enable_nested_tensor=enable
            )
        enc.eval()
        torch.manual_seed(1)
        x = torch.randn(4, 12, 64)
        pad = torch.zeros(4, 12, dtype=torch.bool)
        pad[:, -3:] = True
        with torch.no_grad():
            return enc(x, src_key_padding_mask=pad)

    assert torch.equal(run(True), run(False))
