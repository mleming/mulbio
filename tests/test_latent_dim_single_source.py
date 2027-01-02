"""The shared latent width must come from one place, and the stack must survive changing it.

Before `mulbio.dims`, the width was written out in about twenty places with two
different values. The trunks, `pipeline.load_models` and `runner --latent-dim`
said 256; `api.MulbioConfig`, `ModalityFusionBlock` and `ContinuousTimePredictor`
said 512. Because `build_pipeline` sizes the predictor from
`MulbioConfig.latent_dim`, a default pipeline handed a real 256-wide trunk latent
raised `RuntimeError: Given normalized_shape=[512] ... but got input of
size[1, 256]`. Nothing caught it, because nothing compared the two numbers.

So this file does two jobs: it pins every default to `DEFAULT_LATENT_DIM`, and it
builds the stack at several widths, which is what makes a change to that constant
something you can test rather than hope about.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch

from mulbio.api import MulbioConfig
from mulbio.dims import DEFAULT_LATENT_DIM

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src" / "mulbio"

# Parameters that carry the shared latent width. `embed_dim` on a trunk is this
# width, because `pipeline._build` passes `latent_dim` straight into it.
WIDTH_PARAMS = {"latent_dim", "jepa_dim", "shared_dim", "genomic_dim", "imaging_dim", "ehr_dim"}

# Files allowed to name a width literally, with the reason.
LITERAL_ALLOWED: dict[str, str] = {
    "hub.py": (
        "MODEL_REGISTRY entries record the width a published checkpoint was "
        "actually trained at. Tying them to the default would make a spec "
        "misdescribe a real artifact the moment the default moved."
    ),
    "text_decoder.py": (
        "`embed_dim` there is the decoder's own transformer width, which is "
        "independent of the latent it reads."
    ),
}


def _py_files() -> list[Path]:
    return sorted(p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)


def test_no_module_hardcodes_the_latent_width() -> None:
    """A literal default is how the two values drifted apart in the first place."""
    offenders: list[str] = []
    for path in _py_files():
        if path.name in LITERAL_ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = node.args
            # `[-0:]` is the whole list, not an empty one, so a function with no
            # defaults would pair every parameter with nothing. strict=True caught it.
            n_def = len(args.defaults)
            positional = [a.arg for a in args.args]
            defaults = (
                dict(zip(positional[len(positional) - n_def :], args.defaults, strict=True))
                if n_def
                else {}
            )
            defaults.update(
                {
                    a.arg: d
                    for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)
                    if d is not None
                }
            )
            for name, default in defaults.items():
                if name in WIDTH_PARAMS and isinstance(default, ast.Constant):
                    if isinstance(default.value, int):
                        offenders.append(
                            f"{path.relative_to(SRC)}:{node.lineno} "
                            f"{node.name}({name}={default.value})"
                        )
    assert not offenders, (
        "these defaults name the latent width literally instead of importing "
        "DEFAULT_LATENT_DIM:\n  " + "\n  ".join(offenders)
    )


def test_the_inference_config_agrees_with_the_constant() -> None:
    """`MulbioConfig.latent_dim` sizes the predictor in `build_pipeline`."""
    assert MulbioConfig().latent_dim == DEFAULT_LATENT_DIM


def test_load_models_default_agrees_with_the_constant() -> None:
    from mulbio.pipeline import load_models

    got = inspect.signature(load_models).parameters["latent_dim"].default
    assert got == DEFAULT_LATENT_DIM


def test_the_trainer_fallback_agrees_with_the_constant() -> None:
    """`model.embed_dim` is the per-config knob; its fallback must match."""
    src = (SRC / "training" / "trainer.py").read_text(encoding="utf-8")
    assert 'model_cfg.get("embed_dim", DEFAULT_LATENT_DIM)' in src


def test_the_runner_flag_agrees_with_the_constant() -> None:
    src = (SRC / "runner.py").read_text(encoding="utf-8")
    assert '"--latent-dim", type=int, default=DEFAULT_LATENT_DIM' in src


def test_the_literal_exemptions_are_still_real_files() -> None:
    """An exemption for a file that no longer exists silently excuses a future one."""
    missing = sorted(n for n in LITERAL_ALLOWED if not any(p.name == n for p in _py_files()))
    assert not missing, f"stale exemptions: {missing}"


@pytest.mark.parametrize("width", [32, 64, 128, 256])
def test_the_stack_builds_and_runs_at_any_width(width: int) -> None:
    """The point of one knob: turning it must not break the pieces downstream.

    Covers the exact seam that failed before -- a trunk-width latent reaching the
    predictor that `build_pipeline` sized from the config.
    """
    from mulbio.models.fusion import ModalityFusionBlock
    from mulbio.models.predictor import ContinuousTimePredictor

    z = torch.randn(2, width)

    pred = ContinuousTimePredictor(latent_dim=width)
    out = pred(z, torch.tensor([60.0, 55.0]), torch.tensor([70.0, 65.0]))
    assert out.shape == (2, width)

    fused = ModalityFusionBlock(modalities=("im", "gen"), latent_dim=width)(
        {"im": z, "gen": torch.randn(2, width)}
    )
    fused_z = fused[0] if isinstance(fused, tuple) else fused
    assert fused_z.shape[-1] == width


@pytest.mark.parametrize("width", [32, 64, 128])
def test_the_text_decoder_reads_any_latent_width(width: int) -> None:
    """The decoder's own transformer width is independent of the latent's."""
    from mulbio.models.text_decoder import LatentTextDecoder

    dec = LatentTextDecoder(latent_dim=width, embed_dim=64, depth=1, num_heads=4, max_len=32)
    logits = dec(torch.randn(2, width), torch.randint(0, 200, (2, 6)))
    assert logits.shape[:2] == (2, 7)
