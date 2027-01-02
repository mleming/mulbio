"""The one place the shared latent width is named.

Every trunk emits a vector of this width, fusion operates at it, the predictor
integrates in it, and every decoder reads it. Before this module the number was
written out in roughly twenty places with two different values: the trunks,
`pipeline.load_models` and `runner --latent-dim` said 256, while
`api.MulbioConfig`, `ModalityFusionBlock` and `ContinuousTimePredictor` said 512.
Since `build_pipeline` sizes the predictor from `MulbioConfig.latent_dim`, a
default pipeline fed a real 256-wide trunk latent raised

    RuntimeError: Given normalized_shape=[512], expected input with shape
    [*, 512], but got input of size[1, 256]

which is the kind of fault that only shows up once the pieces are wired together.

Changing the width
------------------
For a **run**, set it once in the config under `model.embed_dim`; the trainer
reads that key and `pipeline._build` passes the same number to every trunk, to
fusion and to the decoders, so one edit moves the whole stack.

For the **library defaults**, change `DEFAULT_LATENT_DIM` here and nothing else.
`tests/test_latent_dim_single_source.py` fails if any default drifts away from
it, and exercises the stack at several widths so a change can be tested rather
than assumed.

A checkpoint always wins: `pipeline._infer_ctor_kwargs` reads the width off the
stored tensors, so loading a trained model never depends on this default.
"""

from __future__ import annotations

# Matches `model.embed_dim` in configs/stage1_*.json, which is what every
# released checkpoint was trained at. The smoke configs deliberately use 64.
DEFAULT_LATENT_DIM = 256

__all__ = ["DEFAULT_LATENT_DIM"]
