"""A subject's embedding must not depend on who else was in its batch.

Cohort encoding runs a chunk of subjects per forward pass, so every latent in an
evaluation depends on how the loop happened to chunk the cohort unless encoding
is batch-invariant. It was not. Each trunk seeds its eval-mode view sampler with
the batch size -- `manual_seed(1337 + view_slot * 997 + bsz)` in `ImagingJEPA`
and its siblings in `EHRJEPA` and `GenomicJEPA` -- which was presumably meant to
make eval reproducible and instead made it reproducible only at a fixed batch
size.

That sampler runs inside `forward_jepa`, which is the pretraining objective's
forward pass: `ImagingJEPA._trim_and_mask_patches` takes a contiguous crop of
`crop_scale` (0.40-0.90) before it applies any mask, so `forward_jepa(...,
mask_ratio=0.0)` was never "encode this subject" -- it kept roughly 42% of a
scan, and the same subject encoded alone versus beside five others came out
about 10% apart.

`encode` runs the context encoder over the whole input with no sampling, which
is why the evaluation path calls it. These tests pin that: the model-level
contract, and the `encode_*_batch` helpers that the cohort loop is built on.
`real_stages` still calls `forward_jepa` with a real mask ratio, which is
correct there -- measuring the masked objective is what it is for.
"""

from __future__ import annotations

import torch

from mulbio.eval.real_data import encode_ehr_batch, encode_gen_batch, encode_im_batch
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.imaging_jepa import ImagingJEPA

CPU = torch.device("cpu")
# Batched and unbatched matmuls take different kernels, so "invariant" here means
# within float noise, not bit-identical: imaging and EHR come out exactly equal,
# genomic drifts by ~3e-07 absolute (5e-06 relative) through the padded attention.
# The defect this guards against moved the same subject's embedding by ~1e-01, so
# any tolerance between those two separates them; these are four orders of
# magnitude below the defect and one above the noise.
RTOL, ATOL = 1e-4, 1e-5
DIM, GRID, PATCH, SEQ, VOCAB = 32, 16, 4, 24, 128
NUM_PATCHES = (GRID // PATCH) ** 3


def _imaging() -> tuple[ImagingJEPA, torch.Tensor]:
    torch.manual_seed(0)
    model = ImagingJEPA(
        in_channels=1, patch_size=PATCH, embed_dim=DIM, num_heads=4, depth=2
    ).eval()
    gen = torch.Generator().manual_seed(1)
    return model, torch.randn(6, NUM_PATCHES, PATCH**3, generator=gen)


def _ehr() -> tuple[EHRJEPA, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    torch.manual_seed(0)
    model = EHRJEPA(vocab_size=VOCAB, embed_dim=DIM, num_heads=4, depth=2).eval()
    gen = torch.Generator().manual_seed(1)
    codes = torch.randint(1, VOCAB, (6, SEQ), generator=gen)
    values = torch.randn(6, SEQ, generator=gen)
    times = torch.linspace(0.0, 24.0, SEQ).view(1, SEQ).expand(6, -1).contiguous()
    return model, (codes, values, times)


def _genomic() -> tuple[GenomicJEPA, tuple[torch.Tensor, torch.Tensor]]:
    torch.manual_seed(0)
    model = GenomicJEPA(
        embed_dim=DIM,
        block_size=8,
        num_heads=4,
        depth=2,
        predictor_depth=1,
        vocab_size=VOCAB,
        ntv3_dim=8,
        num_window_set_queries=2,
        num_global_set_tokens=2,
    ).eval()
    gen = torch.Generator().manual_seed(1)
    positions = torch.cumsum(torch.randint(10, 100, (6, SEQ), generator=gen), dim=1)
    dosages = torch.randint(0, 3, (6, SEQ), generator=gen).float()
    return model, (positions, dosages)


def _assert_row_zero_matches(
    single: torch.Tensor, batched: torch.Tensor, what: str
) -> None:
    torch.testing.assert_close(
        single[0],
        batched[0],
        rtol=RTOL,
        atol=ATOL,
        msg=lambda default: (
            f"{what}: the same subject encoded alone and in a batch of {batched.shape[0]} "
            f"gave different embeddings, so every cohort latent depends on chunking.\n{default}"
        ),
    )


def test_imaging_encode_is_batch_invariant() -> None:
    model, patches = _imaging()
    with torch.no_grad():
        _assert_row_zero_matches(
            model.encode(patches[:1]), model.encode(patches), "ImagingJEPA.encode"
        )


def test_ehr_encode_is_batch_invariant() -> None:
    model, (codes, values, times) = _ehr()
    with torch.no_grad():
        _assert_row_zero_matches(
            model.encode(codes[:1], values[:1], times[:1]),
            model.encode(codes, values, times),
            "EHRJEPA.encode",
        )


def test_genomic_encode_is_batch_invariant() -> None:
    model, (positions, dosages) = _genomic()
    with torch.no_grad():
        _assert_row_zero_matches(
            model.encode(positions[:1], dosages[:1]),
            model.encode(positions, dosages),
            "GenomicJEPA.encode",
        )


def test_evaluation_encode_helpers_are_batch_invariant() -> None:
    """The contract the cohort loop actually depends on."""
    im_model, patches = _imaging()
    ehr_model, (codes, values, times) = _ehr()
    gen_model, (positions, dosages) = _genomic()
    with torch.no_grad():
        _assert_row_zero_matches(
            encode_im_batch(im_model, patches[:1], CPU),
            encode_im_batch(im_model, patches, CPU),
            "encode_im_batch",
        )
        _assert_row_zero_matches(
            encode_ehr_batch(ehr_model, codes[:1], values[:1], times[:1], CPU),
            encode_ehr_batch(ehr_model, codes, values, times, CPU),
            "encode_ehr_batch",
        )
        _assert_row_zero_matches(
            encode_gen_batch(gen_model, positions[:1], dosages[:1], CPU),
            encode_gen_batch(gen_model, positions, dosages, CPU),
            "encode_gen_batch",
        )


def test_the_evaluation_path_sees_the_whole_scan() -> None:
    """`forward_jepa` crops before masking, so it must not be the encode path.

    This is the defect the helpers were changed to avoid: at `mask_ratio=0.0`
    the pretraining forward still kept a fraction of the volume.
    """
    model, patches = _imaging()
    with torch.no_grad():
        kept, _ = model._trim_and_mask_patches(patches[:4], mask_ratio=0.0)
    assert (
        kept.shape[1] < NUM_PATCHES
    ), "fixture no longer exercises the crop, so this test cannot catch a regression to it"
    with torch.no_grad():
        full = encode_im_batch(model, patches, CPU)
        direct = model.encode(patches)
    torch.testing.assert_close(
        full,
        direct,
        rtol=RTOL,
        atol=ATOL,
        msg="encode_im_batch is not encoding the whole scan; it has gone back through forward_jepa",
    )
