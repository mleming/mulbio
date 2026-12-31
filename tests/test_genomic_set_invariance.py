"""`GenomicJEPA` must treat an intra-window variant set as a set, not a sequence.

These are the cheapest possible correctness tests for the genomic trunk, and
they need neither training nor patient data: the grammar alone decides what a
window set contains, and two orderings of the same set are the same genotype.
`WindowSetPooler` is built from a permutation-equivariant SAB block followed by
PMA pooling precisely so that holds exactly, not approximately.

Window order is tested too. Locus identity enters through `_LocusCoordEmbedder`,
never through position in the sequence, so permuting windows together with their
coordinates must also leave `z_g` untouched -- if it ever stops doing so, the
cross-locus Transformer has acquired an order dependence it should not have.

`test_misaligned_streams_do_change_the_latent` is the control: it permutes one
stream without the others, and would fail if these tests were passing because
the encoder ignores its inputs.
"""

from __future__ import annotations

import torch

from mulbio.models.genomic_jepa import GenomicJEPA

BATCH, WINDOWS, SLOTS, NTV3_DIM = 4, 6, 5, 8
TOL = 1e-4


def _model() -> GenomicJEPA:
    torch.manual_seed(0)
    model = GenomicJEPA(
        embed_dim=32,
        block_size=16,
        num_heads=4,
        depth=2,
        predictor_depth=1,
        vocab_size=128,
        ntv3_dim=NTV3_DIM,
        num_window_set_queries=2,
        num_global_set_tokens=2,
    )
    # Dropout in the SAB/PMA attention makes the forward stochastic in train mode;
    # set invariance is a property of the deterministic encoder.
    model.eval()
    return model


def _payload(empty_windows: bool = False) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    mask = torch.ones(BATCH, WINDOWS, SLOTS, dtype=torch.bool)
    if empty_windows:
        # Exercise the slot-0 reference-token injection for zero-variant windows.
        mask[:, 1, :] = False
        mask[:, 4, :] = False
    return {
        "window_coords": (
            torch.arange(WINDOWS).view(1, WINDOWS).expand(BATCH, -1) * 50_000
        ).contiguous(),
        "window_valid_mask": torch.ones(BATCH, WINDOWS, dtype=torch.bool),
        "token_ids": torch.randint(1, 128, (BATCH, WINDOWS, SLOTS), generator=gen),
        "dosages": torch.randint(1, 3, (BATCH, WINDOWS, SLOTS), generator=gen).float(),
        "ntv3_deltas": torch.randn(BATCH, WINDOWS, SLOTS, NTV3_DIM, generator=gen),
        "is_ntv3_only": torch.zeros(BATCH, WINDOWS, SLOTS, dtype=torch.bool),
        "token_mask": mask,
    }


def _encode(model: GenomicJEPA, payload: dict[str, torch.Tensor]) -> torch.Tensor:
    with torch.no_grad():
        out = model.encode_windows(**payload, return_set_tokens=False)
    assert isinstance(out, torch.Tensor)
    return out


def _relative_change(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / a.abs().max().clamp(min=1e-12))


# Per-element streams. `ntv3_deltas` is listed apart because it carries a
# trailing feature axis, so it needs a widened index under `torch.gather`.
_SLOT_STREAMS = ("token_ids", "dosages", "is_ntv3_only", "token_mask")


def _permute_slots(
    payload: dict[str, torch.Tensor], order: torch.Tensor
) -> dict[str, torch.Tensor]:
    out = dict(payload)
    for key in (*_SLOT_STREAMS, "ntv3_deltas"):
        out[key] = payload[key][:, :, order]
    return out


def test_slot_order_within_a_window_does_not_change_the_latent() -> None:
    model, payload = _model(), _payload()
    order = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(2))
    changed = _relative_change(
        _encode(model, payload), _encode(model, _permute_slots(payload, order))
    )
    assert changed < TOL, (
        f"reordering variants inside a window moved z_g by {changed:.2e}; the intra-window "
        "pooler is no longer permutation-invariant, so the same genotype now encodes two ways"
    )


def test_per_subject_slot_order_does_not_change_the_latent() -> None:
    """The realistic case: every subject-window pair shuffled independently."""
    model, payload = _model(), _payload()
    gen = torch.Generator().manual_seed(3)
    order = torch.argsort(torch.rand(BATCH, WINDOWS, SLOTS, generator=gen), dim=-1)
    shuffled = dict(payload)
    for key in _SLOT_STREAMS:
        shuffled[key] = torch.gather(payload[key], 2, order)
    shuffled["ntv3_deltas"] = torch.gather(
        payload["ntv3_deltas"], 2, order.unsqueeze(-1).expand(-1, -1, -1, NTV3_DIM)
    )
    changed = _relative_change(_encode(model, payload), _encode(model, shuffled))
    assert changed < TOL, f"per-subject slot shuffling moved z_g by {changed:.2e}"


def test_empty_windows_stay_permutation_invariant() -> None:
    """Windows with zero active variants take the slot-0 reference-token path."""
    model, payload = _model(), _payload(empty_windows=True)
    order = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(4))
    changed = _relative_change(
        _encode(model, payload), _encode(model, _permute_slots(payload, order))
    )
    assert changed < TOL, (
        f"slot order mattered ({changed:.2e}) once a window was empty; the reference set token "
        "is injected at slot 0, and that must not make slot 0 special for occupied windows"
    )


def test_window_order_does_not_change_the_latent() -> None:
    """Locus identity rides on coordinates, never on sequence position."""
    model, payload = _model(), _payload()
    order = torch.randperm(WINDOWS, generator=torch.Generator().manual_seed(5))
    permuted = {
        k: (v[:, order] if v.ndim >= 2 and v.shape[1] == WINDOWS else v)
        for k, v in payload.items()
    }
    changed = _relative_change(_encode(model, payload), _encode(model, permuted))
    assert changed < TOL, (
        f"permuting windows with their coordinates moved z_g by {changed:.2e}; the cross-locus "
        "Transformer has picked up a dependence on window order"
    )


def test_misaligned_streams_do_change_the_latent() -> None:
    """Control: the invariance above must come from pooling, not from a dead encoder."""
    model, payload = _model(), _payload()
    order = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(6))
    misaligned = dict(payload)
    misaligned["token_ids"] = payload["token_ids"][:, :, order]
    changed = _relative_change(_encode(model, payload), _encode(model, misaligned))
    assert changed > TOL, (
        "detaching token IDs from their dosages and NTv3 deltas left z_g unchanged, so the "
        "permutation tests above prove nothing -- the encoder is ignoring its inputs"
    )
