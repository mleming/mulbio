"""Behavioural tests for JEPA correctness: target isolation, EMA tracking, and learning.

The pre-existing suite asserts shapes only, so a JEPA whose context encoder could see its
own prediction targets -- the one thing the architecture must forbid -- passed every test.
These assert the behaviour instead.
"""

from __future__ import annotations

import copy

import torch

from mulbio.models.base import (
    clone_as_ema_target,
    update_ema_encoder,
    vicreg_variance_floor,
)
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.imaging_jepa import ImagingJEPA


def test_context_encoder_never_receives_the_masked_targets() -> None:
    """The context encoder must be fed strictly fewer patches than the target encoder.

    This is the defining constraint of a JEPA: if the context branch ingests the full patch
    set, the predictor can copy rather than predict and the objective collapses. A forward
    hook records what each branch actually received.
    """
    torch.manual_seed(0)
    model = ImagingJEPA(in_channels=1, patch_size=4, embed_dim=32, num_heads=4, depth=1)
    num_patches = 64
    patches = torch.randn(2, num_patches, 4**3)

    seen: dict[str, int] = {}

    def record(key: str):
        def hook(_module, inputs):
            seen[key] = int(inputs[0].shape[1])

        return hook

    h1 = model.context_encoder.register_forward_pre_hook(record("context"))
    h2 = model.target_encoder.register_forward_pre_hook(record("target"))
    try:
        mask_ratio = 0.25
        out = model.forward_jepa(patches, mask_ratio=mask_ratio)
    finally:
        h1.remove()
        h2.remove()

    n_tgt = out.ground_truth_targets.shape[1]
    assert n_tgt == max(1, int(num_patches * mask_ratio))
    assert seen["target"] == num_patches, "target encoder should see the full patch set"
    assert seen["context"] == num_patches - n_tgt, (
        f"context encoder received {seen['context']} of {num_patches} patches but only "
        f"{num_patches - n_tgt} are unmasked -- it can see its own prediction targets"
    )


def test_masked_jepa_cannot_fit_pure_noise() -> None:
    """On unlearnable input the loss must floor well above zero.

    A context encoder that sees the targets drives this to ~0 by copying, so the floor is
    a second, independent witness to correct masking.
    """
    torch.manual_seed(0)
    model = ImagingJEPA(in_channels=1, patch_size=4, embed_dim=32, num_heads=4, depth=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = torch.randn(4, 64, 4**3)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        out = model.forward_jepa(batch, mask_ratio=0.25)
        out.loss.backward()
        opt.step()
        model.step_ema(0.99)
        losses.append(float(out.loss.detach()))
    assert min(losses[-10:]) > 1e-3, (
        f"loss collapsed to {min(losses[-10:]):.2e} on unpredictable targets, which implies "
        "the context branch is leaking target information"
    )


def test_ema_target_tracks_online_encoder() -> None:
    """`step_ema` must actually move the target encoder toward the online encoder."""
    torch.manual_seed(0)
    model = EHRJEPA(vocab_size=128, embed_dim=32, num_heads=4, depth=1)
    before = copy.deepcopy(model.target_encoder.state_dict())

    for p in model.context_encoder.parameters():
        p.data.add_(torch.randn_like(p) * 0.5)

    model.step_ema(momentum=0.5)
    after = model.target_encoder.state_dict()

    moved = sum(
        1
        for k in before
        if not torch.allclose(before[k].float(), after[k].float(), atol=1e-9)
    )
    assert moved > 0, "step_ema left the target encoder unchanged"

    # momentum=1.0 must freeze it entirely (the end of the cosine schedule).
    frozen_before = copy.deepcopy(model.target_encoder.state_dict())
    for p in model.context_encoder.parameters():
        p.data.add_(torch.randn_like(p))
    model.step_ema(momentum=1.0)
    for k, v in model.target_encoder.state_dict().items():
        assert torch.allclose(frozen_before[k].float(), v.float(), atol=1e-6)


def test_ema_target_requires_no_grad() -> None:
    enc = EHRJEPA(vocab_size=64, embed_dim=16, depth=1).context_encoder
    target = clone_as_ema_target(enc)
    assert all(not p.requires_grad for p in target.parameters())
    update_ema_encoder(enc, target, momentum=0.9)  # must not raise on a frozen module


def test_imaging_jepa_loss_decreases_on_a_fixed_batch() -> None:
    """A trivially learnable batch must drive the loss down; shape checks cannot show this."""
    torch.manual_seed(0)
    model = ImagingJEPA(in_channels=1, patch_size=4, embed_dim=32, num_heads=4, depth=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = torch.randn(4, 64, 4**3)

    first = None
    losses = []
    for _ in range(30):
        opt.zero_grad()
        out = model.forward_jepa(batch, mask_ratio=0.25)
        out.loss.backward()
        opt.step()
        model.step_ema(0.999)
        losses.append(float(out.loss.detach()))
        if first is None:
            first = losses[0]

    assert first is not None
    tail = sum(losses[-5:]) / 5.0
    assert tail < first, f"loss did not decrease: start={first:.5f} tail={tail:.5f}"


def test_vicreg_floor_penalises_collapse() -> None:
    """The anti-collapse term must be positive for a collapsed batch and zero when spread."""
    collapsed = torch.ones(8, 16)
    spread = torch.randn(8, 16) * 5.0
    assert float(vicreg_variance_floor(collapsed, gamma=1.0)) > 0.5
    assert float(vicreg_variance_floor(spread, gamma=1.0)) < 1e-3
    # Fewer than two samples has no defined variance and must not blow up.
    assert float(vicreg_variance_floor(torch.ones(1, 16))) == 0.0
