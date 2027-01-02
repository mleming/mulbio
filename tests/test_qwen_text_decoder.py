"""`QwenLatentTextDecoder` must behave exactly like the decoder it can replace.

Every test builds a tiny randomly-initialised Qwen2 from a config rather than
downloading one, so the suite never reaches the network and runs in seconds. That
exercises the same code path a real checkpoint takes -- `inputs_embeds`, the
backbone's causal mask, the logits trim -- because the only thing a real
checkpoint changes is the weights.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers", reason="optional text extra")

from mulbio.dims import DEFAULT_LATENT_DIM  # noqa: E402
from mulbio.models.qwen_text_decoder import (  # noqa: E402
    QwenLatentTextDecoder,
    load_qwen_note_decoder,
    save_qwen_note_decoder,
)

VOCAB = 256
LATENT = 32


def _tiny_backbone(hidden: int = 64):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    return Qwen2ForCausalLM(cfg)


def _decoder(**kw) -> QwenLatentTextDecoder:
    torch.manual_seed(0)
    params = {"latent_dim": LATENT, "num_prefix_tokens": 4, "backbone_model": _tiny_backbone()}
    params.update(kw)
    return QwenLatentTextDecoder(**params).eval()


def test_the_forward_shape_matches_the_from_scratch_decoder() -> None:
    """`(batch, seq_len + 1, vocab)`: the prefix must not leak into the shape.

    A caller slicing `logits[:, :-1]` against `token_ids` has to work the same
    whether the decoder has one conditioning position or eight.
    """
    dec = _decoder()
    ids = torch.randint(0, VOCAB, (2, 9))
    logits = dec(torch.randn(2, LATENT), ids)
    assert logits.shape == (2, 10, VOCAB)


@pytest.mark.parametrize("num_prefix", [1, 4, 16])
def test_the_shape_is_independent_of_the_prefix_length(num_prefix: int) -> None:
    dec = _decoder(num_prefix_tokens=num_prefix)
    logits = dec(torch.randn(2, LATENT), torch.randint(0, VOCAB, (2, 6)))
    assert logits.shape == (2, 7, VOCAB)


def test_generation_is_causal() -> None:
    """Changing token t must not move any logit at a position that precedes it.

    The backbone supplies the mask, but the prefix shifts every index, so this
    checks the trim lines the positions up rather than that Qwen is causal.
    """
    dec = _decoder()
    z = torch.randn(2, LATENT)
    ids = torch.randint(0, VOCAB, (2, 12))
    with torch.no_grad():
        base = dec(z, ids)
        moved = ids.clone()
        moved[:, 7] = (moved[:, 7] + 11) % VOCAB
        pert = dec(z, moved)
    delta = (base - pert).abs().amax(dim=(0, 2))
    assert float(delta[:8].max()) == 0.0, "a later token changed an earlier prediction"
    assert float(delta[8:].max()) > 0.0, "changing a token changed nothing after it"


def test_the_latent_reaches_the_output() -> None:
    """A decoder that ignores its conditioning would still train to a good loss."""
    dec = _decoder()
    ids = torch.randint(0, VOCAB, (2, 8))
    with torch.no_grad():
        a = dec(torch.randn(2, LATENT), ids)
        b = dec(torch.randn(2, LATENT), ids)
    assert (a - b).abs().mean() > 1e-4


def test_age_reaches_the_output() -> None:
    dec = _decoder()
    z, ids = torch.randn(2, LATENT), torch.randint(0, VOCAB, (2, 8))
    with torch.no_grad():
        young = dec(z, ids, age_years=torch.tensor([30.0, 30.0]))
        old = dec(z, ids, age_years=torch.tensor([88.0, 88.0]))
    assert (young - old).abs().mean() > 1e-4


def test_generate_agrees_with_forward() -> None:
    """Greedy sampling must equal an argmax rollout of `forward`.

    This is the off-by-one that made the from-scratch decoder emit every
    character twice while its training loss looked healthy.
    """
    dec = _decoder()
    z = torch.randn(1, LATENT)
    with torch.no_grad():
        sampled = dec.generate(z, max_new_tokens=6, temperature=0.0, eos_id=None)
        rolled = torch.zeros((1, 0), dtype=torch.long)
        for _ in range(6):
            nxt = dec(z, rolled)[:, -1].argmax(-1, keepdim=True)
            rolled = torch.cat([rolled, nxt], dim=1)
    assert torch.equal(sampled, rolled)


def test_a_frozen_backbone_receives_no_gradient() -> None:
    """The selling point: train ~2M projection parameters, not the whole LM."""
    dec = _decoder(freeze_backbone=True)
    dec.train()
    ids = torch.randint(0, VOCAB, (2, 8))
    dec(torch.randn(2, LATENT), ids).square().mean().backward()
    backbone_grad = sum(
        float(p.grad.abs().sum()) for p in dec.backbone.parameters() if p.grad is not None
    )
    proj_grad = sum(
        float(p.grad.abs().sum()) for p in dec.latent_proj.parameters() if p.grad is not None
    )
    assert backbone_grad == 0.0
    assert proj_grad > 0.0
    assert dec.trainable_parameters() < sum(p.numel() for p in dec.parameters())


def test_an_unfrozen_backbone_does_receive_gradient() -> None:
    """`freeze_backbone=False` must actually unfreeze, or the flag is decorative."""
    dec = _decoder(freeze_backbone=False)
    dec.train()
    dec(torch.randn(2, LATENT), torch.randint(0, VOCAB, (2, 8))).square().mean().backward()
    backbone_grad = sum(
        float(p.grad.abs().sum()) for p in dec.backbone.parameters() if p.grad is not None
    )
    assert backbone_grad > 0.0


def test_the_saved_bundle_excludes_the_backbone(tmp_path: Path) -> None:
    """Storing frozen public weights would bloat the artifact and redistribute them."""
    dec = _decoder()
    out = tmp_path / "note_decoder.pt"
    save_qwen_note_decoder(dec, out)
    blob = torch.load(out, map_location="cpu", weights_only=False)
    assert set(blob) >= {"backbone", "latent_proj", "age_proj", "latent_dim"}
    assert not any("backbone" in k for k in blob["latent_proj"])
    backbone_bytes = sum(p.numel() for p in dec.backbone.parameters()) * 4
    assert out.stat().st_size < backbone_bytes


def test_the_bundle_round_trips(tmp_path: Path) -> None:
    """Reload must reproduce the decoder exactly.

    The same backbone object is handed back deliberately: in use that is a fixed
    pretrained checkpoint, whereas a second `_tiny_backbone()` would be freshly
    randomised and the comparison would be testing the fixture, not the bundle.
    """
    dec = _decoder()
    out = tmp_path / "note_decoder.pt"
    save_qwen_note_decoder(dec, out)
    back = load_qwen_note_decoder(out, backbone_model=dec.backbone).eval()
    z, ids = torch.randn(2, LATENT), torch.randint(0, VOCAB, (2, 7))
    with torch.no_grad():
        assert torch.allclose(dec(z, ids), back(z, ids), atol=1e-6)


def test_the_round_trip_actually_restores_the_projection(tmp_path: Path) -> None:
    """Guard against the previous test passing because nothing was loaded at all."""
    dec = _decoder()
    out = tmp_path / "note_decoder.pt"
    save_qwen_note_decoder(dec, out)
    z, ids = torch.randn(2, LATENT), torch.randint(0, VOCAB, (2, 7))
    with torch.no_grad():
        want = dec(z, ids)
    torch.nn.init.normal_(dec.latent_proj[1].weight, std=1.0)
    with torch.no_grad():
        assert not torch.allclose(dec(z, ids), want, atol=1e-6)
    restored = load_qwen_note_decoder(out, backbone_model=dec.backbone).eval()
    with torch.no_grad():
        assert torch.allclose(restored(z, ids), want, atol=1e-6)


def test_a_backbone_of_the_wrong_width_is_refused(tmp_path: Path) -> None:
    """Swapping the backbone for one of another size must fail loudly.

    The projection's output is `num_prefix_tokens * hidden_size`; against a
    different hidden size it would either throw somewhere deep or, worse, happen
    to fit and mean nothing.
    """
    dec = _decoder()
    out = tmp_path / "note_decoder.pt"
    save_qwen_note_decoder(dec, out)
    with pytest.raises(ValueError, match="hidden_size"):
        load_qwen_note_decoder(out, backbone_model=_tiny_backbone(hidden=128))


def test_it_refuses_a_file_that_is_not_a_bundle(tmp_path: Path) -> None:
    bad = tmp_path / "other.pt"
    torch.save({"format": "something-else"}, bad)
    with pytest.raises(ValueError, match="not a mulbio qwen note decoder"):
        load_qwen_note_decoder(bad, backbone_model=_tiny_backbone())


def test_a_zero_length_prefix_is_rejected() -> None:
    with pytest.raises(ValueError, match="num_prefix_tokens"):
        _decoder(num_prefix_tokens=0)


def test_generate_refuses_a_batch() -> None:
    """Sampling one note at a time is the contract; a silent truncation is not."""
    dec = _decoder()
    with pytest.raises(ValueError, match="one latent at a time"):
        dec.generate(torch.randn(3, LATENT), max_new_tokens=2)


def test_the_default_latent_width_is_the_shared_one() -> None:
    """Widening the representation must move this decoder with it."""
    import inspect

    got = inspect.signature(QwenLatentTextDecoder).parameters["latent_dim"].default
    assert got == DEFAULT_LATENT_DIM


@pytest.mark.parametrize("width", [16, 32, 64])
def test_it_accepts_any_latent_width(width: int) -> None:
    dec = _decoder(latent_dim=width)
    logits = dec(torch.randn(2, width), torch.randint(0, VOCAB, (2, 5)))
    assert logits.shape == (2, 6, VOCAB)
