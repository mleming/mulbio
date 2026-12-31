"""
The opt-in pretrained `ehr_txt` trunk.

The structural risk is not that the pretrained path fails loudly - it is that it
works while quietly costing twice the memory (the EMA target is built with
copy.deepcopy, which would duplicate a ~110M-param frozen backbone) or while
leaking gradients into weights that are supposed to be frozen. These tests pin
both, plus the backward-compatible default.

A stub backbone stands in for Bio_ClinicalBERT so none of this needs the network.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.text_encoder import MissingTextDependency, PretrainedTextEmbedder

VOCAB, HID, DIM = 256, 64, 32


class StubBackbone(nn.Module):
    """Same call contract as an HF encoder: (input_ids, attention_mask) -> last_hidden_state."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, HID)
        self.lin = nn.Linear(HID, HID)

    def forward(self, input_ids=None, attention_mask=None):  # type: ignore[no-untyped-def]
        class _Out:
            pass

        out = _Out()
        out.last_hidden_state = self.lin(self.emb(input_ids))
        return out


def _embedder(trainable: bool = False) -> PretrainedTextEmbedder:
    return PretrainedTextEmbedder(
        "stub/clinical",
        embed_dim=DIM,
        trainable=trainable,
        backbone=StubBackbone(),
        hidden_size=HID,
    )


def _batch(b: int = 4, length: int = 12):
    return (
        torch.randint(1, VOCAB, (b, length)),
        torch.rand(b, length),
        torch.arange(float(length)).expand(b, -1).contiguous(),
    )


def test_default_is_still_the_from_scratch_trunk() -> None:
    """Existing configs and checkpoints must be unaffected."""
    m = EHRJEPA(vocab_size=VOCAB, embed_dim=DIM, num_heads=2, depth=2)
    assert m.text_embedder is None
    c, v, t = _batch()
    assert m.encode(c, v, t).shape == (4, DIM)


def test_pretrained_trunk_produces_the_same_shapes() -> None:
    m = EHRJEPA(
        vocab_size=VOCAB, embed_dim=DIM, num_heads=2, depth=2, text_embedder=_embedder()
    )
    c, v, t = _batch()
    assert m.encode(c, v, t).shape == (4, DIM)
    assert m.forward_jepa(c, v, t).loss.ndim == 0


def test_ema_target_does_not_duplicate_the_frozen_backbone() -> None:
    """
    The whole reason the trunk is owned by EHRJEPA rather than by context_encoder.
    If it moves inside the encoder, clone_as_ema_target deep-copies it and this fails.
    """
    emb = _embedder()
    m = EHRJEPA(
        vocab_size=VOCAB, embed_dim=DIM, num_heads=2, depth=2, text_embedder=emb
    )

    # Count backbone INSTANCES, not parameter ids: a deepcopy produces new tensors
    # with new ids, so identity-of-parameters cannot see the duplicate at all.
    instances = sum(1 for mod in m.modules() if isinstance(mod, StubBackbone))
    assert (
        instances == 1
    ), f"backbone instantiated {instances} times in the model - duplicated"

    # Second check on the arithmetic: the trunk model should exceed the plain one by
    # exactly one backbone plus the projection, not two backbones.
    plain = EHRJEPA(vocab_size=VOCAB, embed_dim=DIM, num_heads=2, depth=2)
    backbone_n = sum(p.numel() for p in emb.backbone.parameters())
    proj_n = sum(p.numel() for p in emb.proj.parameters())
    delta = sum(p.numel() for p in m.parameters()) - sum(
        p.numel() for p in plain.parameters()
    )
    assert delta == backbone_n + proj_n, (
        f"model grew by {delta}, expected {backbone_n + proj_n} "
        f"(one backbone {backbone_n} + projection {proj_n})"
    )


def test_frozen_backbone_receives_no_gradients() -> None:
    emb = _embedder(trainable=False)
    m = EHRJEPA(
        vocab_size=VOCAB, embed_dim=DIM, num_heads=2, depth=2, text_embedder=emb
    )
    m.train()
    c, v, t = _batch()
    m.forward_jepa(c, v, t).loss.backward()
    assert all(
        p.grad is None for p in emb.backbone.parameters()
    ), "gradient leaked into frozen trunk"
    assert emb.proj.weight.grad is not None, "the trainable projection got no gradient"


def test_frozen_backbone_stays_in_eval_mode() -> None:
    """Otherwise the backbone's dropout perturbs the EMA targets."""
    emb = _embedder(trainable=False)
    m = EHRJEPA(
        vocab_size=VOCAB, embed_dim=DIM, num_heads=2, depth=2, text_embedder=emb
    )
    m.train()
    assert not emb.backbone.training


def test_trainable_backbone_does_receive_gradients() -> None:
    emb = _embedder(trainable=True)
    m = EHRJEPA(
        vocab_size=VOCAB, embed_dim=DIM, num_heads=2, depth=2, text_embedder=emb
    )
    m.train()
    c, v, t = _batch()
    m.forward_jepa(c, v, t).loss.backward()
    assert any(p.grad is not None for p in emb.backbone.parameters())


def test_pretrained_embeddings_actually_reach_the_encoder() -> None:
    """
    Guards against the wiring silently falling back to the lookup table: changing
    the backbone's weights must change the model's output.
    """
    emb = _embedder()
    m = EHRJEPA(
        vocab_size=VOCAB, embed_dim=DIM, num_heads=2, depth=2, text_embedder=emb
    )
    m.eval()
    c, v, t = _batch()
    with torch.no_grad():
        before = m.encode(c, v, t).clone()
        for p in emb.backbone.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        after = m.encode(c, v, t)
    assert not torch.allclose(
        before, after
    ), "backbone weights do not affect the output"


def test_missing_transformers_names_both_remedies() -> None:
    import builtins

    real = builtins.__import__

    def blocked(name, *a, **k):  # type: ignore[no-untyped-def]
        if name == "transformers" or name.startswith("transformers."):
            raise ImportError("No module named 'transformers'")
        return real(name, *a, **k)

    builtins.__import__ = blocked
    try:
        with pytest.raises(MissingTextDependency) as excinfo:
            PretrainedTextEmbedder("emilyalsentzer/Bio_ClinicalBERT", embed_dim=DIM)
    finally:
        builtins.__import__ = real
    msg = str(excinfo.value)
    assert 'pip install "mulbio[text]"' in msg
    assert "model.text_encoder" in msg
