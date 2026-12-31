"""`GenomicJEPA.pooled_embedding` must be variance-floored on every code path.

The floor used to sit inside the `else` of `if self.good_view_weight > 0.0`, and
`good_view_weight` defaults to 0.5 -- so on the DEFAULT path the pooled embedding,
which every downstream consumer reads, had no floor at all. `GoodViewHead` applies
VICReg to its own projection, not to `pooled`.

The consequence is a scale problem rather than an information one, and it bites
downstream: `ModalityFusionBlock` mixes modalities in their own scale, so a trunk
whose output barely varies across subjects contributes almost nothing to the fused
latent however informative its variation is. Measured on the synthetic build, `gen`
supplied 0.00% of across-subject latent variance and shuffling it moved the fused
latent by 0.0010 against imaging's 1.0260 -- while being the single most informative
modality for the genetic factor (R^2 +0.729 against imaging's +0.194).

These tests assert the structural property (the floor is applied on both paths),
not a numeric threshold: the achieved variance is seed-dependent, and a tuned
weight measured well on one seed and badly across three.
"""

from __future__ import annotations

import torch

import mulbio.models.genomic_jepa as gj


def _model(good_view_weight: float) -> gj.GenomicJEPA:
    torch.manual_seed(0)
    return gj.GenomicJEPA(
        embed_dim=32,
        block_size=16,
        num_heads=4,
        depth=2,
        predictor_depth=1,
        vocab_size=256,
        ntv3_dim=8,
        good_view_weight=good_view_weight,
    )


def _inputs(n: int = 16, v: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    pos = torch.cumsum(torch.randint(10, 100, (1, v), generator=g), dim=1).repeat(n, 1)
    dos = torch.randint(0, 3, (n, v), generator=g).float()
    return pos, dos


def _floor_calls(good_view_weight: float, monkeypatch) -> list[torch.Tensor]:
    seen: list[torch.Tensor] = []
    real = gj.vicreg_variance_floor

    def spy(embeddings, *a, **k):
        seen.append(embeddings)
        return real(embeddings, *a, **k)

    monkeypatch.setattr(gj, "vicreg_variance_floor", spy)
    m = _model(good_view_weight)
    m.train()
    pos, dos = _inputs()
    m.forward_jepa(pos, dos, mask_ratio=0.25)
    return seen


def test_floor_is_applied_on_the_default_good_views_path(monkeypatch) -> None:
    """good_view_weight defaults to 0.5, so this is the path real training takes."""
    assert _model(0.5).good_view_weight > 0.0, "fixture no longer exercises the branch"
    assert _floor_calls(0.5, monkeypatch), (
        "pooled embedding is not variance-floored when good views are active; the "
        "floor has been moved back inside the else branch"
    )


def test_floor_is_applied_without_good_views(monkeypatch) -> None:
    assert _floor_calls(0.0, monkeypatch), "pooled embedding is not variance-floored"


def test_the_floor_sees_the_pooled_embedding_itself(monkeypatch) -> None:
    """Flooring a projection of `pooled` would not constrain what consumers read."""
    m = _model(0.5)
    m.train()
    pos, dos = _inputs()
    seen = _floor_calls(0.5, monkeypatch)
    out = m.forward_jepa(pos, dos, mask_ratio=0.25)
    assert any(t.shape == out.pooled_embedding.shape for t in seen), (
        f"floor was applied to {[tuple(t.shape) for t in seen]}, none matching the "
        f"pooled embedding {tuple(out.pooled_embedding.shape)}"
    )


def test_the_other_trunks_floor_unconditionally() -> None:
    """Imaging and EHR never had this branch; guard against one being introduced."""
    import pathlib

    for name in ("imaging_jepa", "ehr_jepa"):
        src = pathlib.Path(f"src/mulbio/models/{name}.py").read_text()
        assert "vicreg_variance_floor(pooled)" in src, f"{name} lost its variance floor"
