"""The fusion residual must be carried on the attention output, not on the mean.

`ModalityFusionBlock` used to return `mean_fallback + proj_out(pooled)`. Because
`proj_out`'s final Linear is zero-initialised, that made the block bit-identical to
an unweighted mean at initialisation and left the attention with exactly zero
gradient on the first step. The practical cost was that fusion diluted a high-SNR
modality with low-SNR ones instead of selecting between them.

These tests fail if that residual base is ever restored.
"""

from __future__ import annotations

import torch

from mulbio.eval.clinical import linear_probe
from mulbio.models.fusion import ModalityFusionBlock

MODS = ("im", "ehr_tab", "note", "gen")
D = 64


def block(seed: int = 0) -> ModalityFusionBlock:
    torch.manual_seed(seed)
    return ModalityFusionBlock(modalities=MODS, latent_dim=D, num_heads=8)


def token_mean(
    f: ModalityFusionBlock, latents: dict[str, torch.Tensor]
) -> torch.Tensor:
    """The unweighted mean of the normalised tokens -- the old residual base."""
    toks = torch.stack([f.norm_in(latents[m] + f.mod_emb[m]) for m in f.modalities], 1)
    return toks.mean(1)


def planted(n: int = 500) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """One high-SNR modality and three noisy ones, the situation that exposed this."""
    g = torch.Generator().manual_seed(0)
    y = torch.randn(n, generator=g)
    latents = {
        "im": torch.cat(
            [y.unsqueeze(1).repeat(1, 8), 0.3 * torch.randn(n, D - 8, generator=g)], 1
        ),
        "ehr_tab": torch.cat(
            [
                y.unsqueeze(1).repeat(1, 2) + 1.5 * torch.randn(n, 2, generator=g),
                torch.randn(n, D - 2, generator=g),
            ],
            1,
        ),
        "note": torch.randn(n, D, generator=g),
        "gen": torch.randn(n, D, generator=g),
    }
    return latents, y


def test_output_is_not_the_plain_mean_at_initialisation() -> None:
    f = block().eval()
    latents, _ = planted(64)
    with torch.no_grad():
        out = f(latents)
    assert not torch.allclose(out, token_mean(f, latents), atol=1e-6), (
        "fusion is bit-identical to an unweighted mean at init; the residual base "
        "has been moved back onto mean_fallback"
    )


def test_attention_receives_gradient_on_the_first_step() -> None:
    f = block()
    latents, _ = planted(32)
    torch.nn.functional.mse_loss(f(latents), torch.zeros(32, D)).backward()
    grad = (
        sum(
            p.grad.norm().item() ** 2 for p in f.attn.parameters() if p.grad is not None
        )
        ** 0.5
    )
    assert grad > 0.0, (
        "the attention got zero gradient at init, so it cannot begin learning until "
        "proj_out moves off zero; the residual is not on the attention path"
    )


def test_attention_weights_change_the_output() -> None:
    f = block().eval()
    latents, _ = planted(64)
    with torch.no_grad():
        before = f(latents).clone()
        f.attn.in_proj_weight.add_(torch.randn_like(f.attn.in_proj_weight) * 0.5)
        after = f(latents)
    assert (after - before).norm().item() > 1e-3, "attention is inert"


def test_nan_repair_still_works() -> None:
    """`pooled` carries the NaN repair, so moving the residual must not lose it."""
    f = block().eval()
    latents, _ = planted(16)
    masks = {m: torch.zeros(16) for m in MODS}  # every modality absent
    with torch.no_grad():
        out = f(latents, masks=masks)
    assert torch.isfinite(out).all(), "all-missing rows produced non-finite output"


def test_a_missing_modality_is_excluded() -> None:
    f = block().eval()
    latents, _ = planted(16)
    masks = {
        "im": torch.ones(16),
        "ehr_tab": torch.ones(16),
        "note": torch.zeros(16),
        "gen": torch.zeros(16),
    }
    with torch.no_grad():
        a = f(latents, masks=masks)
        latents["note"] = latents["note"] * 100.0  # masked out, must not matter
        b = f(latents, masks=masks)
    assert torch.allclose(
        a, b, atol=1e-5
    ), "a masked-out modality still moved the output"


def test_fusion_is_not_structurally_capped_by_the_mean() -> None:
    """The mean of one strong and three weak modalities scores well below the strong
    one. Fusion must at least be free to do better than that; before the fix its
    output *was* that mean, so it could not."""
    f = block().eval()
    latents, y = planted()
    tr, te = torch.arange(0, 350), torch.arange(350, 500)
    score = lambda z: linear_probe(z[tr], y[tr], z[te], y[te]).r2  # noqa: E731
    best_single = max(score(z) for z in latents.values())
    mean_score = score(token_mean(f, latents))
    assert best_single - mean_score > 0.1, "fixture no longer exhibits mean dilution"
    with torch.no_grad():
        assert not torch.allclose(f(latents), token_mean(f, latents), atol=1e-6)
