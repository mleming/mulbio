"""Unit tests for the three modality JEPAs, common latent space Z, and survival head."""

from __future__ import annotations

import torch

from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.heads import CensoredSurvivalHead
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.models.latent_space import SharedLatentSpace
from mulbio.training.loops import cosine_ema_momentum, train_genomic_jepa_step


def test_modality_jepas_forward_and_ema() -> None:
    bsz = 3
    g_model = GenomicJEPA(embed_dim=64, block_size=32, depth=1)
    pos = torch.arange(0, 128).unsqueeze(0).expand(bsz, -1) * 50
    dos = torch.randint(0, 3, (bsz, 128)).float()
    g_out = g_model.forward_jepa(pos, dos)
    assert g_out.pooled_embedding.shape == (bsz, 64)
    assert g_out.loss.ndim == 0

    i_model = ImagingJEPA(in_channels=1, patch_size=4, embed_dim=64, depth=1)
    vol = torch.randn(bsz, 1, 8, 8, 8)
    i_out = i_model.forward_jepa(vol)
    assert i_out.pooled_embedding.shape == (bsz, 64)

    e_model = EHRJEPA(vocab_size=128, embed_dim=64, depth=1)
    codes = torch.randint(1, 100, (bsz, 16))
    vals = torch.randn(bsz, 16)
    times = torch.linspace(0, 48, 16).unsqueeze(0).expand(bsz, -1)
    e_out = e_model.forward_jepa(codes, vals, times)
    assert e_out.pooled_embedding.shape == (bsz, 64)


def test_shared_latent_space_missing_modalities_and_survival() -> None:
    shared = SharedLatentSpace(
        genomic_dim=64, imaging_dim=64, ehr_dim=64, shared_dim=64
    )
    z_g = torch.randn(4, 64)
    z_e = torch.randn(4, 64)

    # Fuse with imaging missing
    z_fused = shared.fuse(z_genomic=z_g, z_imaging=None, z_ehr=z_e)
    assert z_fused.shape == (4, 64)
    norms = torch.linalg.norm(z_fused, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Fit manifold & verify Mahalanobis reality check
    ref_bank = torch.randn(32, 64)
    shared.fit_manifold_distribution(ref_bank)
    z_roll = shared.rollout_trajectory(z_fused, horizon_months=12.0)
    m_res = shared.mahalanobis_check(z_roll, threshold=50.0)
    assert m_res.distance.shape == (4,)

    # Censored survival NLL & monotonic survival curve
    head = CensoredSurvivalHead(latent_dim=64, num_bins=8)
    pred = head(z_roll)
    assert pred["survival"].shape == (4, 8)
    diffs = pred["survival"][:, 1:] - pred["survival"][:, :-1]
    assert float(diffs.max().item()) <= 1e-6  # Survival S(t) is non-increasing

    nll = head.negative_log_likelihood(
        z_roll,
        time_bins=torch.tensor([1, 3, 5, 7]),
        events=torch.tensor([1, 0, 1, 0]),
    )
    assert float(nll.item()) > 0.0


def test_training_step_and_ema_schedule() -> None:
    model = GenomicJEPA(embed_dim=32, block_size=16, depth=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    pos = torch.arange(0, 64).unsqueeze(0).expand(2, -1) * 100
    dos = torch.randint(0, 3, (2, 64)).float()
    mom = cosine_ema_momentum(step=5, max_steps=10, base_momentum=0.99)
    assert 0.99 <= mom <= 1.0
    loss_val = train_genomic_jepa_step(model, opt, pos, dos, ema_momentum=mom)
    assert loss_val >= 0.0
