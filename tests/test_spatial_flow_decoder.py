"""Unit tests for Stage-3A sharpness losses & Stage-3B `SpatialLatentRectifiedFlow`."""

from __future__ import annotations

import torch

from mulbio.models.spatial_autoencoder import (
    ImagingSpatialAutoencoder,
    SpatialPatchDiscriminator,
    SpatialSharpnessLoss,
    hinge_d_loss,
    hinge_g_loss,
)
from mulbio.models.spatial_flow_decoder import (
    RectifiedFlowUNet,
    SpatialLatentRectifiedFlow,
)


def _tiny_flow_3d(**kw) -> SpatialLatentRectifiedFlow:
    torch.manual_seed(0)
    ae = ImagingSpatialAutoencoder(
        spatial_dims=3,
        in_channels=1,
        latent_channels=4,
        downsample_factor=4,
        base_ch=8,
        ch_mult=(1, 2),
    )
    return SpatialLatentRectifiedFlow(
        spatial_ae=ae,
        spatial_dims=3,
        base_grid=16,
        jepa_dim=32,
        nuisance_dim=16,
        unet_base_ch=16,
        unet_ch_mult=(1, 2),
        num_res_blocks=1,
        attn_resolutions=(2,),
        num_heads=4,
        default_sample_steps=4,
        **kw,
    )


def _tiny_flow_2d(**kw) -> SpatialLatentRectifiedFlow:
    torch.manual_seed(0)
    ae = ImagingSpatialAutoencoder(
        spatial_dims=2,
        in_channels=1,
        latent_channels=4,
        downsample_factor=4,
        base_ch=8,
        ch_mult=(1, 2),
    )
    return SpatialLatentRectifiedFlow(
        spatial_ae=ae,
        spatial_dims=2,
        base_grid=32,
        jepa_dim=32,
        nuisance_dim=16,
        unet_base_ch=16,
        unet_ch_mult=(1, 2),
        num_res_blocks=1,
        attn_resolutions=(4,),
        num_heads=4,
        default_sample_steps=4,
        **kw,
    )


def test_flow_3d_forward_and_strict_jepa_and_ae_isolation() -> None:
    """`z_jepa` and `spatial_ae` must never receive gradients from Stage-3B flow training."""
    flow = _tiny_flow_3d()
    flow.train()
    assert (
        not flow.spatial_ae.training
    ), "spatial_ae must remain in eval() during Stage-3B training"

    vol = torch.randn(2, 1, 16, 16, 16)
    z_jepa = torch.randn(2, 32, requires_grad=True)
    out = flow.forward_flow(vol, z_jepa)
    assert out.loss.isfinite()
    out.loss.backward()

    assert z_jepa.grad is None, "generative flow gradient leaked into z_jepa"
    ae_grads = [p.grad for p in flow.spatial_ae.parameters() if p.grad is not None]
    assert (
        not ae_grads
    ), "generative flow gradient leaked into frozen Stage-3A spatial_ae"
    unet_grads = [
        p.grad
        for p in flow.velocity_net.parameters()
        if p.grad is not None and p.grad.abs().sum() > 0
    ]
    assert unet_grads, "no gradients reached velocity_net"


def test_flow_2d_chest_forward_and_sample() -> None:
    flow = _tiny_flow_2d()
    vol = torch.randn(2, 1, 32, 32)
    z = torch.randn(2, 32)
    out = flow.forward_flow(vol, z)
    assert out.loss.isfinite()
    sampled = flow.sample(z, num_steps=3, guidance_scale=1.5)
    assert sampled.shape == (2, 1, 32, 32)


def test_fixed_vector_u_matches_pipeline_contract_and_exact_age_plus_zero() -> None:
    flow = _tiny_flow_3d().eval()
    z = torch.randn(2, 32)
    u_zero = torch.zeros(2, flow.nuisance_dim)

    x0 = flow._resolve_initial_noise(2, z.device, z.dtype, u=u_zero, temperature=1.0)
    assert (
        x0.std().item() > 0.8
    ), f"u=0 collapsed initial spatial noise std to {x0.std().item()}"

    v1 = flow.sample(z, u=u_zero, num_steps=4, solver="midpoint")
    v2 = flow.sample(z.clone(), u=u_zero, num_steps=4, solver="midpoint")
    assert torch.equal(v1, v2), "fixed u failed deterministic `age + 0` identity"

    opt = torch.optim.AdamW(flow.velocity_net.parameters(), lr=1e-2)
    flow.train()
    for _ in range(2):
        opt.zero_grad()
        flow.forward_flow(torch.randn(2, 1, 16, 16, 16), z).loss.backward()
        opt.step()
    flow.eval()

    va = flow.sample(z, u=torch.randn(2, flow.nuisance_dim), num_steps=3)
    vb = flow.sample(z, u=torch.randn(2, flow.nuisance_dim), num_steps=3)
    assert not torch.allclose(
        va, vb
    ), "distinct vector nuisance u produced identical volumes"


def test_fused_cfg_pair_matches_separate_passes() -> None:
    unet = RectifiedFlowUNet(
        spatial_dims=3,
        in_channels=4,
        conditioning_dim=32,
        base_ch=16,
        ch_mult=(1, 2),
        num_res_blocks=1,
        attn_resolutions=(2,),
        input_spatial_size=4,
    ).eval()
    torch.nn.init.normal_(unet.out_conv.weight, std=0.05)

    x = torch.randn(2, 4, 4, 4, 4)
    tau = torch.tensor([0.25, 0.75])
    z = torch.randn(2, 32)
    with torch.no_grad():
        vc_fused, vu_fused = unet.forward_cfg_pair(x, tau, z)
        vc_sep = unet(x, tau, z, force_uncond=False, apply_cfg_drop=False)
        vu_sep = unet(x, tau, None, force_uncond=True, apply_cfg_drop=False)
    assert torch.allclose(vc_fused, vc_sep, atol=1e-5)
    assert torch.allclose(vu_fused, vu_sep, atol=1e-5)


def test_velocity_loss_decreases_on_planted_target() -> None:
    torch.manual_seed(7)
    flow = _tiny_flow_3d(cfg_drop_prob=0.0, time_sampling="uniform")
    vol = torch.ones(2, 1, 16, 16, 16) * 0.5
    z = torch.randn(2, 32)
    flow.calibrate_latent_stats(vol + 0.2 * torch.randn_like(vol))

    opt = torch.optim.AdamW(flow.velocity_net.parameters(), lr=3e-3)
    losses = []
    for _ in range(25):
        opt.zero_grad()
        torch.manual_seed(11)
        out = flow.forward_flow(vol, z)
        out.loss.backward()
        opt.step()
        losses.append(out.loss.item())
    assert losses[-1] < losses[0] * 0.25


def test_stage3a_sharpness_loss_and_patch_discriminator_2d_and_3d() -> None:
    for s_dims, shape in ((3, (2, 1, 16, 16, 16)), (2, (2, 1, 32, 32))):
        sharp = SpatialSharpnessLoss(slices_per_axis=4)
        disc = SpatialPatchDiscriminator(spatial_dims=s_dims, in_channels=1, base_ch=16)

        target = torch.randn(shape)
        recon = (target * 0.8).detach().requires_grad_(True)
        sh_out = sharp(recon, target)
        assert (
            sh_out.loss.isfinite()
            and sh_out.perceptual_loss > 0
            and sh_out.grad_loss > 0
        )

        g_loss = sh_out.loss + 0.05 * hinge_g_loss(disc(recon))
        g_loss.backward()
        assert recon.grad is not None and recon.grad.abs().sum() > 0

        d_loss = hinge_d_loss(disc(target), disc(recon.detach()))
        assert d_loss.isfinite() and d_loss.item() > 0
