"""The stage-A compressor must keep the latent SPATIAL, and stay unconditional.

`ImagingLatentCVAE` compresses a volume to a vector -- 288 numbers at the defaults,
7,282:1 at 128^3 -- and that ceiling is invisible when fitting one subject because the
decoder's weights memorise it. It appears as the cohort grows. These tests pin the two
properties that make the spatial autoencoder a different proposition: a latent that
scales with the volume, and no conditioning to lean on.
"""

from __future__ import annotations

import pytest
import torch

from mulbio.models.spatial_autoencoder import ImagingSpatialAutoencoder


def ae(**kw) -> ImagingSpatialAutoencoder:
    torch.manual_seed(0)
    return ImagingSpatialAutoencoder(spatial_dims=3, base_ch=8, **kw)


def test_latent_is_spatial_not_a_vector() -> None:
    m = ae()
    out = m(torch.randn(2, 1, 32, 32, 32))
    assert (
        out.latent.dim() == 5
    ), f"latent is {out.latent.dim()}-D, expected (B, C, D, H, W)"
    assert tuple(out.latent.shape[1:]) == (4, 8, 8, 8)


def test_latent_grows_with_the_volume() -> None:
    """A vector bottleneck does not; that is the whole difference."""
    m = ae()
    small = m(torch.randn(1, 1, 16, 16, 16)).latent.numel()
    large = m(torch.randn(1, 1, 32, 32, 32)).latent.numel()
    assert large == small * 8, f"latent did not scale with volume: {small} -> {large}"


def test_compression_is_in_the_latent_diffusion_range() -> None:
    m = ae()
    ratio = m.compression_ratio((128, 128, 128))
    assert 8 <= ratio <= 32, f"compression {ratio}:1 is outside the usual 3D LDM range"
    cvae_ratio = 128**3 / (256 + 32)
    assert ratio < cvae_ratio / 100, "no meaningful capacity gain over the vector CVAE"


def test_it_takes_no_conditioning() -> None:
    """Stage A must not see `z_jepa`: an autoencoder handed the condition can lean on
    it instead of learning to compress, which flatters reconstruction and wrecks
    sampling."""
    import inspect

    params = set(inspect.signature(ImagingSpatialAutoencoder.forward).parameters)
    assert not params & {
        "z_jepa",
        "z",
        "cond",
        "condition",
    }, f"forward takes a conditioning argument: {sorted(params)}"


def test_kl_is_a_regulariser_not_a_prior() -> None:
    assert ae().kl_weight <= 1e-4, "KL weight is VAE-scale; stage A is a compressor"


def test_reconstruction_matches_input_shape() -> None:
    for grid in (16, 32):
        out = ae()(torch.randn(1, 1, grid, grid, grid))
        assert out.reconstruction.shape == (1, 1, grid, grid, grid)


def test_encode_returns_the_mean_by_default() -> None:
    m = ae().eval()
    v = torch.randn(1, 1, 16, 16, 16)
    with torch.no_grad():
        a, b = m.encode(v), m.encode(v)
    assert torch.equal(
        a, b
    ), "encode() is stochastic by default; stage B needs the mean"


def test_encode_can_sample() -> None:
    m = ae().eval()
    v = torch.randn(1, 1, 16, 16, 16)
    torch.manual_seed(1)
    with torch.no_grad():
        a = m.encode(v, sample=True)
        b = m.encode(v, sample=True)
    assert not torch.equal(a, b), "sample=True did not draw from the posterior"


def test_round_trip_through_encode_decode() -> None:
    m = ae().eval()
    v = torch.randn(1, 1, 16, 16, 16)
    with torch.no_grad():
        assert m.decode(m.encode(v)).shape == v.shape


def test_a_volume_that_does_not_divide_is_rejected_clearly() -> None:
    with pytest.raises(ValueError, match="divide by downsample_factor"):
        ae().latent_shape((30, 32, 32))


def test_downsample_factor_must_be_a_power_of_two() -> None:
    with pytest.raises(ValueError, match="power of two"):
        ImagingSpatialAutoencoder(downsample_factor=3, ch_mult=(1,))


def test_ch_mult_must_match_the_stage_count() -> None:
    with pytest.raises(ValueError, match="needs 3 stage"):
        ImagingSpatialAutoencoder(downsample_factor=8, ch_mult=(1, 2))


def test_gradients_reach_both_halves() -> None:
    m = ae()
    m(torch.randn(2, 1, 16, 16, 16)).loss.backward()
    enc = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in m.encoder.parameters()
    )
    dec = any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in m.decoder.parameters()
    )
    assert enc and dec, f"gradient reached encoder={enc} decoder={dec}"


def test_groupnorm_never_errors_on_odd_widths() -> None:
    for ch in (1, 3, 5, 7, 12):
        m = ImagingSpatialAutoencoder(spatial_dims=3, base_ch=ch, latent_channels=2)
        assert m(torch.randn(1, 1, 16, 16, 16)).loss.isfinite()


def test_two_dimensional_volumes_work() -> None:
    m = ImagingSpatialAutoencoder(spatial_dims=2, base_ch=8)
    assert m(torch.randn(2, 1, 32, 32)).reconstruction.shape == (2, 1, 32, 32)
