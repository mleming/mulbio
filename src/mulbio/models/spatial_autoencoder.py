"""Stage-A compressor for a latent-diffusion / rectified-flow imaging head: a SPATIAL latent.

`ImagingLatentCVAE` compresses a whole volume to a vector: its bottleneck is
`Linear(jepa_dim + nuisance_dim, flat_dim)`, so the entire latent is
`jepa_dim + nuisance_dim` numbers -- 288 at the defaults, against 2,097,152 voxels at
128^3. That is 7,282:1. A 3D medical latent-diffusion autoencoder is nearer 16:1.

The cost is not visible when fitting one subject, because the decoder's own weights
memorise it. It appears as subjects multiply and per-subject detail has to travel
through the bottleneck. Measured on planted phantoms at 32^3, one shared decoder:

    subjects   PSNR    detail amplitude kept
           1   37.7dB                  98.5%
           4   32.8dB                  90.2%
          16   27.5dB                  75.3%

Widening the vector does not help: at the real configured size, going from 80 numbers
to 2,112 (26x the capacity, 5x the parameters) moved held-out PSNR 27.9 -> 26.7 dB,
monotonically WORSE, with detail retention unchanged at every scale. The problem is
the bottleneck's shape, not its size -- a dense latent-to-grid map learns every
spatial position independently, where a convolutional decoder shares weights across
them. Matching this module's capacity with a wider vector would also cost about 4.3
billion parameters in `dec_fc` alone, against ~1.5M for all of this one.

So raising `base_grid` to the stored 128^3 gave the old decoder a canvas it had no
information to paint on. This module keeps the latent SPATIAL -- `(C, D/f, H/f, W/f)`
-- which at the defaults is 32^3 x 4 = 131,072 numbers, about 455x the capacity, and
is the standard stage-A arrangement for latent diffusion and rectified flow.

Two deliberate differences from `ImagingLatentCVAE`:

* **Unconditional.** It takes no `z_jepa`. In a latent-diffusion / rectified-flow
  pipeline the conditioning belongs to stage B; an autoencoder that is handed the
  condition can lean on it instead of learning to compress, which is precisely how a
  reconstruction number comes out flattering and a sample comes out wrong.
* **Barely regularised.** `kl_weight` defaults to 1e-6, not a VAE's ~1. Stage A is a
  compressor; the prior is the stage-B flow model's job.

Companion sharpness modules (`SpatialSharpnessLoss` and `SpatialPatchDiscriminator`)
supply the 2.5D multi-planar perceptual, 3D finite-difference edge, multi-scale
frequency band, and spectral-norm PatchGAN hinge objectives needed to keep cortical
sulci sharp at cohort scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

__all__ = [
    "ImagingSpatialAutoencoder",
    "SharpnessLossOutput",
    "Slice25DPerceptualLoss",
    "SpatialAEOutput",
    "SpatialPatchDiscriminator",
    "SpatialSharpnessLoss",
    "hinge_d_loss",
    "infer_spatial_autoencoder_from_state_dict",
    "hinge_g_loss",
    "spatial_gradient_loss",
]


@dataclass
class SpatialAEOutput:
    loss: torch.Tensor
    recon_loss: torch.Tensor
    kl_loss: torch.Tensor
    reconstruction: torch.Tensor
    latent: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor


@dataclass
class SharpnessLossOutput:
    loss: torch.Tensor
    l1_loss: torch.Tensor
    mse_loss: torch.Tensor
    grad_loss: torch.Tensor
    perceptual_loss: torch.Tensor
    band_loss: torch.Tensor


def _groups(channels: int, want: int = 8) -> int:
    """Largest divisor of `channels` not exceeding `want`, so GroupNorm never errors."""
    for g in range(min(want, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, conv: type[nn.Module]) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_ch), in_ch)
        self.conv1 = conv(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.conv2 = conv(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = (
            conv(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ImagingSpatialAutoencoder(nn.Module):
    """Volume -> spatial latent -> volume, with no conditioning.

    `downsample_factor` is per spatial dimension and must be a power of two; at the
    default 4 a 128^3 volume becomes a 32^3 latent with `latent_channels` channels.
    """

    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 1,
        latent_channels: int = 4,
        downsample_factor: int = 4,
        base_ch: int = 32,
        ch_mult: tuple[int, ...] = (1, 2),
        kl_weight: float = 1e-6,
    ) -> None:
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError(f"spatial_dims must be 2 or 3, got {spatial_dims}")
        if downsample_factor < 1 or (downsample_factor & (downsample_factor - 1)) != 0:
            raise ValueError(
                f"downsample_factor must be a power of two, got {downsample_factor}"
            )
        stages = downsample_factor.bit_length() - 1
        if len(ch_mult) != stages:
            raise ValueError(
                f"downsample_factor {downsample_factor} needs {stages} stage(s), "
                f"but ch_mult has {len(ch_mult)}"
            )
        self.spatial_dims = spatial_dims
        self.in_channels = int(in_channels)
        self.latent_channels = int(latent_channels)
        self.downsample_factor = int(downsample_factor)
        self.base_ch = int(base_ch)
        self.ch_mult = tuple(int(m) for m in ch_mult)
        self.kl_weight = float(kl_weight)

        conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self._conv = conv

        enc: list[nn.Module] = [conv(in_channels, base_ch, kernel_size=3, padding=1)]
        ch = base_ch
        for mult in ch_mult:
            out = base_ch * mult
            enc.append(_ResBlock(ch, out, conv))
            enc.append(conv(out, out, kernel_size=4, stride=2, padding=1))
            ch = out
        enc.append(_ResBlock(ch, ch, conv))
        enc.append(nn.GroupNorm(_groups(ch), ch))
        enc.append(nn.SiLU())
        enc.append(conv(ch, 2 * latent_channels, kernel_size=3, padding=1))
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = [
            conv(latent_channels, ch, kernel_size=3, padding=1),
            _ResBlock(ch, ch, conv),
        ]
        for mult in reversed(ch_mult):
            out = base_ch * mult
            dec.append(nn.Upsample(scale_factor=2, mode="nearest"))
            dec.append(conv(ch, out, kernel_size=3, padding=1))
            dec.append(_ResBlock(out, out, conv))
            ch = out
        dec.append(nn.GroupNorm(_groups(ch), ch))
        dec.append(nn.SiLU())
        dec.append(conv(ch, in_channels, kernel_size=3, padding=1))
        self.decoder = nn.Sequential(*dec)

    def latent_shape(self, volume_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Latent shape for a spatial `volume_shape`, e.g. `(128, 128, 128)`."""
        if len(volume_shape) != self.spatial_dims:
            raise ValueError(
                f"expected {self.spatial_dims} spatial dims, got {len(volume_shape)}"
            )
        bad = [s for s in volume_shape if s % self.downsample_factor]
        if bad:
            raise ValueError(
                f"every spatial dim must divide by downsample_factor "
                f"{self.downsample_factor}; {volume_shape} does not"
            )
        return (
            self.latent_channels,
            *(s // self.downsample_factor for s in volume_shape),
        )

    def compression_ratio(self, volume_shape: tuple[int, ...]) -> float:
        """Voxels in, numbers out. The vector-bottleneck CVAE is 7,282:1 at 128^3."""
        voxels = self.in_channels
        for s in volume_shape:
            voxels *= s
        latent = 1
        for s in self.latent_shape(volume_shape):
            latent *= s
        return voxels / latent

    def encode(self, vol: torch.Tensor, sample: bool = False) -> torch.Tensor:
        """Posterior mean by default; `sample=True` draws from it (stage-B training)."""
        mu, logvar = self.encoder(vol).chunk(2, dim=1)
        if not sample:
            return mu
        return mu + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * torch.randn_like(mu)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(self, vol: torch.Tensor) -> SpatialAEOutput:
        mu, logvar = self.encoder(vol).chunk(2, dim=1)
        logvar = logvar.clamp(-30.0, 20.0)
        latent = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        recon = self.decoder(latent)
        if recon.shape != vol.shape:
            raise RuntimeError(
                f"reconstruction {tuple(recon.shape)} does not match input "
                f"{tuple(vol.shape)}; check that every spatial dim divides by "
                f"downsample_factor {self.downsample_factor}"
            )
        recon_loss = F.mse_loss(recon, vol)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl.flatten(1).sum(dim=1).mean()
        return SpatialAEOutput(
            loss=recon_loss + self.kl_weight * kl_loss,
            recon_loss=recon_loss,
            kl_loss=kl_loss,
            reconstruction=recon,
            latent=latent,
            mu=mu,
            logvar=logvar,
        )


def infer_spatial_autoencoder_from_state_dict(
    sd: dict[str, torch.Tensor],
) -> ImagingSpatialAutoencoder:
    """Reconstruct exact `ImagingSpatialAutoencoder` geometry from its `state_dict`.

    A Stage-3A checkpoint stores tensors but not the constructor arguments that
    shaped them, so the geometry has to be read back off the tensors themselves.
    Lives beside the class rather than in a script because two separate callers
    need it: the Stage-3B trainer, which reloads a frozen autoencoder, and the
    Hub uploader, which rebuilds one to audit a checkpoint.

    Args:
        sd: A state dict produced by `ImagingSpatialAutoencoder.state_dict()`.
            Must contain `encoder.0.weight` and `decoder.0.weight`; the stride-2
            downsampling convolutions are identified by their kernel size of 4.

    Returns:
        An `ImagingSpatialAutoencoder` with `spatial_dims`, `in_channels`,
        `latent_channels`, `downsample_factor`, `base_ch` and `ch_mult` matching
        the checkpoint, with randomly initialised weights. Load `sd` into it with
        `load_state_dict(sd, strict=True)`.

    Raises:
        KeyError: If `encoder.0.weight` or `decoder.0.weight` is absent, which
            means the state dict did not come from this class.
    """
    w0 = sd["encoder.0.weight"]
    spatial_dims = w0.dim() - 2
    base_ch = int(w0.shape[0])
    in_channels = int(w0.shape[1])

    # Stride-2 downsampling convs have kernel_size=4 at indices encoder.2, encoder.4, ...
    stride_indices = sorted(
        int(k.split(".")[1])
        for k, t in sd.items()
        if k.startswith("encoder.")
        and k.endswith(".weight")
        and t.dim() >= 4
        and int(t.shape[-1]) == 4
    )
    ch_mult = tuple(
        int(sd[f"encoder.{idx}.weight"].shape[0]) // base_ch for idx in stride_indices
    )
    downsample_factor = 2 ** len(ch_mult)

    dec0 = sd["decoder.0.weight"]
    latent_channels = int(dec0.shape[1])
    return ImagingSpatialAutoencoder(
        spatial_dims=spatial_dims,
        in_channels=in_channels,
        latent_channels=latent_channels,
        downsample_factor=downsample_factor,
        base_ch=base_ch,
        ch_mult=ch_mult,
    )


def spatial_gradient_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Finite-difference L1 gradient loss across all spatial axes (2D or 3D)."""
    if recon.shape != target.shape:
        raise ValueError(
            f"shape mismatch: {tuple(recon.shape)} vs {tuple(target.shape)}"
        )
    spatial = recon.dim() - 2
    if spatial not in (2, 3):
        raise ValueError(f"expected 4D or 5D tensor, got {recon.dim()}D")
    terms: list[torch.Tensor] = []
    for axis in range(2, 2 + spatial):
        r_diff = torch.narrow(recon, axis, 1, recon.shape[axis] - 1) - torch.narrow(
            recon, axis, 0, recon.shape[axis] - 1
        )
        t_diff = torch.narrow(target, axis, 1, target.shape[axis] - 1) - torch.narrow(
            target, axis, 0, target.shape[axis] - 1
        )
        terms.append(F.l1_loss(r_diff, t_diff))
    return torch.stack(terms).mean()


def _separable_blur(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    """Differentiable separable Gaussian blur over 2D or 3D spatial axes."""
    if sigma <= 0.0:
        return vol
    spatial = vol.dim() - 2
    radius = max(1, int(3.0 * sigma))
    x = torch.arange(-radius, radius + 1, device=vol.device, dtype=vol.dtype)
    k = torch.exp(-(x**2) / (2.0 * sigma * sigma))
    k = k / k.sum()
    conv = F.conv3d if spatial == 3 else F.conv2d
    ch = vol.shape[1]
    out = vol
    for axis in range(spatial):
        shape = [1, 1] + [1] * spatial
        shape[2 + axis] = k.numel()
        kernel = k.view(shape).expand(ch, 1, *shape[2:])
        pad = [0] * (2 * spatial)
        pad[2 * (spatial - 1 - axis)] = radius
        pad[2 * (spatial - 1 - axis) + 1] = radius
        out = conv(F.pad(out, pad, mode="replicate"), kernel, groups=ch)
    return out


def _build_gabor_bank(kernel_size: int = 7) -> torch.Tensor:
    """Deterministic 2D multi-orientation Gabor + LoG filterbank (`[18, 1, K, K]`)."""
    half = kernel_size // 2
    coords = torch.linspace(-half, half, kernel_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    filters: list[torch.Tensor] = []

    for sigma, lambd in ((1.0, 2.5), (1.8, 4.5)):
        for theta in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0):
            x_rot = xx * math.cos(theta) + yy * math.sin(theta)
            y_rot = -xx * math.sin(theta) + yy * math.cos(theta)
            env = torch.exp(-0.5 * (x_rot**2 + y_rot**2) / (sigma**2))
            for phase in (0.0, math.pi / 2.0):
                g = env * torch.cos(2.0 * math.pi * x_rot / lambd + phase)
                g = g - g.mean()
                g = g / g.norm().clamp(min=1e-6)
                filters.append(g)

    for sigma in (1.0, 2.0):
        r2 = xx**2 + yy**2
        log_k = ((r2 - 2.0 * sigma**2) / (sigma**4)) * torch.exp(-r2 / (2.0 * sigma**2))
        log_k = log_k - log_k.mean()
        log_k = log_k / log_k.norm().clamp(min=1e-6)
        filters.append(log_k)

    return torch.stack(filters, dim=0).unsqueeze(1)


class Slice25DPerceptualLoss(nn.Module):
    """2.5D slice-wise multi-scale perceptual loss for 3D volumes (or native 2D images)."""

    filterbank: torch.Tensor

    def __init__(
        self,
        slices_per_axis: int = 6,
        pyramid_levels: int = 3,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.slices_per_axis = max(1, int(slices_per_axis))
        self.pyramid_levels = max(1, int(pyramid_levels))
        self.backbone = backbone
        if self.backbone is not None:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        self.register_buffer("filterbank", _build_gabor_bank(7), persistent=False)

    def _extract_2d_slices(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            b, c, h, w = x.shape
            return x.reshape(b * c, 1, h, w)
        if x.dim() != 5:
            raise ValueError(f"expected 4D or 5D tensor, got {x.dim()}D")

        _, _, d, h, w = x.shape
        planes: list[torch.Tensor] = []
        for axis, length in ((2, d), (3, h), (4, w)):
            k = min(self.slices_per_axis, length)
            lo = max(0, int(round(0.15 * (length - 1))))
            hi = max(lo, int(round(0.85 * (length - 1))))
            idx = torch.linspace(lo, hi, steps=k, device=x.device).round().long()
            sliced = torch.index_select(x, dim=axis, index=idx)
            if axis == 2:
                planes.append(sliced.permute(0, 1, 2, 3, 4).reshape(-1, 1, h, w))
            elif axis == 3:
                planes.append(sliced.permute(0, 1, 3, 2, 4).reshape(-1, 1, d, w))
            else:
                planes.append(sliced.permute(0, 1, 4, 2, 3).reshape(-1, 1, d, h))

        target_hw = (planes[0].shape[-2], planes[0].shape[-1])
        aligned = [
            (
                p
                if p.shape[-2:] == target_hw
                else F.interpolate(
                    p, size=target_hw, mode="bilinear", align_corners=False
                )
            )
            for p in planes
        ]
        return torch.cat(aligned, dim=0)

    def _features(self, planes: torch.Tensor) -> list[torch.Tensor]:
        if self.backbone is not None:
            out = self.backbone(planes.repeat(1, 3, 1, 1))
            return list(out) if isinstance(out, (list, tuple)) else [out]

        feats: list[torch.Tensor] = []
        curr = planes
        fb = self.filterbank.to(dtype=planes.dtype, device=planes.device)
        for lvl in range(self.pyramid_levels):
            if min(curr.shape[-2], curr.shape[-1]) < 7:
                break
            resp = F.conv2d(F.pad(curr, (3, 3, 3, 3), mode="reflect"), fb)
            feats.append(resp)
            feats.append(torch.sqrt(resp.pow(2) + 1e-6))
            if (
                lvl + 1 < self.pyramid_levels
                and min(curr.shape[-2], curr.shape[-1]) >= 14
            ):
                curr = F.avg_pool2d(curr, kernel_size=2, stride=2)
        return feats

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r_planes = self._extract_2d_slices(recon)
        t_planes = self._extract_2d_slices(target)
        r_feats = self._features(r_planes)
        t_feats = self._features(t_planes)
        # Both feature lists come from identically-shaped inputs through the same
        # pyramid, so they are the same length; strict=True keeps that honest.
        losses = [F.l1_loss(rf, tf) for rf, tf in zip(r_feats, t_feats, strict=True)]
        return torch.stack(losses).mean() if losses else F.l1_loss(r_planes, t_planes)


class SpatialSharpnessLoss(nn.Module):
    """Composite Stage-3A sharpness objective matching `stage3a_spatial_ae.json`."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        mse_weight: float = 0.5,
        slice_2_5d_lpips_weight: float = 0.2,
        grad_3d_edge_weight: float = 0.1,
        band_amplitude_weight: float = 0.15,
        band_sigmas: tuple[float, ...] = (0.75, 1.5, 3.0),
        slices_per_axis: int = 6,
        perceptual_backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.mse_weight = float(mse_weight)
        self.slice_2_5d_lpips_weight = float(slice_2_5d_lpips_weight)
        self.grad_3d_edge_weight = float(grad_3d_edge_weight)
        self.band_amplitude_weight = float(band_amplitude_weight)
        self.band_sigmas = tuple(float(s) for s in band_sigmas)
        self.perceptual = Slice25DPerceptualLoss(
            slices_per_axis=slices_per_axis,
            backbone=perceptual_backbone,
        )

    def _band_loss(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        terms: list[torch.Tensor] = []
        for s in self.band_sigmas:
            r_band = _separable_blur(recon, s * 0.5) - _separable_blur(recon, s * 2.0)
            t_band = _separable_blur(target, s * 0.5) - _separable_blur(target, s * 2.0)
            l1_term = F.l1_loss(r_band, t_band)
            r_rms = torch.sqrt(r_band.flatten(1).pow(2).mean(dim=1) + 1e-8)
            t_rms = torch.sqrt(t_band.flatten(1).pow(2).mean(dim=1) + 1e-8)
            terms.append(l1_term + 0.5 * F.l1_loss(r_rms, t_rms))
        return (
            torch.stack(terms).mean() if terms else torch.zeros((), device=recon.device)
        )

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> SharpnessLossOutput:
        zero = torch.zeros((), device=recon.device, dtype=recon.dtype)
        l1 = F.l1_loss(recon, target) if self.l1_weight > 0 else zero
        mse = F.mse_loss(recon, target) if self.mse_weight > 0 else zero
        grad = (
            spatial_gradient_loss(recon, target)
            if self.grad_3d_edge_weight > 0
            else zero
        )
        perc = (
            self.perceptual(recon, target) if self.slice_2_5d_lpips_weight > 0 else zero
        )
        band = (
            self._band_loss(recon, target) if self.band_amplitude_weight > 0 else zero
        )

        total = (
            self.l1_weight * l1
            + self.mse_weight * mse
            + self.grad_3d_edge_weight * grad
            + self.slice_2_5d_lpips_weight * perc
            + self.band_amplitude_weight * band
        )
        return SharpnessLossOutput(
            loss=total,
            l1_loss=l1,
            mse_loss=mse,
            grad_loss=grad,
            perceptual_loss=perc,
            band_loss=band,
        )


class SpatialPatchDiscriminator(nn.Module):
    """Spectral-normalized 2D/3D Markovian PatchGAN discriminator for Stage-3A sharpening."""

    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 1,
        base_ch: int = 32,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError(f"spatial_dims must be 2 or 3, got {spatial_dims}")
        conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d

        layers: list[nn.Module] = [
            spectral_norm(
                conv(in_channels, base_ch, kernel_size=4, stride=2, padding=1)
            ),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        ch = base_ch
        for idx in range(1, num_layers):
            out_ch = min(base_ch * (2**idx), base_ch * 8)
            stride = 2 if idx < num_layers - 1 else 1
            layers.append(
                spectral_norm(conv(ch, out_ch, kernel_size=4, stride=stride, padding=1))
            )
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            ch = out_ch
        layers.append(spectral_norm(conv(ch, 1, kernel_size=3, stride=1, padding=1)))
        self.net = nn.Sequential(*layers)

    def forward(self, vol: torch.Tensor) -> torch.Tensor:
        return self.net(vol)


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Hinge discriminator loss `E[max(0, 1 - D(x))] + E[max(0, 1 + D(x_hat))]`."""
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Hinge generator adversarial loss `-E[D(x_hat)]`."""
    return -fake_logits.mean()
