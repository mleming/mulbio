"""Stage-A compressor for a latent-diffusion imaging head: a SPATIAL latent.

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

So raising `base_grid` to the stored 128^3 gave the decoder a canvas it has no
information to paint on. This module keeps the latent SPATIAL -- `(C, D/f, H/f, W/f)`
-- which at the defaults is 32^3 x 4 = 131,072 numbers, about 455x the capacity, and
is the standard stage-A arrangement for latent diffusion.

Two deliberate differences from `ImagingLatentCVAE`:

* **Unconditional.** It takes no `z_jepa`. In a latent-diffusion pipeline the
  conditioning belongs to the diffusion stage; an autoencoder that is handed the
  condition can lean on it instead of learning to compress, which is precisely how a
  reconstruction number comes out flattering and a sample comes out wrong.
* **Barely regularised.** `kl_weight` defaults to 1e-6, not a VAE's ~1. Stage A is a
  compressor; the prior is the diffusion model's job. A strong KL here buys a smooth
  latent at the cost of the detail the whole exercise is meant to keep.

This module is the compressor only. A pixel reconstruction loss still returns the
conditional mean, so sharpness at cohort scale needs a perceptual or adversarial term
(there is no pretrained 3D VGG; the usual answers are slice-wise 2.5D LPIPS or a small
3D patch discriminator) and then the stage-B diffusion prior. `mulbio.eval.reconstruction`
measures whether the capacity change alone is worth continuing with.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["ImagingSpatialAutoencoder", "SpatialAEOutput"]


@dataclass
class SpatialAEOutput:
    loss: torch.Tensor
    recon_loss: torch.Tensor
    kl_loss: torch.Tensor
    reconstruction: torch.Tensor
    latent: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor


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
        self.skip = conv(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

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
            raise ValueError(f"downsample_factor must be a power of two, got {downsample_factor}")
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
        # Two heads' worth of channels: mean and log-variance of the spatial posterior.
        enc.append(conv(ch, 2 * latent_channels, kernel_size=3, padding=1))
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = [conv(latent_channels, ch, kernel_size=3, padding=1),
                                _ResBlock(ch, ch, conv)]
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

    # ------------------------------------------------------------------ geometry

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
        return (self.latent_channels, *(s // self.downsample_factor for s in volume_shape))

    def compression_ratio(self, volume_shape: tuple[int, ...]) -> float:
        """Voxels in, numbers out. The vector-bottleneck CVAE is 7,282:1 at 128^3."""
        voxels = self.in_channels
        for s in volume_shape:
            voxels *= s
        latent = 1
        for s in self.latent_shape(volume_shape):
            latent *= s
        return voxels / latent

    # ------------------------------------------------------------------- forward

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
        # Summed over latent elements, averaged over the batch, as for a spatial
        # posterior; at kl_weight 1e-6 this is a regulariser, not a prior.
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
