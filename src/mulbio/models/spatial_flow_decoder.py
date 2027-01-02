"""Stage-3B conditional Rectified Flow prior over frozen Stage-3A spatial latents.

Why two stages for 3D/2D medical imaging synthesis:
  - Stage 3A (`ImagingSpatialAutoencoder`) compresses a `128^3` brain MRI to a `4 x 32^3`
    spatial latent (16:1 compression, vs 7,282:1 in `ImagingLatentCVAE`) with no `z_jepa`
    conditioning so the autoencoder cannot lean on the condition.
  - Stage 3B (`SpatialLatentRectifiedFlow`, this module) freezes Stage 3A and learns a
    continuous-time straight-line velocity field `v_theta(x_tau, tau, z_jepa)` transporting
    Gaussian spatial noise `x_0 ~ N(0, I)` at `tau = 0` to clean spatial latents
    `x_1 = Enc_AE(V)` at `tau = 1`:

        x_tau = (1 - tau) * x_0 + tau * x_1
        L_flow = E_{x_0, x_1, tau} [ || v_theta(x_tau, tau, z_jepa) - (x_1 - x_0) ||_2^2 ]

MulBio World-Model Invariants preserved:
  1. **Strict JEPA gradient isolation:** `z_jepa = z_jepa.detach()` on every entry point.
  2. **Frozen Stage-3A compressor:** `spatial_ae` is frozen and pinned to `.eval()` even
     when `SpatialLatentRectifiedFlow.train()` is active.
  3. **Deterministic nuisance disentanglement & `age + 0` identity:** Fixing initial noise
     `u` (either a full spatial noise field `(B, C, ...)` or a 2D nuisance vector
     `(B, nuisance_dim)` from `mulbio.pipeline.decode_modality`) makes ODE integration
     deterministic across longitudinal rollouts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from mulbio.dims import DEFAULT_LATENT_DIM
from mulbio.models.cvae_decoders import CVAEOutput
from mulbio.models.spatial_autoencoder import ImagingSpatialAutoencoder, _groups

__all__ = [
    "FlowLossOutput",
    "RectifiedFlowUNet",
    "SinusoidalTimeEmbedding",
    "SpatialLatentRectifiedFlow",
]


@dataclass
class FlowLossOutput:
    loss: torch.Tensor
    velocity_mse: torch.Tensor
    pred_velocity: torch.Tensor
    target_velocity: torch.Tensor
    tau: torch.Tensor


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous flow-time embedding for `tau in [0, 1]`."""

    def __init__(
        self, dim: int, max_period: float = 10000.0, scale: float = 1000.0
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"SinusoidalTimeEmbedding dim must be even, got {dim}")
        self.dim = int(dim)
        self.max_period = float(max_period)
        self.scale = float(scale)

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        t = tau.float().view(-1) * self.scale
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(0, half, dtype=torch.float32, device=t.device)
            / max(1, half)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return emb.to(dtype=tau.dtype)


class _AdaGNResBlock(nn.Module):
    """2D/3D residual block modulated by `(tau, z_jepa)` via Adaptive GroupNorm (FiLM)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        conv_cls: type[nn.Conv2d] | type[nn.Conv3d],
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(in_ch), in_ch)
        self.conv1 = conv_cls(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.conv2 = conv_cls(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = (
            conv_cls(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        )

        ada_out = nn.Linear(cond_dim, 2 * out_ch)
        # Zero-init so the block starts as an identity in the FiLM path.
        nn.init.zeros_(ada_out.weight)
        nn.init.zeros_(ada_out.bias)
        self.ada_proj = nn.Sequential(nn.SiLU(), ada_out)
        nn.init.zeros_(self.conv2.weight)
        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.ada_proj(cond).chunk(2, dim=-1)
        expand_shape = (x.shape[0], -1) + (1,) * (x.dim() - 2)
        h = self.norm2(h) * (1.0 + scale.view(expand_shape)) + shift.view(expand_shape)
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class _SpatialAttentionBlock(nn.Module):
    """Multi-head spatial self-attention + cross-attention onto `K` projected `z_jepa` tokens."""

    def __init__(self, channels: int, context_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        eff_heads = _groups(channels, want=num_heads)
        self.channels = int(channels)
        self.num_heads = eff_heads
        self.head_dim = channels // eff_heads

        self.norm_self = nn.GroupNorm(_groups(channels), channels)
        self.qkv_self = nn.Linear(channels, 3 * channels)
        self.proj_self = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj_self.weight)
        nn.init.zeros_(self.proj_self.bias)

        self.norm_cross = nn.LayerNorm(channels)
        self.norm_ctx = nn.LayerNorm(context_dim)
        self.q_cross = nn.Linear(channels, channels)
        self.kv_cross = nn.Linear(context_dim, 2 * channels)
        self.proj_cross = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj_cross.weight)
        nn.init.zeros_(self.proj_cross.bias)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        b, n, _ = t.shape
        return t.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, ctx_tokens: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        b, c = orig_shape[0], orig_shape[1]

        h = self.norm_self(x).flatten(2).transpose(1, 2)
        q, k, v = self.qkv_self(h).chunk(3, dim=-1)
        attn_self = F.scaled_dot_product_attention(
            self._split_heads(q), self._split_heads(k), self._split_heads(v)
        )
        attn_self = attn_self.transpose(1, 2).reshape(b, -1, c)
        seq = x.flatten(2).transpose(1, 2) + self.proj_self(attn_self)

        qn = self.norm_cross(seq)
        cn = self.norm_ctx(ctx_tokens)
        qc = self.q_cross(qn)
        kc, vc = self.kv_cross(cn).chunk(2, dim=-1)
        attn_cross = F.scaled_dot_product_attention(
            self._split_heads(qc), self._split_heads(kc), self._split_heads(vc)
        )
        attn_cross = attn_cross.transpose(1, 2).reshape(b, -1, c)
        seq = seq + self.proj_cross(attn_cross)

        return seq.transpose(1, 2).view(orig_shape)


class RectifiedFlowUNet(nn.Module):
    """2D / 3D time- and `z_jepa`-conditioned velocity U-Net for spatial latents."""

    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 4,
        conditioning_dim: int = 256,
        base_ch: int = 64,
        ch_mult: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        attn_resolutions: tuple[int, ...] = (8,),
        input_spatial_size: int = 32,
        num_heads: int = 4,
        num_cond_tokens: int = 8,
        cfg_drop_prob: float = 0.10,
    ) -> None:
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError(f"spatial_dims must be 2 or 3, got {spatial_dims}")
        if not ch_mult:
            raise ValueError("ch_mult must contain at least one stage multiplier")

        self.spatial_dims = int(spatial_dims)
        self.in_channels = int(in_channels)
        self.conditioning_dim = int(conditioning_dim)
        self.base_ch = int(base_ch)
        self.ch_mult = tuple(int(m) for m in ch_mult)
        self.num_res_blocks = max(1, int(num_res_blocks))
        self.attn_resolutions = tuple(int(r) for r in attn_resolutions)
        self.input_spatial_size = int(input_spatial_size)
        self.num_cond_tokens = max(2, int(num_cond_tokens))
        self.cfg_drop_prob = float(cfg_drop_prob)

        conv_cls = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        cond_dim = max(64, base_ch * 4)
        if cond_dim % 2 != 0:
            cond_dim += 1
        self.cond_dim = cond_dim

        self.time_sin = SinusoidalTimeEmbedding(cond_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(conditioning_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_token_proj = nn.Sequential(
            nn.Linear(conditioning_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, self.num_cond_tokens * cond_dim),
        )
        self.null_cond = nn.Parameter(torch.zeros(1, conditioning_dim))

        self.in_conv = conv_cls(in_channels, base_ch, kernel_size=3, padding=1)

        self.down_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels: list[int] = [base_ch]
        ch = base_ch
        cur_res = input_spatial_size

        for level_idx, mult in enumerate(self.ch_mult):
            out_ch = base_ch * mult
            blocks = nn.ModuleList()
            for _ in range(self.num_res_blocks):
                stage_pair = nn.ModuleDict(
                    {"res": _AdaGNResBlock(ch, out_ch, cond_dim, conv_cls)}
                )
                if cur_res in self.attn_resolutions:
                    stage_pair["attn"] = _SpatialAttentionBlock(
                        out_ch, context_dim=cond_dim, num_heads=num_heads
                    )
                blocks.append(stage_pair)
                ch = out_ch
                skip_channels.append(ch)
            self.down_stages.append(blocks)

            if level_idx < len(self.ch_mult) - 1:
                self.downsamples.append(
                    conv_cls(ch, ch, kernel_size=3, stride=2, padding=1)
                )
                skip_channels.append(ch)
                cur_res = max(1, cur_res // 2)
            else:
                self.downsamples.append(nn.Identity())

        self.mid_res1 = _AdaGNResBlock(ch, ch, cond_dim, conv_cls)
        self.mid_attn = _SpatialAttentionBlock(
            ch, context_dim=cond_dim, num_heads=num_heads
        )
        self.mid_res2 = _AdaGNResBlock(ch, ch, cond_dim, conv_cls)

        self.up_stages = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        for level_idx, mult in reversed(list(enumerate(self.ch_mult))):
            out_ch = base_ch * mult
            blocks = nn.ModuleList()
            num_up_blocks = self.num_res_blocks + (
                1 if level_idx < len(self.ch_mult) - 1 else 0
            )
            for _ in range(num_up_blocks):
                skip_ch = skip_channels.pop()
                stage_pair = nn.ModuleDict(
                    {"res": _AdaGNResBlock(ch + skip_ch, out_ch, cond_dim, conv_cls)}
                )
                if cur_res in self.attn_resolutions:
                    stage_pair["attn"] = _SpatialAttentionBlock(
                        out_ch, context_dim=cond_dim, num_heads=num_heads
                    )
                blocks.append(stage_pair)
                ch = out_ch
            self.up_stages.append(blocks)

            if level_idx > 0:
                self.upsamples.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode="nearest"),
                        conv_cls(ch, ch, kernel_size=3, padding=1),
                    )
                )
                cur_res = cur_res * 2
            else:
                self.upsamples.append(nn.Identity())

        self.final_skip_block = (
            _AdaGNResBlock(ch + skip_channels.pop(), base_ch, cond_dim, conv_cls)
            if skip_channels
            else _AdaGNResBlock(ch, base_ch, cond_dim, conv_cls)
        )
        ch = base_ch

        self.out_norm = nn.GroupNorm(_groups(ch), ch)
        self.out_conv = conv_cls(ch, in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def _prepare_conditioning(
        self,
        tau: torch.Tensor,
        z_jepa: torch.Tensor | None,
        batch_size: int,
        force_uncond: bool = False,
        apply_cfg_drop: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_emb = self.time_mlp(self.time_sin(tau))
        null = self.null_cond.expand(batch_size, -1).to(
            dtype=t_emb.dtype, device=t_emb.device
        )

        if z_jepa is None or force_uncond:
            z_eff = null
        else:
            z_eff = z_jepa.detach().to(dtype=t_emb.dtype, device=t_emb.device)
            if apply_cfg_drop and self.cfg_drop_prob > 0.0:
                drop = (
                    torch.rand((batch_size, 1), device=z_eff.device)
                    < self.cfg_drop_prob
                )
                z_eff = torch.where(drop, null, z_eff)

        cond_vec = t_emb + self.cond_mlp(z_eff)
        ctx_tokens = self.cond_token_proj(z_eff).view(
            batch_size, self.num_cond_tokens, self.cond_dim
        )
        return cond_vec, ctx_tokens

    def _run_tower(
        self,
        x_in: torch.Tensor,
        cond_vec: torch.Tensor,
        ctx_tokens: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_conv(x_in)
        skips: list[torch.Tensor] = [h]

        # One entry is appended to each list per stage, so the lengths are equal by
        # construction; strict=True states that rather than silently truncating a
        # stage if that ever stops being true.
        for blocks, down in zip(self.down_stages, self.downsamples, strict=True):
            for block in cast(nn.ModuleList, blocks):
                pair = cast(nn.ModuleDict, block)
                h = pair["res"](h, cond_vec)
                if "attn" in pair:
                    h = pair["attn"](h, ctx_tokens)
                skips.append(h)
            if not isinstance(down, nn.Identity):
                h = down(h)
                skips.append(h)

        h = self.mid_res1(h, cond_vec)
        h = self.mid_attn(h, ctx_tokens)
        h = self.mid_res2(h, cond_vec)

        for blocks, up in zip(self.up_stages, self.upsamples, strict=True):
            for block in cast(nn.ModuleList, blocks):
                pair = cast(nn.ModuleDict, block)
                skip = skips.pop()
                if skip.shape[2:] != h.shape[2:]:
                    mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
                    h = F.interpolate(
                        h, size=skip.shape[2:], mode=mode, align_corners=False
                    )
                h = pair["res"](torch.cat([h, skip], dim=1), cond_vec)
                if "attn" in pair:
                    h = pair["attn"](h, ctx_tokens)
            if not isinstance(up, nn.Identity):
                h = up(h)

        if skips:
            skip = skips.pop()
            if skip.shape[2:] != h.shape[2:]:
                mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
                h = F.interpolate(
                    h, size=skip.shape[2:], mode=mode, align_corners=False
                )
            h = self.final_skip_block(torch.cat([h, skip], dim=1), cond_vec)
        else:
            h = self.final_skip_block(h, cond_vec)

        return self.out_conv(F.silu(self.out_norm(h)))

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_jepa: torch.Tensor | None = None,
        *,
        force_uncond: bool = False,
        apply_cfg_drop: bool = False,
    ) -> torch.Tensor:
        b = x_tau.shape[0]
        if tau.numel() == 1:
            tau = tau.expand(b)
        cond_vec, ctx_tokens = self._prepare_conditioning(
            tau,
            z_jepa,
            batch_size=b,
            force_uncond=force_uncond,
            apply_cfg_drop=apply_cfg_drop,
        )
        return self._run_tower(x_tau, cond_vec, ctx_tokens)

    def forward_cfg_pair(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_jepa: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused `[conditional, unconditional]` velocity pass in a single UNet invocation."""
        b = x_tau.shape[0]
        if tau.numel() == 1:
            tau = tau.expand(b)
        cond_c, ctx_c = self._prepare_conditioning(
            tau, z_jepa, batch_size=b, force_uncond=False, apply_cfg_drop=False
        )
        cond_u, ctx_u = self._prepare_conditioning(
            tau, None, batch_size=b, force_uncond=True, apply_cfg_drop=False
        )
        v_both = self._run_tower(
            torch.cat([x_tau, x_tau], dim=0),
            torch.cat([cond_c, cond_u], dim=0),
            torch.cat([ctx_c, ctx_u], dim=0),
        )
        return v_both[:b], v_both[b:]


class SpatialLatentRectifiedFlow(nn.Module):
    """End-to-end Stage-3B imaging decoder: frozen `ImagingSpatialAutoencoder` + Rectified Flow."""

    latent_scale: torch.Tensor
    latent_shift: torch.Tensor
    _nuisance_basis: torch.Tensor
    _canonical_noise: torch.Tensor

    def __init__(
        self,
        spatial_ae: ImagingSpatialAutoencoder | None = None,
        *,
        spatial_dims: Literal[2, 3] = 3,
        in_channels: int = 1,
        base_grid: int = 128,
        latent_channels: int = 4,
        downsample_factor: int = 4,
        ae_base_ch: int = 32,
        ae_ch_mult: tuple[int, ...] = (1, 2),
        jepa_dim: int = DEFAULT_LATENT_DIM,
        nuisance_dim: int = 32,
        unet_base_ch: int = 64,
        unet_ch_mult: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        attn_resolutions: tuple[int, ...] = (8,),
        num_heads: int = 4,
        cfg_drop_prob: float = 0.10,
        default_guidance_scale: float = 1.5,
        ode_solver: Literal["midpoint", "euler"] = "midpoint",
        default_sample_steps: int = 32,
        time_sampling: Literal["logit_normal", "uniform"] = "logit_normal",
        logit_normal_mean: float = 0.0,
        logit_normal_std: float = 1.0,
    ) -> None:
        super().__init__()
        if spatial_ae is None:
            spatial_ae = ImagingSpatialAutoencoder(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                latent_channels=latent_channels,
                downsample_factor=downsample_factor,
                base_ch=ae_base_ch,
                ch_mult=ae_ch_mult,
            )
        self.spatial_ae = spatial_ae
        self._freeze_spatial_ae()

        self.spatial_dims = int(self.spatial_ae.spatial_dims)
        self.in_channels = int(self.spatial_ae.in_channels)
        self.latent_channels = int(self.spatial_ae.latent_channels)
        self.downsample_factor = int(self.spatial_ae.downsample_factor)
        self.base_grid = int(base_grid)
        if self.base_grid % self.downsample_factor != 0:
            raise ValueError(
                f"base_grid {self.base_grid} must be divisible by downsample_factor {self.downsample_factor}"
            )

        self.jepa_dim = int(jepa_dim)
        self.nuisance_dim = int(nuisance_dim)
        self.default_guidance_scale = float(default_guidance_scale)
        if ode_solver not in ("midpoint", "euler"):
            raise ValueError(
                f"ode_solver must be 'midpoint' or 'euler', got {ode_solver!r}"
            )
        self.ode_solver = ode_solver
        self.default_sample_steps = max(1, int(default_sample_steps))
        if time_sampling not in ("logit_normal", "uniform"):
            raise ValueError(
                f"time_sampling must be 'logit_normal' or 'uniform', got {time_sampling!r}"
            )
        self.time_sampling = time_sampling
        self.logit_normal_mean = float(logit_normal_mean)
        self.logit_normal_std = float(logit_normal_std)

        latent_edge = self.base_grid // self.downsample_factor
        self.latent_spatial = (latent_edge,) * self.spatial_dims
        self.latent_full_shape = (self.latent_channels, *self.latent_spatial)

        self.velocity_net = RectifiedFlowUNet(
            spatial_dims=self.spatial_dims,
            in_channels=self.latent_channels,
            conditioning_dim=self.jepa_dim,
            base_ch=unet_base_ch,
            ch_mult=unet_ch_mult,
            num_res_blocks=num_res_blocks,
            attn_resolutions=attn_resolutions,
            input_spatial_size=latent_edge,
            num_heads=num_heads,
            cfg_drop_prob=cfg_drop_prob,
        )

        self.register_buffer("latent_scale", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("latent_shift", torch.tensor(0.0, dtype=torch.float32))

        g = torch.Generator(device="cpu").manual_seed(20261230)
        canon = torch.randn(
            (1, *self.latent_full_shape), generator=g, dtype=torch.float32
        )
        coarse_edge = min(4, latent_edge)
        coarse_shape = (
            self.nuisance_dim,
            self.latent_channels,
            *([coarse_edge] * self.spatial_dims),
        )
        basis = torch.randn(coarse_shape, generator=g, dtype=torch.float32) / math.sqrt(
            max(1, self.nuisance_dim)
        )
        self.register_buffer("_canonical_noise", canon, persistent=False)
        self.register_buffer("_nuisance_basis", basis, persistent=False)

    def _freeze_spatial_ae(self) -> None:
        self.spatial_ae.eval()
        for p in self.spatial_ae.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> SpatialLatentRectifiedFlow:
        super().train(mode)
        self.spatial_ae.eval()
        return self

    def _resize_to_base_grid(self, vol: torch.Tensor) -> torch.Tensor:
        target = (self.base_grid,) * self.spatial_dims
        if tuple(vol.shape[2:]) == target:
            return vol
        mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
        return F.interpolate(vol, size=target, mode=mode, align_corners=False)

    @torch.no_grad()
    def encode_to_flow_latent(
        self, vol: torch.Tensor, sample_posterior: bool = False
    ) -> torch.Tensor:
        v = self._resize_to_base_grid(vol.float())
        raw = self.spatial_ae.encode(v, sample=sample_posterior)
        return (raw - self.latent_shift) * self.latent_scale

    @torch.no_grad()
    def decode_from_flow_latent(
        self,
        x_1: torch.Tensor,
        out_spatial: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        raw = x_1 / self.latent_scale.clamp(min=1e-6) + self.latent_shift
        recon = self.spatial_ae.decode(raw)
        if out_spatial is not None and tuple(recon.shape[2:]) != tuple(out_spatial):
            mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            recon = F.interpolate(
                recon, size=out_spatial, mode=mode, align_corners=False
            )
        return recon

    @torch.no_grad()
    def calibrate_latent_stats(self, volumes: torch.Tensor) -> tuple[float, float]:
        v = self._resize_to_base_grid(volumes.float())
        raw = self.spatial_ae.encode(v, sample=False)
        mean = float(raw.mean().item())
        std = float(raw.std().clamp(min=1e-4).item())
        self.latent_shift.fill_(mean)
        self.latent_scale.fill_(1.0 / std)
        return mean, 1.0 / std

    def _sample_tau(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self.time_sampling == "logit_normal":
            normal = (
                torch.randn(batch_size, device=device, dtype=torch.float32)
                * self.logit_normal_std
                + self.logit_normal_mean
            )
            tau = torch.sigmoid(normal)
        else:
            tau = torch.rand(batch_size, device=device, dtype=torch.float32)
        return tau.clamp(1e-4, 1.0 - 1e-4).to(dtype=dtype)

    def forward_flow(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        z_jepa: torch.Tensor,
        *,
        is_latent: bool = False,
        sample_ae_posterior: bool = False,
    ) -> FlowLossOutput:
        z_cond = z_jepa.detach()
        if is_latent:
            if isinstance(x, dict):
                raise ValueError(
                    "Expected spatial latent tensor when is_latent=True, got dict"
                )
            x_1 = (x.float() - self.latent_shift) * self.latent_scale
        else:
            vol = x["volume"].float() if isinstance(x, dict) else x.float()
            x_1 = self.encode_to_flow_latent(vol, sample_posterior=sample_ae_posterior)

        b = x_1.shape[0]
        x_0 = torch.randn_like(x_1)
        tau = self._sample_tau(b, x_1.device, x_1.dtype)
        tau_b = tau.view((b,) + (1,) * (x_1.dim() - 1))

        x_tau = (1.0 - tau_b) * x_0 + tau_b * x_1
        target_v = x_1 - x_0
        pred_v = self.velocity_net(x_tau, tau, z_cond, apply_cfg_drop=self.training)
        mse = F.mse_loss(pred_v, target_v)
        return FlowLossOutput(
            loss=mse,
            velocity_mse=mse,
            pred_velocity=pred_v,
            target_velocity=target_v,
            tau=tau,
        )

    def forward_elbo(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        z_jepa: torch.Tensor,
    ) -> CVAEOutput:
        """Compatibility shim for Stage-3 loops expecting a `CVAEOutput` signature."""
        vol = x["volume"].float() if isinstance(x, dict) else x.float()
        orig_spatial = tuple(vol.shape[2:])
        flow_out = self.forward_flow(vol, z_jepa)
        with torch.no_grad():
            preview = self.sample(
                z_jepa, num_steps=4, guidance_scale=1.0, out_spatial=orig_spatial
            )
        zero = torch.zeros((), device=vol.device, dtype=vol.dtype)
        dummy_u = torch.zeros(
            (vol.shape[0], self.nuisance_dim), device=vol.device, dtype=vol.dtype
        )
        return CVAEOutput(
            loss=flow_out.loss,
            recon_loss=flow_out.velocity_mse,
            kl_loss=zero,
            reconstruction=preview,
            mu=dummy_u,
            logvar=dummy_u,
        )

    def _resolve_initial_noise(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        u: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        target_shape = (batch_size, *self.latent_full_shape)
        if u is None:
            return torch.randn(target_shape, device=device, dtype=dtype) * float(
                temperature
            )
        if tuple(u.shape) == target_shape:
            return u.to(device=device, dtype=dtype) * float(temperature)
        if u.dim() == 2 and u.shape[0] == batch_size:
            u_dev = u.to(device=device, dtype=torch.float32)
            k = min(u_dev.shape[1], self._nuisance_basis.shape[0])
            basis = self._nuisance_basis[:k].to(device=device, dtype=torch.float32)
            coarse = torch.einsum("bk,kc...->bc...", u_dev[:, :k], basis)
            mode = "trilinear" if self.spatial_dims == 3 else "bilinear"
            smooth = F.interpolate(
                coarse, size=self.latent_spatial, mode=mode, align_corners=False
            )
            canon = self._canonical_noise.to(device=device, dtype=torch.float32).expand(
                batch_size, -1, *([-1] * self.spatial_dims)
            )
            combined = canon + smooth
            u_nonzero = u_dev.abs().sum(dim=1) > 0
            if bool(u_nonzero.any()):
                flat_std = combined.flatten(1).std(dim=1).clamp(min=1e-6)
                normed = combined / flat_std.view(
                    batch_size, *([1] * (combined.dim() - 1))
                )
                combined = torch.where(
                    u_nonzero.view(batch_size, *([1] * (combined.dim() - 1))),
                    normed,
                    canon,
                )
            return (combined * float(temperature)).to(dtype=dtype)

        raise ValueError(
            f"`u` must have spatial shape {target_shape} or vector shape "
            f"({batch_size}, K), got {tuple(u.shape)}"
        )

    def _guided_velocity(
        self,
        x_tau: torch.Tensor,
        tau_scalar: float,
        z_cond: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        b = x_tau.shape[0]
        tau = torch.full(
            (b,), float(tau_scalar), device=x_tau.device, dtype=x_tau.dtype
        )
        if abs(guidance_scale - 1.0) < 1e-6:
            return self.velocity_net(
                x_tau, tau, z_cond, force_uncond=False, apply_cfg_drop=False
            )
        if abs(guidance_scale) < 1e-6:
            return self.velocity_net(
                x_tau, tau, None, force_uncond=True, apply_cfg_drop=False
            )
        v_cond, v_uncond = self.velocity_net.forward_cfg_pair(x_tau, tau, z_cond)
        return v_uncond + guidance_scale * (v_cond - v_uncond)

    @torch.no_grad()
    def sample_latent(
        self,
        z_jepa: torch.Tensor,
        u: torch.Tensor | None = None,
        *,
        temperature: float = 1.0,
        num_steps: int | None = None,
        guidance_scale: float | None = None,
        solver: Literal["midpoint", "euler"] | None = None,
    ) -> torch.Tensor:
        z_cond = z_jepa.detach()
        steps = max(
            1, int(num_steps if num_steps is not None else self.default_sample_steps)
        )
        cfg_w = float(
            guidance_scale
            if guidance_scale is not None
            else self.default_guidance_scale
        )
        use_solver = solver or self.ode_solver

        x = self._resolve_initial_noise(
            batch_size=z_cond.shape[0],
            device=z_cond.device,
            dtype=z_cond.dtype,
            u=u,
            temperature=temperature,
        )
        dt = 1.0 / float(steps)

        for step_idx in range(steps):
            t_cur = step_idx * dt
            v1 = self._guided_velocity(x, t_cur, z_cond, cfg_w)
            if use_solver == "euler":
                x = x + dt * v1
            elif use_solver == "midpoint":
                x_mid = x + 0.5 * dt * v1
                v_mid = self._guided_velocity(x_mid, t_cur + 0.5 * dt, z_cond, cfg_w)
                x = x + dt * v_mid
            else:
                raise ValueError(f"Unsupported solver {use_solver!r}")
        return x

    @torch.no_grad()
    def sample(
        self,
        z_jepa: torch.Tensor,
        u: torch.Tensor | None = None,
        temperature: float = 1.0,
        *,
        num_steps: int | None = None,
        guidance_scale: float | None = None,
        solver: Literal["midpoint", "euler"] | None = None,
        out_spatial: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        x_1 = self.sample_latent(
            z_jepa,
            u=u,
            temperature=temperature,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            solver=solver,
        )
        return self.decode_from_flow_latent(x_1, out_spatial=out_spatial)
