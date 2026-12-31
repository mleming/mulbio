"""CPU-first (DataLoader-worker) and optional GPU presets for 3D/2D medical image augmentation.

Stage 1 (`ImagingJEPA`) and Stage 3A (`ImagingSpatialAutoencoder`) require distinct transforms:

* **`stage1_jepa` (invariance):** Sub-patch spatial shifts (+/-patch_size//2 voxels), gentle
  3D/2D rigid rotation + scale jitter, smooth multiplicative RF bias-field simulation,
  foreground-masked gamma/gain/offset jitter, and thermal noise. Applied independently to
  `view1` and `view2` so single-scan visits cannot rely on raw voxel identity or site gain.
* **`stage3a_ae` (equivariance + clean-target denoising):** Sub-stride integer shifts
  (`[-(stride - 1), stride - 1]` to prevent strided-convolution phase aliasing) and mild
  rigid/scale jitter shared identically across `(input, target)`, paired with subtle RF bias
  and additive noise applied strictly to `input` while `target` stays clean.

By default (`device="cpu"`), transforms run inside `Dataset.__getitem__` across parallel CPU
`DataLoader` workers before host-to-device transfer, keeping GPU compute and VRAM free for the
model. Setting `device="gpu"` runs the same preset on the accelerator inside the training step.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

AugmentPresetName = Literal["none", "stage1_jepa", "stage3a_ae"]
AugmentDeviceName = Literal["cpu", "gpu"]

__all__ = [
    "AugmentDeviceName",
    "AugmentPresetName",
    "AugmentedVolumeDataset",
    "ImageAugmentConfig",
    "ImageAugmentor",
    "Stage1SubjectImageTransform",
    "Stage1ViewImageTransform",
]


def _rand_uniform(
    low: float,
    high: float,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> float:
    if high <= low:
        return float(low)
    u = float(torch.rand((), device=device, generator=generator).item())
    return low + (high - low) * u


def _rand_bool(
    prob: float,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> bool:
    if prob <= 0.0:
        return False
    if prob >= 1.0:
        return True
    return float(torch.rand((), device=device, generator=generator).item()) < prob


def _rand_int_inclusive(
    max_abs: int,
    *,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> int:
    if max_abs <= 0:
        return 0
    return int(
        torch.randint(-max_abs, max_abs + 1, (), device=device, generator=generator).item()
    )


def _shift_with_border_pad(vol: torch.Tensor, shifts: tuple[int, ...]) -> torch.Tensor:
    """Shift `[C, D, H, W]` or `[C, H, W]` by integer voxels, clamping exposed borders."""
    spatial_axes = tuple(range(vol.ndim - len(shifts), vol.ndim))
    if all(s == 0 for s in shifts):
        return vol
    out = torch.roll(vol, shifts=shifts, dims=spatial_axes).clone()
    for ax, sh in zip(spatial_axes, shifts, strict=True):
        if sh > 0:
            edge = vol.select(ax, 0).unsqueeze(ax)
            idx = torch.arange(0, sh, device=vol.device)
            out.index_copy_(ax, idx, edge.expand_as(out.index_select(ax, idx)))
        elif sh < 0:
            size = vol.shape[ax]
            edge = vol.select(ax, size - 1).unsqueeze(ax)
            idx = torch.arange(size + sh, size, device=vol.device)
            out.index_copy_(ax, idx, edge.expand_as(out.index_select(ax, idx)))
    return out


def _rotation_matrix_3d(
    rx_rad: float,
    ry_rad: float,
    rz_rad: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    cx, sx = math.cos(rx_rad), math.sin(rx_rad)
    cy, sy = math.cos(ry_rad), math.sin(ry_rad)
    cz, sz = math.cos(rz_rad), math.sin(rz_rad)

    rx = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], device=device, dtype=dtype
    )
    ry = torch.tensor(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], device=device, dtype=dtype
    )
    rz = torch.tensor(
        [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=dtype
    )
    return rz @ ry @ rx


def _apply_rigid_scale_single(
    vol: torch.Tensor,
    *,
    max_rot_deg: float,
    scale_range: tuple[float, float],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply small 2D (`[C, H, W]`) or 3D (`[C, D, H, W]`) rotation + isotropic scale."""
    device = vol.device
    orig_dtype = vol.dtype
    work = vol.float()
    is_2d_slice = work.ndim == 4 and work.shape[1] == 1

    if work.ndim == 3 or is_2d_slice:
        x2d = work.squeeze(1) if is_2d_slice else work
        angle = math.radians(
            _rand_uniform(-max_rot_deg, max_rot_deg, device=device, generator=generator)
        )
        inv_scale = 1.0 / max(
            0.25,
            _rand_uniform(scale_range[0], scale_range[1], device=device, generator=generator),
        )
        ca, sa = math.cos(angle) * inv_scale, math.sin(angle) * inv_scale
        theta = torch.tensor(
            [[[ca, -sa, 0.0], [sa, ca, 0.0]]], device=device, dtype=torch.float32
        )
        grid = F.affine_grid(
            theta,
            size=[1, x2d.shape[0], x2d.shape[1], x2d.shape[2]],
            align_corners=False,
        )
        warped = F.grid_sample(
            x2d.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).squeeze(0)
        if is_2d_slice:
            warped = warped.unsqueeze(1)
        return warped.to(orig_dtype)

    if work.ndim != 4:
        raise ValueError(
            f"Expected 3D [C, H, W] or 4D [C, D, H, W] tensor, got {tuple(vol.shape)}"
        )

    rx = math.radians(_rand_uniform(-max_rot_deg, max_rot_deg, device=device, generator=generator))
    ry = math.radians(_rand_uniform(-max_rot_deg, max_rot_deg, device=device, generator=generator))
    rz = math.radians(_rand_uniform(-max_rot_deg, max_rot_deg, device=device, generator=generator))
    inv_scale = 1.0 / max(
        0.25,
        _rand_uniform(scale_range[0], scale_range[1], device=device, generator=generator),
    )
    rot = _rotation_matrix_3d(rx, ry, rz, device=device, dtype=torch.float32) * inv_scale
    theta3 = torch.zeros((1, 3, 4), device=device, dtype=torch.float32)
    theta3[0, :, :3] = rot
    grid3 = F.affine_grid(
        theta3,
        size=[1, work.shape[0], work.shape[1], work.shape[2], work.shape[3]],
        align_corners=False,
    )
    warped3 = F.grid_sample(
        work.unsqueeze(0),
        grid3,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).squeeze(0)
    return warped3.to(orig_dtype)


def _sample_smooth_bias_field(
    spatial_shape: tuple[int, ...],
    *,
    strength: float,
    knots: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Smooth multiplicative RF bias field `exp(B(x))` interpolated from a `knots^d` grid."""
    k = max(2, int(knots))
    if len(spatial_shape) == 2 or (len(spatial_shape) == 3 and spatial_shape[0] == 1):
        h, w = spatial_shape[-2], spatial_shape[-1]
        coarse = (
            torch.rand((1, 1, k, k), device=device, generator=generator, dtype=torch.float32)
            * 2.0
            - 1.0
        ) * strength
        smooth = F.interpolate(
            coarse, size=(h, w), mode="bilinear", align_corners=False
        ).squeeze(0)
        field = torch.exp(smooth)
        if len(spatial_shape) == 3:
            field = field.unsqueeze(1)
        return field.to(dtype)

    d, h, w = spatial_shape
    coarse3 = (
        torch.rand((1, 1, k, k, k), device=device, generator=generator, dtype=torch.float32)
        * 2.0
        - 1.0
    ) * strength
    smooth3 = F.interpolate(
        coarse3, size=(d, h, w), mode="trilinear", align_corners=False
    ).squeeze(0)
    return torch.exp(smooth3).to(dtype)


@dataclass(frozen=True)
class ImageAugmentConfig:
    """Declarative specification for Stage-1 JEPA and Stage-3A Spatial AE augmentations."""

    preset: AugmentPresetName = "none"
    device: AugmentDeviceName = "cpu"
    max_shift_voxels: int = 0
    shift_prob: float = 0.0
    max_rotation_deg: float = 0.0
    scale_range: tuple[float, float] = (1.0, 1.0)
    affine_prob: float = 0.0
    bias_field_strength: float = 0.0
    bias_field_knots: int = 4
    bias_field_prob: float = 0.0
    intensity_scale_range: tuple[float, float] = (1.0, 1.0)
    intensity_shift_range: tuple[float, float] = (0.0, 0.0)
    gamma_range: tuple[float, float] = (1.0, 1.0)
    intensity_prob: float = 0.0
    noise_std_max: float = 0.0
    noise_prob: float = 0.0
    clean_photometric_target: bool = False

    @property
    def enabled(self) -> bool:
        return self.preset != "none" and any(
            (
                self.shift_prob > 0.0 and self.max_shift_voxels > 0,
                self.affine_prob > 0.0
                and (self.max_rotation_deg > 0.0 or self.scale_range != (1.0, 1.0)),
                self.bias_field_prob > 0.0 and self.bias_field_strength > 0.0,
                self.intensity_prob > 0.0,
                self.noise_prob > 0.0 and self.noise_std_max > 0.0,
            )
        )

    @classmethod
    def from_preset(
        cls,
        preset: str | None,
        *,
        device: str = "cpu",
        patch_size: int = 16,
        downsample_factor: int = 4,
        overrides: Mapping[str, Any] | None = None,
    ) -> ImageAugmentConfig:
        norm_preset = str(preset or "none").strip().lower()
        norm_dev = str(device or "cpu").strip().lower()
        if norm_dev not in ("cpu", "gpu"):
            raise ValueError(
                f"Unsupported augment_device={device!r}; expected 'cpu' (default) or 'gpu'."
            )
        dev_lit: AugmentDeviceName = "gpu" if norm_dev == "gpu" else "cpu"

        if norm_preset in ("", "none", "off", "false"):
            base = cls(preset="none", device=dev_lit)
        elif norm_preset == "stage1_jepa":
            sub_patch = max(1, int(patch_size) // 2)
            base = cls(
                preset="stage1_jepa",
                device=dev_lit,
                max_shift_voxels=sub_patch,
                shift_prob=0.85,
                max_rotation_deg=6.0,
                scale_range=(0.95, 1.05),
                affine_prob=0.50,
                bias_field_strength=0.20,
                bias_field_knots=4,
                bias_field_prob=0.50,
                intensity_scale_range=(0.88, 1.12),
                intensity_shift_range=(-0.10, 0.10),
                gamma_range=(0.85, 1.15),
                intensity_prob=0.70,
                noise_std_max=0.05,
                noise_prob=0.50,
                clean_photometric_target=False,
            )
        elif norm_preset == "stage3a_ae":
            sub_stride = max(1, int(downsample_factor) - 1)
            base = cls(
                preset="stage3a_ae",
                device=dev_lit,
                max_shift_voxels=sub_stride,
                shift_prob=0.90,
                max_rotation_deg=4.0,
                scale_range=(0.97, 1.03),
                affine_prob=0.35,
                bias_field_strength=0.08,
                bias_field_knots=3,
                bias_field_prob=0.30,
                intensity_scale_range=(1.0, 1.0),
                intensity_shift_range=(0.0, 0.0),
                gamma_range=(1.0, 1.0),
                intensity_prob=0.0,
                noise_std_max=0.025,
                noise_prob=0.40,
                clean_photometric_target=True,
            )
        else:
            raise ValueError(
                f"Unknown image augmentation preset {preset!r}; expected 'none', "
                "'stage1_jepa', or 'stage3a_ae'."
            )

        if not overrides:
            return base

        updates: dict[str, Any] = {}
        for k, v in overrides.items():
            if str(k).startswith("_") or k in ("preset", "device"):
                continue
            if not hasattr(base, k):
                raise ValueError(f"Unknown ImageAugmentConfig override key: {k!r}")
            if k in (
                "scale_range",
                "intensity_scale_range",
                "intensity_shift_range",
                "gamma_range",
            ):
                updates[k] = (float(v[0]), float(v[1]))
            elif k in ("max_shift_voxels", "bias_field_knots"):
                updates[k] = int(v)
            elif k == "clean_photometric_target":
                updates[k] = bool(v)
            else:
                updates[k] = float(v)
        return replace(base, **updates)


class ImageAugmentor:
    """Stateless 2D/3D medical tensor augmentor executing on either CPU workers or GPU."""

    def __init__(self, cfg: ImageAugmentConfig) -> None:
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.cfg.enabled

    def _apply_photometric_single(
        self,
        vol: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        device = vol.device
        orig_dtype = vol.dtype
        out = vol.float()
        fg = out.abs() > 1e-5
        has_fg = bool(fg.any().item())

        if (
            _rand_bool(cfg.bias_field_prob, device=device, generator=generator)
            and cfg.bias_field_strength > 0.0
        ):
            field = _sample_smooth_bias_field(
                tuple(out.shape[1:]),
                strength=cfg.bias_field_strength,
                knots=cfg.bias_field_knots,
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            out = torch.where(fg, out * field, out) if has_fg else (out * field)

        if _rand_bool(cfg.intensity_prob, device=device, generator=generator):
            gamma = _rand_uniform(
                cfg.gamma_range[0], cfg.gamma_range[1], device=device, generator=generator
            )
            if abs(gamma - 1.0) > 1e-3:
                v_min = float(out[fg].min().item()) if has_fg else float(out.min().item())
                v_max = float(out[fg].max().item()) if has_fg else float(out.max().item())
                span = max(1e-5, v_max - v_min)
                norm01 = ((out - v_min) / span).clamp(0.0, 1.0)
                warped = norm01.pow(gamma) * span + v_min
                out = torch.where(fg, warped, out) if has_fg else warped

            scale = _rand_uniform(
                cfg.intensity_scale_range[0],
                cfg.intensity_scale_range[1],
                device=device,
                generator=generator,
            )
            shift = _rand_uniform(
                cfg.intensity_shift_range[0],
                cfg.intensity_shift_range[1],
                device=device,
                generator=generator,
            )
            if abs(scale - 1.0) > 1e-4 or abs(shift) > 1e-4:
                scaled = out * scale + shift
                out = torch.where(fg, scaled, out) if has_fg else scaled

        if (
            _rand_bool(cfg.noise_prob, device=device, generator=generator)
            and cfg.noise_std_max > 0.0
        ):
            sigma = _rand_uniform(0.005, cfg.noise_std_max, device=device, generator=generator)
            noise = (
                torch.randn(out.shape, device=device, dtype=torch.float32, generator=generator)
                * sigma
            )
            out = torch.where(fg, out + noise, out) if has_fg else (out + noise)

        return out.to(orig_dtype)

    def augment_single_pair(
        self,
        vol: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(augmented_input, target)` for one `[C, D, H, W]` or `[C, H, W]` tensor."""
        if not self.cfg.enabled:
            return vol, vol

        cfg = self.cfg
        device = vol.device
        geom = vol

        if (
            _rand_bool(cfg.shift_prob, device=device, generator=generator)
            and cfg.max_shift_voxels > 0
        ):
            is_2d_slice = geom.ndim == 4 and geom.shape[1] == 1
            if geom.ndim == 3:
                shifts: tuple[int, ...] = (
                    _rand_int_inclusive(cfg.max_shift_voxels, device=device, generator=generator),
                    _rand_int_inclusive(cfg.max_shift_voxels, device=device, generator=generator),
                )
            elif is_2d_slice:
                shifts = (
                    0,
                    _rand_int_inclusive(cfg.max_shift_voxels, device=device, generator=generator),
                    _rand_int_inclusive(cfg.max_shift_voxels, device=device, generator=generator),
                )
            else:
                shifts = (
                    _rand_int_inclusive(cfg.max_shift_voxels, device=device, generator=generator),
                    _rand_int_inclusive(cfg.max_shift_voxels, device=device, generator=generator),
                    _rand_int_inclusive(cfg.max_shift_voxels, device=device, generator=generator),
                )
            geom = _shift_with_border_pad(geom, shifts)

        if _rand_bool(cfg.affine_prob, device=device, generator=generator) and (
            cfg.max_rotation_deg > 0.0 or cfg.scale_range != (1.0, 1.0)
        ):
            geom = _apply_rigid_scale_single(
                geom,
                max_rot_deg=cfg.max_rotation_deg,
                scale_range=cfg.scale_range,
                generator=generator,
            )

        inp = self._apply_photometric_single(geom, generator=generator)
        tgt = geom if cfg.clean_photometric_target else inp
        return inp, tgt

    def augment_single(
        self,
        vol: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        inp, _ = self.augment_single_pair(vol, generator=generator)
        return inp

    def augment_batch_pair(
        self,
        batch_vol: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.enabled or batch_vol.numel() == 0:
            return batch_vol, batch_vol
        inps: list[torch.Tensor] = []
        tgts: list[torch.Tensor] = []
        for b_i in range(batch_vol.shape[0]):
            x_in, x_tg = self.augment_single_pair(batch_vol[b_i], generator=generator)
            inps.append(x_in)
            tgts.append(x_tg)
        return torch.stack(inps, dim=0), torch.stack(tgts, dim=0)

    def augment_batch(
        self,
        batch_vol: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        inps, _ = self.augment_batch_pair(batch_vol, generator=generator)
        return inps

    def augment_payload(
        self,
        payload: Any,
        *,
        generator: torch.Generator | None = None,
    ) -> Any:
        if not self.cfg.enabled:
            return payload
        if isinstance(payload, torch.Tensor):
            return self.augment_single(payload, generator=generator)
        if isinstance(payload, Mapping) and isinstance(payload.get("volume"), torch.Tensor):
            vol = payload["volume"]
            was_5d = vol.ndim == 5 and vol.shape[0] == 1
            unbatched = vol.squeeze(0) if was_5d else vol
            aug = self.augment_single(unbatched, generator=generator)
            out = dict(payload)
            out["volume"] = aug.unsqueeze(0) if was_5d else aug
            out.pop("patches", None)
            return out
        return payload


class Stage1ViewImageTransform:
    """Picklable CPU `VisitViewDataset` transform applying independent views to `view1` & `view2`."""

    def __init__(self, cfg: ImageAugmentConfig) -> None:
        self.augmentor = ImageAugmentor(cfg)

    def __call__(self, item: dict[str, Any]) -> dict[str, Any]:
        if not self.augmentor.enabled or item.get("modality") != "im":
            return item
        out = dict(item)
        out["view1"] = self.augmentor.augment_payload(item["view1"])
        out["view2"] = self.augmentor.augment_payload(item["view2"])
        return out


class Stage1SubjectImageTransform:
    """Picklable CPU `LongitudinalSubjectDataset` transform augmenting each `im` event."""

    def __init__(self, cfg: ImageAugmentConfig) -> None:
        self.augmentor = ImageAugmentor(cfg)

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        if not self.augmentor.enabled:
            return sample
        new_events: list[dict[str, Any]] = []
        for ev in sample.get("events", []):
            if ev.get("modality") == "im":
                ev_copy = dict(ev)
                ev_copy["payload"] = self.augmentor.augment_payload(ev["payload"])
                new_events.append(ev_copy)
            else:
                new_events.append(ev)
        out = dict(sample)
        out["events"] = new_events
        return out


class AugmentedVolumeDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Stage-3A dataset returning `(input_vol, target_vol)` pairs from CPU workers or raw for GPU."""

    def __init__(
        self,
        volumes: torch.Tensor,
        cfg: ImageAugmentConfig | None = None,
        *,
        run_on_cpu: bool = True,
    ) -> None:
        self.volumes = volumes
        self.augmentor = ImageAugmentor(cfg) if (cfg is not None and run_on_cpu) else None

    def __len__(self) -> int:
        return int(self.volumes.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        vol = self.volumes[idx]
        if self.augmentor is not None and self.augmentor.enabled:
            return self.augmentor.augment_single_pair(vol)
        return vol, vol
