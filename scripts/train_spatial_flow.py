#!/usr/bin/env python3
"""Config-driven Stage-3A (Spatial Autoencoder + Sharpness Gate) & Stage-3B (Rectified Flow) trainer.

Usage:
    python3 scripts/train_spatial_flow.py --stage 3a --config configs/pipeline/stage3a_spatial_ae.json
    python3 scripts/train_spatial_flow.py --stage 3b --config configs/pipeline/stage3b_flow_and_decoders.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mulbio.device import (
    configure_backend,
    describe_device,
    resolve_device,
)  # noqa: E402

from mulbio.eval.reconstruction import detail_retention, psnr  # noqa: E402
from mulbio.models.spatial_autoencoder import (  # noqa: E402
    ImagingSpatialAutoencoder,
    SpatialPatchDiscriminator,
    SpatialSharpnessLoss,
    hinge_d_loss,
    hinge_g_loss,
)
from mulbio.models.spatial_flow_decoder import SpatialLatentRectifiedFlow  # noqa: E402


def _save_weights(state_dict: dict[str, torch.Tensor], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".safetensors":
        try:
            from safetensors.torch import save_file  # type: ignore[import-not-found]

            save_file(
                {k: v.detach().cpu().contiguous() for k, v in state_dict.items()},
                str(out_path),
            )
            return out_path
        except ImportError:
            out_path = out_path.with_suffix(".pt")
    torch.save({k: v.detach().cpu() for k, v in state_dict.items()}, out_path)
    return out_path


def _load_weights(ckpt_path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    candidates = [
        ckpt_path,
        ckpt_path.with_suffix(".safetensors"),
        ckpt_path.with_suffix(".pt"),
    ]
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        raise FileNotFoundError(
            f"Checkpoint not found (checked {[str(c) for c in candidates]})"
        )
    if found.suffix == ".safetensors":
        from safetensors.torch import load_file  # type: ignore[import-not-found]

        return load_file(str(found), device=str(device))
    raw = torch.load(found, map_location=device, weights_only=False)
    if (
        isinstance(raw, dict)
        and "state_dict" in raw
        and isinstance(raw["state_dict"], dict)
    ):
        return raw["state_dict"]
    return raw


def _infer_spatial_ae_from_state_dict(
    sd: dict[str, torch.Tensor],
) -> ImagingSpatialAutoencoder:
    """Reconstruct exact `ImagingSpatialAutoencoder` geometry from its `state_dict` tensors."""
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


def _discover_tier3_volumes(
    cohorts: list[str],
    modality: str,
    spatial_dims: int,
    base_grid: int,
    max_subjects_per_cohort: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    body_part = (
        modality.split("/", 1)[1]
        if "/" in modality
        else ("brain" if spatial_dims == 3 else "chest")
    )
    train_vols: list[torch.Tensor] = []
    val_vols: list[torch.Tensor] = []

    for cohort in cohorts:
        t3_root = REPO_ROOT / "datasets" / cohort / "3_tensor"
        if not t3_root.is_dir():
            continue
        subj_dirs = sorted(
            p for p in t3_root.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
        if max_subjects_per_cohort > 0:
            subj_dirs = subj_dirs[:max_subjects_per_cohort]
        n_train = max(1, int(round(0.85 * len(subj_dirs))))
        for idx, sdir in enumerate(subj_dirs):
            im_dir = sdir / "im" / body_part
            if not im_dir.is_dir():
                continue
            pts = sorted(im_dir.glob("*.pt"))
            if not pts:
                continue
            pay = torch.load(pts[0], map_location="cpu", weights_only=True)
            vol = pay["volume"].float() if isinstance(pay, dict) else pay.float()
            if spatial_dims == 2:
                while vol.dim() > 3:
                    vol = vol.squeeze(0)
                if vol.dim() == 2:
                    vol = vol.unsqueeze(0)
                vol = F.interpolate(
                    vol.unsqueeze(0),
                    size=(base_grid, base_grid),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                if vol.dim() == 5:
                    vol = vol.squeeze(0)
                vol = F.interpolate(
                    vol.unsqueeze(0),
                    size=(base_grid, base_grid, base_grid),
                    mode="trilinear",
                    align_corners=False,
                ).squeeze(0)
            (train_vols if idx < n_train else val_vols).append(vol)

    if not train_vols:
        return torch.empty(0), torch.empty(0)
    if not val_vols:
        val_vols = train_vols[-max(1, len(train_vols) // 5) :]
    return torch.stack(train_vols, dim=0), torch.stack(val_vols, dim=0)


def _synthetic_volumes(
    n: int, spatial_dims: int, grid: int, seed: int = 42
) -> torch.Tensor:
    lin = torch.linspace(-1.0, 1.0, grid)
    coords = torch.meshgrid(*([lin] * spatial_dims), indexing="ij")
    vols: list[torch.Tensor] = []
    for k in range(n):
        g = torch.Generator().manual_seed(seed * 10007 + k)
        r2 = sum(
            (c * (1.0 + 0.15 * float(torch.rand(1, generator=g)) - 0.075)) ** 2
            for c in coords
        )
        r = torch.sqrt(r2)
        body = torch.sigmoid((0.80 - r) * 8.0)
        cavity = torch.sigmoid(
            (0.20 + 0.10 * float(torch.rand(1, generator=g)) - r) * 14.0
        )
        v = body - 0.45 * cavity
        for freq in (4.0, 8.0, 16.0):
            ph = 6.28318 * float(torch.rand(1, generator=g))
            v = v + 0.12 * torch.sin(freq * torch.pi * coords[0] + ph) * torch.cos(
                freq * torch.pi * coords[1] + ph
            ) * (r < 0.80)
        vols.append(v.unsqueeze(0))
    return torch.stack(vols, dim=0)


def _standin_jepa_latents(vols: torch.Tensor, dim: int, seed: int = 42) -> torch.Tensor:
    pool = (
        F.adaptive_avg_pool3d(vols, 4)
        if vols.dim() == 5
        else F.adaptive_avg_pool2d(vols, 8)
    )
    flat = pool.flatten(1)
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn((flat.shape[1], dim), generator=g, device=flat.device) / (
        flat.shape[1] ** 0.5
    )
    return F.normalize(flat @ proj, p=2, dim=-1)


def run_stage3a(
    cfg: dict[str, Any],
    device: torch.device,
    allow_synthetic: bool,
    grid_override: int | None,
) -> int:
    tr_cfg = cfg.get("training", {})
    epochs = int(tr_cfg.get("epochs", 20))
    batch_size = int(tr_cfg.get("batch_size", 4))
    lr = float(tr_cfg.get("lr", 2e-4))
    seed = int(tr_cfg.get("seed", 42))
    torch.manual_seed(seed)

    for branch_name, b_cfg in cfg.get("branches", {}).items():
        s_dims = int(b_cfg.get("spatial_dims", 3))
        grid = int(grid_override or b_cfg.get("base_grid", 128 if s_dims == 3 else 512))
        from mulbio.data.discovery import discover_cohorts, is_auto

        modality = str(b_cfg.get("modality", "im/brain"))
        raw_cohorts = b_cfg.get("cohorts")
        cohorts = (
            discover_cohorts(modality, REPO_ROOT / "datasets")
            if (not raw_cohorts or is_auto(raw_cohorts))
            else list(raw_cohorts)
        )

        train_v, val_v = _discover_tier3_volumes(cohorts, modality, s_dims, grid)
        if train_v.numel() == 0:
            if not allow_synthetic:
                print(
                    f"[STAGE3A:{branch_name}] Skipping (no Tier-3 volumes for {cohorts}; pass --allow-synthetic-smoke)."
                )
                continue
            train_v = _synthetic_volumes(16, s_dims, grid, seed=seed)
            val_v = _synthetic_volumes(4, s_dims, grid, seed=seed + 99)

        ae = ImagingSpatialAutoencoder(
            spatial_dims=s_dims,
            in_channels=int(b_cfg.get("in_channels", 1)),
            latent_channels=int(b_cfg.get("latent_channels", 4)),
            downsample_factor=int(b_cfg.get("downsample_factor", 4)),
            base_ch=int(b_cfg.get("base_ch", 32)),
            ch_mult=tuple(int(m) for m in b_cfg.get("ch_mult", [1, 2])),
            kl_weight=float(b_cfg.get("kl_weight", 1e-6)),
        ).to(device)

        loss_cfg = b_cfg.get("losses", {})
        sharp_fn = SpatialSharpnessLoss(
            l1_weight=float(loss_cfg.get("l1_weight", 1.0)),
            mse_weight=0.5,
            slice_2_5d_lpips_weight=float(
                loss_cfg.get(
                    "slice_2_5d_lpips_weight", loss_cfg.get("lpips_2d_weight", 0.2)
                )
            ),
            grad_3d_edge_weight=float(loss_cfg.get("grad_3d_edge_weight", 0.1)),
        ).to(device)

        gan_w = float(
            loss_cfg.get(
                "patch_gan_3d_weight", loss_cfg.get("patch_gan_2d_weight", 0.0)
            )
        )
        disc_start = int(loss_cfg.get("disc_start_epoch", 5))
        disc = (
            SpatialPatchDiscriminator(
                spatial_dims=s_dims, in_channels=ae.in_channels, base_ch=32
            ).to(device)
            if gan_w > 0.0
            else None
        )

        from mulbio.data.image_augment import (
            AugmentedVolumeDataset,
            ImageAugmentConfig,
            ImageAugmentor,
        )
        from mulbio.device import default_pin_memory

        aug_block = b_cfg.get("augmentation", tr_cfg.get("augmentation", {}))
        if not isinstance(aug_block, dict):
            aug_block = {}
        aug_preset = str(
            b_cfg.get(
                "augment_preset",
                aug_block.get("preset", tr_cfg.get("augment_preset", "stage3a_ae")),
            )
        )
        aug_dev_mode = str(
            b_cfg.get(
                "augment_device",
                aug_block.get("device", tr_cfg.get("augment_device", "cpu")),
            )
        ).lower()
        aug_cfg = ImageAugmentConfig.from_preset(
            aug_preset,
            device=aug_dev_mode,
            downsample_factor=ae.downsample_factor,
            overrides=aug_block.get("params") if isinstance(aug_block.get("params"), dict) else aug_block,
        )
        run_aug_on_cpu = aug_cfg.device == "cpu"
        gpu_augmentor = ImageAugmentor(aug_cfg) if (aug_cfg.enabled and not run_aug_on_cpu) else None

        num_workers = int(tr_cfg.get("num_workers", tr_cfg.get("_num_workers", 0)))
        pin_mem = default_pin_memory(device)

        opt_ae = torch.optim.AdamW(ae.parameters(), lr=lr)
        opt_d = (
            torch.optim.AdamW(disc.parameters(), lr=lr) if disc is not None else None
        )
        loader = DataLoader(
            AugmentedVolumeDataset(train_v, aug_cfg, run_on_cpu=run_aug_on_cpu),
            batch_size=min(batch_size, len(train_v)),
            shuffle=True,
            num_workers=num_workers if (run_aug_on_cpu and len(train_v) > 1) else 0,
            pin_memory=pin_mem,
        )
        print(
            f"[STAGE3A:{branch_name}] Augmentation preset={aug_cfg.preset} "
            f"exec_device={aug_cfg.device} (max_shift={aug_cfg.max_shift_voxels}, "
            f"clean_target={aug_cfg.clean_photometric_target}, workers={loader.num_workers})"
        )

        for ep in range(1, epochs + 1):
            ae.train()
            ep_loss = 0.0
            for batch_in, batch_tgt in loader:
                v_in = batch_in.to(device, non_blocking=pin_mem)
                v_tgt = batch_tgt.to(device, non_blocking=pin_mem)
                if gpu_augmentor is not None:
                    v_in, v_tgt = gpu_augmentor.augment_batch_pair(v_in)
                out = ae(v_in)
                sh = sharp_fn(out.reconstruction, v_tgt)
                g_loss = sh.loss + ae.kl_weight * out.kl_loss

                if disc is not None and opt_d is not None and ep >= disc_start:
                    disc.train()
                    opt_d.zero_grad(set_to_none=True)
                    d_loss = hinge_d_loss(
                        disc(v_tgt), disc(out.reconstruction.detach())
                    )
                    d_loss.backward()
                    opt_d.step()
                    g_loss = g_loss + gan_w * hinge_g_loss(disc(out.reconstruction))

                opt_ae.zero_grad(set_to_none=True)
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
                opt_ae.step()
                ep_loss += float(g_loss.detach().cpu().item())

            if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
                print(
                    f"[STAGE3A:{branch_name}] Epoch {ep}/{epochs} | loss={ep_loss / max(1, len(loader)):.5f}"
                )

        ae.eval()
        with torch.no_grad():
            v_val = val_v.to(device)
            recon_val = ae(v_val).reconstruction
            val_psnr = psnr(recon_val, v_val)
            eval_mm = max(6.0, 2.0 * 192.0 / grid)
            ret = detail_retention(
                recon_val, v_val, feature_mm=eval_mm, fov_mm=192.0, grid=grid
            )

        saved = _save_weights(ae.state_dict(), REPO_ROOT / str(b_cfg["output_ckpt"]))
        print(
            f"[STAGE3A:{branch_name}] Held-out PSNR={val_psnr:.2f} dB | "
            f"retention@{eval_mm:.0f}mm={ret:.3f} | saved -> {saved}"
        )
    return 0


def run_stage3b(
    cfg: dict[str, Any],
    device: torch.device,
    allow_synthetic: bool,
    grid_override: int | None,
) -> int:
    tr_cfg = cfg.get("training", {})
    epochs = int(tr_cfg.get("epochs", 20))
    batch_size = int(tr_cfg.get("batch_size", 4))
    lr = float(tr_cfg.get("lr", 3e-4))
    seed = int(tr_cfg.get("seed", 42))
    torch.manual_seed(seed)

    rf_cfg = cfg.get("imaging_rectified_flow", {})
    cond_dim = int(rf_cfg.get("conditioning_dim", 256))
    out_dir = REPO_ROOT / str(tr_cfg.get("output_dir", "checkpoints/stage3_decoders"))
    out_dir.mkdir(parents=True, exist_ok=True)

    from mulbio.data.discovery import discover_cohorts, is_auto

    for branch_name, s_dims, default_down, modality in (
        ("brain_3d", 3, 4, "im/brain"),
        ("chest_2d", 2, 8, "im/chest"),
    ):
        if branch_name not in rf_cfg:
            continue
        b_cfg = rf_cfg[branch_name]
        raw_cohorts = b_cfg.get("cohorts", cfg.get("cohorts"))
        cohorts = (
            discover_cohorts(modality, REPO_ROOT / "datasets")
            if (not raw_cohorts or is_auto(raw_cohorts))
            else list(raw_cohorts)
        )
        ae_ckpt = REPO_ROOT / str(b_cfg["spatial_ae_ckpt"])

        try:
            sd = _load_weights(ae_ckpt, device)
            ae = _infer_spatial_ae_from_state_dict(sd).to(device)
            ae.load_state_dict(sd, strict=True)
            print(
                f"[STAGE3B:{branch_name}] Loaded frozen Stage-3A Spatial AE <- {ae_ckpt}"
            )
        except FileNotFoundError:
            if not allow_synthetic:
                print(
                    f"[STAGE3B:{branch_name}] Skipping (Stage-3A checkpoint missing: {ae_ckpt})."
                )
                continue
            stages = default_down.bit_length() - 1
            ae = ImagingSpatialAutoencoder(
                spatial_dims=s_dims,
                in_channels=1,
                latent_channels=int(b_cfg["latent_shape"][0]),
                downsample_factor=default_down,
                base_ch=16,
                ch_mult=tuple(min(4, 2**i) for i in range(stages)),
            ).to(device)

        lat_edge = int(b_cfg["latent_shape"][1])
        grid = int(grid_override or (lat_edge * ae.downsample_factor))
        if grid % ae.downsample_factor != 0:
            grid = max(
                ae.downsample_factor * 4,
                (grid // ae.downsample_factor) * ae.downsample_factor,
            )

        train_v, _ = _discover_tier3_volumes(cohorts, modality, s_dims, grid)
        if train_v.numel() == 0:
            if not allow_synthetic:
                print(
                    f"[STAGE3B:{branch_name}] Skipping (no Tier-3 volumes for {cohorts})."
                )
                continue
            train_v = _synthetic_volumes(16, s_dims, grid, seed=seed)

        z_train = _standin_jepa_latents(train_v, cond_dim, seed=seed)

        flow = SpatialLatentRectifiedFlow(
            spatial_ae=ae,
            spatial_dims=s_dims,
            base_grid=grid,
            jepa_dim=cond_dim,
            unet_base_ch=int(b_cfg.get("unet_base_ch", 64)),
            unet_ch_mult=tuple(int(m) for m in b_cfg.get("unet_ch_mult", [1, 2, 4])),
            attn_resolutions=tuple(int(r) for r in b_cfg.get("attn_resolutions", [8])),
            cfg_drop_prob=float(rf_cfg.get("cfg_drop_prob", 0.10)),
            default_guidance_scale=float(rf_cfg.get("default_guidance_scale", 1.5)),
            ode_solver=rf_cfg.get("ode_solver", "midpoint"),
            default_sample_steps=int(rf_cfg.get("default_sample_steps", 32)),
            time_sampling=rf_cfg.get("time_sampling", "logit_normal"),
        ).to(device)

        mean_l, scale_l = flow.calibrate_latent_stats(
            train_v[: min(16, len(train_v))].to(device)
        )
        print(
            f"[STAGE3B:{branch_name}] Calibrated latent shift={mean_l:.4f}, scale={scale_l:.4f}"
        )

        trainable = [p for p in flow.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            trainable, lr=lr, weight_decay=float(tr_cfg.get("weight_decay", 0.01))
        )
        loader = DataLoader(
            TensorDataset(train_v, z_train),
            batch_size=min(batch_size, len(train_v)),
            shuffle=True,
        )

        t0 = time.time()
        for ep in range(1, epochs + 1):
            flow.train()
            ep_mse = 0.0
            for bv, bz in loader:
                opt.zero_grad(set_to_none=True)
                fout = flow.forward_flow(bv.to(device), bz.to(device))
                fout.loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                ep_mse += float(fout.velocity_mse.detach().cpu().item())
            if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
                print(
                    f"[STAGE3B:{branch_name}] Epoch {ep}/{epochs} | "
                    f"velocity_mse={ep_mse / max(1, len(loader)):.5f} ({time.time() - t0:.1f}s)"
                )

        flow.eval()
        with torch.no_grad():
            z_probe = z_train[:2].to(device)
            u_vec = torch.zeros((2, flow.nuisance_dim), device=device)
            v_a = flow.sample(z_probe, u=u_vec, num_steps=8)
            v_b = flow.sample(z_probe.clone(), u=u_vec, num_steps=8)
            id_mse = float(F.mse_loss(v_a, v_b).cpu().item())

        saved = _save_weights(
            flow.state_dict(), out_dir / f"rectified_flow_{branch_name}.safetensors"
        )
        print(
            f"[STAGE3B:{branch_name}] Fixed-u `age + 0` MSE={id_mse:.2e} | saved -> {saved}"
        )

    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--stage", choices=["3a", "3b"], required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-synthetic-smoke", action="store_true")
    p.add_argument("--grid-override", type=int, default=None)
    args = p.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    dev = resolve_device(args.device)
    configure_backend(dev)
    print(f"[STAGE{args.stage}] device={describe_device(dev)}")
    if args.stage == "3a":
        return run_stage3a(cfg, dev, args.allow_synthetic_smoke, args.grid_override)
    return run_stage3b(cfg, dev, args.allow_synthetic_smoke, args.grid_override)


if __name__ == "__main__":
    raise SystemExit(main())
