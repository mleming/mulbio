"""Tests for Stage-1 (`ImagingJEPA`) and Stage-3A (`ImagingSpatialAutoencoder`) augmentations."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from mulbio.data.image_augment import (
    AugmentedVolumeDataset,
    ImageAugmentConfig,
    ImageAugmentor,
    Stage1SubjectImageTransform,
    Stage1ViewImageTransform,
)


def test_presets_default_to_cpu_worker_execution() -> None:
    s1 = ImageAugmentConfig.from_preset("stage1_jepa", patch_size=16)
    s3 = ImageAugmentConfig.from_preset("stage3a_ae", downsample_factor=4)
    off = ImageAugmentConfig.from_preset("none")

    assert s1.device == "cpu" and s1.enabled is True
    assert s1.max_shift_voxels == 8 and s1.clean_photometric_target is False

    assert s3.device == "cpu" and s3.enabled is True
    assert s3.max_shift_voxels == 3 and s3.clean_photometric_target is True
    assert s3.intensity_prob == 0.0

    assert off.device == "cpu" and off.enabled is False


def test_stage1_view_transform_breaks_single_scan_identity_on_cpu() -> None:
    cfg = ImageAugmentConfig.from_preset("stage1_jepa", patch_size=16)
    tf = Stage1ViewImageTransform(cfg)

    vol = torch.zeros((1, 20, 20, 20), dtype=torch.float32)
    vol[:, 3:17, 3:17, 3:17] = torch.linspace(0.2, 2.0, 14**3).reshape(1, 14, 14, 14)
    shared_payload = {"volume": vol, "patches": torch.zeros((1, 8, 16)), "modality_subtype": "T1w"}

    out = tf({"modality": "im", "view1": shared_payload, "view2": shared_payload})
    assert not torch.allclose(out["view1"]["volume"], out["view2"]["volume"])
    assert "patches" not in out["view1"] and "patches" not in out["view2"]
    assert torch.equal(shared_payload["volume"], vol)


def test_stage1_subject_transform_augments_only_im_events() -> None:
    cfg = ImageAugmentConfig.from_preset("stage1_jepa", patch_size=8)
    tf = Stage1SubjectImageTransform(cfg)

    vol = torch.ones((1, 12, 12, 12), dtype=torch.float32)
    tab = torch.ones((4, 6), dtype=torch.float32)
    sample = {
        "events": [
            {"modality": "im", "payload": {"volume": vol.clone()}},
            {"modality": "ehr_tab", "payload": {"values": tab.clone()}},
        ]
    }
    out = tf(sample)
    assert out["events"][0]["payload"]["volume"].shape == vol.shape
    assert torch.equal(out["events"][1]["payload"]["values"], tab)


def test_stage3a_clean_target_shares_spatial_shift_without_photometric_noise() -> None:
    cfg = ImageAugmentConfig.from_preset(
        "stage3a_ae",
        downsample_factor=4,
        overrides={
            "shift_prob": 1.0,
            "affine_prob": 0.0,
            "bias_field_prob": 1.0,
            "noise_prob": 1.0,
            "noise_std_max": 0.08,
        },
    )
    aug = ImageAugmentor(cfg)
    vol = torch.zeros((1, 16, 16, 16), dtype=torch.float32)
    vol[:, 4:12, 4:12, 4:12] = 1.5

    inp, tgt = aug.augment_single_pair(vol, generator=torch.Generator().manual_seed(7))
    assert inp.shape == tgt.shape == vol.shape
    assert torch.allclose(torch.unique(tgt), torch.tensor([0.0, 1.5]))
    assert not torch.allclose(inp, tgt)


def test_multiworker_cpu_dataloader_and_gpu_batch_mode() -> None:
    vols = torch.randn((4, 1, 16, 16), dtype=torch.float32)
    cfg_cpu = ImageAugmentConfig.from_preset("stage3a_ae", device="cpu", downsample_factor=8)
    assert cfg_cpu.max_shift_voxels == 7

    loader = DataLoader(
        AugmentedVolumeDataset(vols, cfg_cpu, run_on_cpu=True),
        batch_size=2,
        shuffle=False,
        num_workers=2,
    )
    b_in, b_tgt = next(iter(loader))
    assert b_in.shape == b_tgt.shape == (2, 1, 16, 16)

    cfg_gpu = ImageAugmentConfig.from_preset("stage3a_ae", device="gpu", downsample_factor=8)
    ds_raw = AugmentedVolumeDataset(vols, cfg_gpu, run_on_cpu=False)
    r_in, r_tgt = ds_raw[0]
    assert torch.equal(r_in, vols[0]) and torch.equal(r_tgt, vols[0])
    g_in, g_tgt = ImageAugmentor(cfg_gpu).augment_batch_pair(vols[:2])
    assert g_in.shape == g_tgt.shape == (2, 1, 16, 16)
