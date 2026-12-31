"""Unit tests for Genomic, Imaging, and EHR dataset classes."""

from __future__ import annotations

from pathlib import Path

import torch

from mulbio.data.ehr import EHRSequenceDataset, EHRVisitEvent
from mulbio.data.genomics import GenomicWindowDataset, compress_variant_sets
from mulbio.data.imaging import VolumePatchDataset, extract_3d_patches


def test_genomic_zarr_window_dataset(synthetic_zarr_path: Path) -> None:
    ds = GenomicWindowDataset.from_zarr_path(synthetic_zarr_path, window_size=64)
    assert len(ds) == 4
    pos, dos = ds[0]
    assert pos.shape == (64,)
    assert dos.shape == (64,)
    assert float(dos.min().item()) >= 0.0
    assert float(dos.max().item()) <= 2.0


def test_compress_variant_sets() -> None:
    pos = torch.arange(0, 256, dtype=torch.long).unsqueeze(0).expand(2, -1) * 100
    dos = torch.randint(0, 3, (2, 256)).float()
    centers, feats = compress_variant_sets(pos, dos, block_size=64)
    assert centers.shape == (2, 4)
    assert feats.shape == (2, 4, 4)


def test_volume_patch_dataset() -> None:
    vol = torch.randn(1, 16, 16, 16)
    ds = VolumePatchDataset([vol], patch_size=8)
    tokens = ds[0]
    assert tokens.shape == (8, 512)
    direct = extract_3d_patches(vol.unsqueeze(0), patch_size=8)
    assert direct.shape == (1, 8, 512)


def test_ehr_sequence_dataset() -> None:
    events = [
        EHRVisitEvent(code_id=10, value=1.2, hours_from_admission=0.5),
        EHRVisitEvent(code_id=42, value=-0.4, hours_from_admission=6.0),
    ]
    ds = EHRSequenceDataset([events], max_events=8)
    item = ds[0]
    assert item["code_ids"].shape == (8,)
    assert int((~item["padding_mask"]).sum().item()) == 2
