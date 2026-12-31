"""Unit tests for PreprocessedDirectoryDataset and PairedMultimodalDataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import zarr
from tests.conftest import zarr_write_array
from torch.utils.data import DataLoader

from mulbio.data.preprocessed import (
    PairedMultimodalDataset,
    PreprocessedDirectoryDataset,
)


def _populate_mock_preprocessed_tree(root: Path) -> None:
    for ds, sid in (("1000_genomes", "HG00096"), ("bridge_cohort", "SUBJ01")):
        zpath = root / "gen" / ds / sid / "whole_genome.zarr"
        zpath.parent.mkdir(parents=True, exist_ok=True)
        grp = zarr.open_group(str(zpath), mode="w")
        zarr_write_array(
            grp, "calldata/GT", np.ones((128, 1, 2), dtype=np.int8), (64, 1, 2)
        )
        zarr_write_array(
            grp, "variants/POS", np.arange(128, dtype=np.int64) * 100, (64,)
        )

    for ds, sid in (("oasis", "OAS30001"), ("bridge_cohort", "SUBJ01")):
        ipath = root / "im" / "brain" / ds / sid / "patches.pt"
        ipath.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"subject_id": sid, "patches": torch.randn(8, 512)}, ipath)

    for ds, sid in (
        ("mimic_iv", "10000032"),
        ("eicu", "002-100"),
        ("bridge_cohort", "SUBJ01"),
    ):
        epath = root / "ehr" / ds / sid / "trajectory.pt"
        epath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "subject_id": sid,
                "code_ids": torch.tensor([12, 45, 99], dtype=torch.long),
                "values": torch.tensor([0.5, -1.2, 0.1], dtype=torch.float32),
                "timestamps": torch.tensor([0.0, 4.5, 12.0], dtype=torch.float32),
                "event_observed": torch.tensor(1, dtype=torch.long),
            },
            epath,
        )


def test_unimodal_preprocessed_directory_datasets(tmp_path: Path) -> None:
    prep_root = tmp_path / "preprocessed"
    _populate_mock_preprocessed_tree(prep_root)

    gen_ds = PreprocessedDirectoryDataset(
        "gen", preprocessed_root=prep_root, genomic_window_size=64
    )
    assert len(gen_ds) == 2
    g_batch = next(iter(DataLoader(gen_ds, batch_size=2)))
    assert g_batch["positions"].shape == (2, 64)
    assert g_batch["dosages"].shape == (2, 64)

    im_ds = PreprocessedDirectoryDataset("im", preprocessed_root=prep_root)
    assert len(im_ds) == 2
    i_batch = next(iter(DataLoader(im_ds, batch_size=2)))
    assert i_batch["patches"].shape == (2, 8, 512)

    ehr_ds = PreprocessedDirectoryDataset(
        "ehr",
        preprocessed_root=prep_root,
        datasets=["mimic_iv", "eicu"],
        ehr_max_events=16,
    )
    assert len(ehr_ds) == 2
    e_batch = next(iter(DataLoader(ehr_ds, batch_size=2)))
    assert e_batch["code_ids"].shape == (2, 16)
    assert e_batch["padding_mask"].shape == (2, 16)


def test_paired_multimodal_bridge_dataset(tmp_path: Path) -> None:
    prep_root = tmp_path / "preprocessed"
    _populate_mock_preprocessed_tree(prep_root)

    paired = PairedMultimodalDataset(
        dataset_name="bridge_cohort",
        preprocessed_root=prep_root,
        genomic_window_size=64,
        ehr_max_events=16,
    )
    assert len(paired) == 1
    sample = paired[0]
    assert sample["subject_id"] == "SUBJ01"
    assert sample["available_modalities"] == ["ehr", "gen", "im"]
    assert sample["gen"]["dosages"].shape == (64,)
    assert sample["im"]["patches"].shape == (8, 512)
    assert sample["ehr"]["code_ids"].shape == (16,)


def test_a_group_where_an_array_belongs_names_the_subject(tmp_path: Path) -> None:
    """Zarr 3 types `Group.__getitem__` as `Array | Group`, because a path in a
    store may hold either. A store built with the wrong layout would otherwise
    fail later, on an attribute access, without saying which subject or path.
    """
    import zarr

    from mulbio.data.preprocessed import _zarr_array

    grp = zarr.open_group(str(tmp_path / "w.zarr"), mode="w")
    grp.create_group("calldata/GT")
    with pytest.raises(ValueError, match="SUBJ01"):
        _zarr_array(grp, "calldata/GT", "SUBJ01")
