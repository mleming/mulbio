"""Tests for `<subject_id>/im/<body_part>/` Tier-3 discovery and compound modality filtering."""

from __future__ import annotations

from pathlib import Path

import torch

from mulbio.data.imaging import extract_im_body_part, normalize_body_part
from mulbio.data.splits import build_subject_dataset_splits


def test_body_part_normalization_and_extraction() -> None:
    assert normalize_body_part("BRAIN") == "brain"
    assert normalize_body_part("Thorax") == "chest"
    assert extract_im_body_part("im/brain/2000-01-01_d+00000_mpr1.pt") == "brain"
    assert (
        extract_im_body_part("002_S_0413/im/chest/2000-01-01_d+00000_cxr.pt") == "chest"
    )
    assert extract_im_body_part("im/legacy_flat_scan.pt") == "brain"


def test_tier3_nested_im_body_part_splits(tmp_path: Path) -> None:
    for idx in range(1, 5):
        sid = f"SUBJ_{idx:03d}"
        brain_dir = tmp_path / sid / "im" / "brain"
        chest_dir = tmp_path / sid / "im" / "chest"
        brain_dir.mkdir(parents=True)
        chest_dir.mkdir(parents=True)
        torch.save(
            {
                "volume": torch.zeros(1, 16, 16, 16),
                "body_part": "brain",
                "days_from_t0": torch.tensor(0.0),
            },
            brain_dir / "2000-01-01_d+00000_t1w.pt",
        )
        torch.save(
            {
                "volume": torch.zeros(1, 16, 16, 16),
                "body_part": "chest",
                "days_from_t0": torch.tensor(0.0),
            },
            chest_dir / "2000-01-01_d+00000_cxr.pt",
        )

    splits_all, _ = build_subject_dataset_splits(
        dataset="oasis",
        tier_root=tmp_path,
        index_source="scan",
        ratios=(0.5, 0.25, 0.25),
        seed=42,
        modalities=["im"],
    )
    sample_sid = splits_all["train"].subjects[0]
    recs_all = splits_all["train"].subject_events[sample_sid]
    assert {r.modality for r in recs_all} == {"im"}
    assert {r.body_part for r in recs_all} == {"brain", "chest"}

    splits_brain, _ = build_subject_dataset_splits(
        dataset="oasis",
        tier_root=tmp_path,
        index_source="scan",
        ratios=(0.5, 0.25, 0.25),
        seed=42,
        modalities=["im/brain"],
    )
    recs_brain = splits_brain["train"].subject_events[splits_brain["train"].subjects[0]]
    assert len(recs_brain) == 1
    assert recs_brain[0].body_part == "brain"
    assert recs_brain[0].sub_modality == "im/brain"
    assert "im/brain/" in recs_brain[0].rel_path
