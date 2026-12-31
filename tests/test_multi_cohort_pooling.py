"""Tests for multi-cohort pooling (`dataset=["adni", "oasis", "abide", "openneuro"]`)."""

from __future__ import annotations

from pathlib import Path

import torch

from mulbio.data.dataset import (
    LongitudinalPairDataset,
    VisitViewDataset,
)
from mulbio.data.splits import build_subject_dataset_splits
from mulbio.data.utils import format_dataset_label, parse_dataset_list


def test_parse_and_format_dataset_spec() -> None:
    assert parse_dataset_list("oasis") == ["oasis"]
    assert parse_dataset_list("adni+oasis+abide+openneuro") == [
        "adni",
        "oasis",
        "abide",
        "openneuro",
    ]
    assert parse_dataset_list(["adni", "oasis", "adni"]) == ["adni", "oasis"]
    assert (
        format_dataset_label(["adni", "oasis", "openneuro"]) == "adni+oasis+openneuro"
    )


def test_pooled_brain_splits_and_views(tmp_path: Path) -> None:
    cohorts = ("adni", "oasis", "abide", "openneuro")
    cohort_subjects = {
        "adni": ["002_S_0413"],
        "oasis": [f"OAS1_{i:04d}" for i in range(1, 6)],
        "abide": ["sub-01", "sub-02", "sub-03", "sub-04"],
        "openneuro": [
            "sub-01",
            "ds007116_sub-02",
            "ds007116_sub-03",
            "ds007116_sub-04",
        ],
    }

    for c_name, sids in cohort_subjects.items():
        for sid in sids:
            brain_dir = tmp_path / c_name / "3_tensor" / sid / "im" / "brain"
            brain_dir.mkdir(parents=True)
            torch.save(
                {
                    "volume": torch.zeros(1, 8, 8, 8),
                    "body_part": "brain",
                    "days_from_t0": torch.tensor(0.0),
                },
                brain_dir / "2000-01-01_d+00000_t1w.pt",
            )
            torch.save(
                {
                    "volume": torch.zeros(1, 8, 8, 8),
                    "body_part": "brain",
                    "days_from_t0": torch.tensor(180.0),
                },
                brain_dir / "2000-06-29_d+00180_t1w.pt",
            )
        chest_dir = tmp_path / c_name / "3_tensor" / sids[0] / "im" / "chest"
        chest_dir.mkdir(parents=True)
        torch.save(
            {
                "volume": torch.zeros(1, 1, 16, 16),
                "body_part": "chest",
                "days_from_t0": torch.tensor(0.0),
            },
            chest_dir / "2000-01-01_d+00000_cxr.pt",
        )

    pooled_sf = tmp_path / "pooled_splits_seed42.json"
    splits, assignment = build_subject_dataset_splits(
        dataset=list(cohorts),
        tier_root=tmp_path,
        index_source="scan",
        ratios=(0.6, 0.2, 0.2),
        seed=42,
        split_file=pooled_sf,
        modalities=["im/brain"],
    )

    assert pooled_sf.is_file()
    all_assigned = (
        set(assignment["train"]) | set(assignment["val"]) | set(assignment["test"])
    )
    assert len(all_assigned) == 14
    assert "abide:sub-01" in all_assigned and "openneuro:sub-01" in all_assigned
    assert "adni:002_S_0413" in assignment["train"]

    assert not (set(assignment["train"]) & set(assignment["val"]))
    assert not (set(assignment["train"]) & set(assignment["test"]))
    assert not (set(assignment["val"]) & set(assignment["test"]))

    sample = splits["train"][0]
    assert sample["dataset"] in cohorts
    assert all(ev["body_part"] == "brain" for ev in sample["events"])

    view_ds = VisitViewDataset.from_subject_dataset(
        splits["train"], sample_unit="cohort", is_train=True
    )
    assert len(view_ds) == len(splits["train"])
    v_item = view_ds[0]
    assert v_item["dataset"] in cohorts and tuple(v_item["view1"]["volume"].shape) == (
        1,
        8,
        8,
        8,
    )

    pair_ds = LongitudinalPairDataset(
        dataset=list(cohorts),
        tier_root=tmp_path,
        index_source="scan",
        context_modalities=("im/brain",),
        target_modalities=("im/brain",),
        subject_ids=assignment["train"],
        min_delta_days=1.0,
    )
    assert len(pair_ds) == len(assignment["train"])
    p_item = pair_ds[0]
    assert float(p_item["delta_days"].item()) == 180.0
