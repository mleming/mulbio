"""Unified PyTorch Dataset loaders scanning `data/preprocessed/{im,ehr,gen}/<dataset>/<subject_id>/`."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

from mulbio.data.imaging import normalize_body_part

ModalityCode = Literal["gen", "im", "ehr"]

_ARTIFACT_NAMES: dict[ModalityCode, str] = {
    "gen": "whole_genome.zarr",
    "im": "patches.pt",
    "ehr": "trajectory.pt",
}


@dataclass(frozen=True)
class SubjectArtifact:
    """Discovered per-subject preprocessed artifact on disk.

    Attributes:
        modality: Modality directory key (`"gen"`, `"im"`, or `"ehr"`).
        dataset_name: Cohort name (e.g., `"1000_genomes"`, `"mimic_iv"`, `"oasis"`).
        subject_id: Subject folder identifier.
        artifact_path: Full path to `whole_genome.zarr`, `patches.pt`, or `trajectory.pt`.
    """

    modality: ModalityCode
    dataset_name: str
    subject_id: str
    artifact_path: Path
    body_part: str | None = None


def _zarr_array(group: zarr.Group, name: str, subject_id: str) -> zarr.Array:
    """Fetch one array out of a Zarr group, refusing a nested group.

    Zarr 3 types `Group.__getitem__` as `Array | Group`, because a path inside a
    store may hold either. The code below indexes and reads `.shape`, so a group
    there would fail somewhere less obvious -- and a store built with the wrong
    layout is a real way to arrive at one. Checking turns that into a named
    subject and a named path.
    """
    node = group[name]
    if not isinstance(node, zarr.Array):
        raise ValueError(
            f"Subject {subject_id}: {name!r} in the Zarr store is a group, not an "
            "array. The store was built with an unexpected layout."
        )
    return node


def _iter_cohort_dirs(
    mod_dir: Path, expected_name: str
) -> Iterator[tuple[str | None, Path]]:
    """Yield `(body_part, dataset_dir)` for flat and `im/<body_part>/` nested layouts.

    Tier-2 and Tier-3 imaging is partitioned by anatomy
    (`im/<body_part>/<dataset>/<subject_id>/`), while `gen`, `ehr` and older flat imaging
    exports are `<modality>/<dataset>/<subject_id>/`. Detection is structural rather than
    name-based, so a cohort whose name collides with a body part still resolves correctly.
    """
    for lvl1 in sorted(p for p in mod_dir.iterdir() if p.is_dir()):
        children = sorted(p for p in lvl1.iterdir() if p.is_dir())
        if any((child / expected_name).exists() for child in children):
            yield None, lvl1
            continue
        nested = [
            child
            for child in children
            if any((g / expected_name).exists() for g in child.iterdir() if g.is_dir())
        ]
        if not nested:
            yield None, lvl1
            continue
        try:
            body_part = normalize_body_part(lvl1.name)
        except ValueError:
            body_part = lvl1.name.strip().lower()
        for ds_dir in nested:
            yield body_part, ds_dir


def discover_subjects(
    preprocessed_root: Path | str,
    modality: ModalityCode,
    datasets: Sequence[str] | None = None,
) -> list[SubjectArtifact]:
    """Scan `preprocessed_root/<modality>/.../<subject_id>/` and return valid subject records.

    Handles both the flat `<modality>/<dataset>/<subject_id>/` layout and the anatomy-partitioned
    `im/<body_part>/<dataset>/<subject_id>/` layout written by the Tier-2 preprocessing scripts.

    Args:
        preprocessed_root: Path to `data/preprocessed`.
        modality: Target modality folder (`"gen"`, `"im"`, or `"ehr"`).
        datasets: Optional whitelist of dataset folder names (defaults to all present cohorts).

    Returns:
        Sorted list of `SubjectArtifact` entries ready for training.
    """
    mod_dir = Path(preprocessed_root) / modality
    if not mod_dir.is_dir():
        return []

    expected_name = _ARTIFACT_NAMES[modality]
    records: list[SubjectArtifact] = []
    allowed = set(datasets) if datasets is not None else None

    for body_part, ds_dir in _iter_cohort_dirs(mod_dir, expected_name):
        if allowed is not None and ds_dir.name not in allowed:
            continue
        for subj_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            art = subj_dir / expected_name
            if art.exists():
                records.append(
                    SubjectArtifact(
                        modality=modality,
                        dataset_name=ds_dir.name,
                        subject_id=subj_dir.name,
                        artifact_path=art,
                        body_part=body_part,
                    )
                )
    records.sort(key=lambda r: (r.dataset_name, r.subject_id, r.body_part or ""))
    return records


def _load_single_artifact(
    rec: SubjectArtifact,
    genomic_window_size: int = 1024,
    ehr_max_events: int = 128,
    deterministic_window: bool = False,
) -> dict[str, Any]:
    """Load and standardize a single subject artifact for batching."""
    if rec.modality == "gen":
        callset = zarr.open_group(str(rec.artifact_path), mode="r")
        gt_arr = _zarr_array(callset, "calldata/GT", rec.subject_id)
        pos_arr = _zarr_array(callset, "variants/POS", rec.subject_id)
        total = int(gt_arr.shape[0])
        if total < genomic_window_size:
            raise ValueError(
                f"Subject {rec.subject_id} has {total} variants < genomic_window_size={genomic_window_size}."
            )
        if deterministic_window or total == genomic_window_size:
            start = 0
        else:
            start = int(torch.randint(0, total - genomic_window_size + 1, (1,)).item())
        end = start + genomic_window_size

        gt_win = np.asarray(gt_arr[start:end, 0, :])
        pos_win = np.asarray(pos_arr[start:end])
        dosages = (
            torch.as_tensor(gt_win, dtype=torch.float32).clamp(min=0.0).sum(dim=-1)
        )
        positions = torch.as_tensor(pos_win, dtype=torch.long)
        return {
            "subject_id": rec.subject_id,
            "dataset": rec.dataset_name,
            "positions": positions,
            "dosages": dosages,
        }

    if rec.modality == "im":
        payload = torch.load(rec.artifact_path, map_location="cpu", weights_only=False)
        return {
            "subject_id": rec.subject_id,
            "dataset": rec.dataset_name,
            "patches": payload["patches"].float(),
        }

    payload = torch.load(rec.artifact_path, map_location="cpu", weights_only=False)
    raw_codes = payload["code_ids"].long()[:ehr_max_events]
    raw_vals = payload["values"].float()[:ehr_max_events]
    raw_times = payload["timestamps"].float()[:ehr_max_events]
    n = int(raw_codes.shape[0])

    code_ids = torch.zeros(ehr_max_events, dtype=torch.long)
    values = torch.zeros(ehr_max_events, dtype=torch.float32)
    timestamps = torch.zeros(ehr_max_events, dtype=torch.float32)
    padding_mask = torch.ones(ehr_max_events, dtype=torch.bool)

    if n > 0:
        code_ids[:n] = raw_codes
        values[:n] = raw_vals
        timestamps[:n] = raw_times
        padding_mask[:n] = False

    return {
        "subject_id": rec.subject_id,
        "dataset": rec.dataset_name,
        "code_ids": code_ids,
        "values": values,
        "timestamps": timestamps,
        "padding_mask": padding_mask,
        "event_observed": payload.get(
            "event_observed", torch.tensor(0, dtype=torch.long)
        ),
    }


class PreprocessedDirectoryDataset(Dataset[dict[str, Any]]):
    """Auto-discovering PyTorch Dataset for unimodal JEPA training on `data/preprocessed/`.

    Scans `data/preprocessed/<modality>/<dataset_name>/<subject_id>/` across one or more
    cohorts (e.g., combining `mimic_iv` and `eicu` automatically under `modality="ehr"`,
    or `oasis` and `abide` under `modality="im"`).

    Args:
        modality: `"gen"`, `"im"`, or `"ehr"`.
        preprocessed_root: Root directory holding `{im,ehr,gen}/` (defaults to `./data/preprocessed`).
        datasets: Optional list of cohort names to include (defaults to all discovered cohorts).
        genomic_window_size: Contiguous variant window sampled per genomic `__getitem__`.
        ehr_max_events: Padded/truncated sequence length for EHR trajectories.
        deterministic_window: If `True`, always slice from variant index `0` (useful for eval/tests).
    """

    def __init__(
        self,
        modality: ModalityCode,
        preprocessed_root: Path | str = "datasets/preprocessed",
        datasets: Sequence[str] | None = None,
        genomic_window_size: int = 1024,
        ehr_max_events: int = 128,
        deterministic_window: bool = False,
    ) -> None:
        self.modality: ModalityCode = modality
        self.preprocessed_root = Path(preprocessed_root)
        self.genomic_window_size = genomic_window_size
        self.ehr_max_events = ehr_max_events
        self.deterministic_window = deterministic_window
        self.records = discover_subjects(
            self.preprocessed_root, modality=modality, datasets=datasets
        )

    def __len__(self) -> int:
        """Return total discovered subjects across selected cohorts.

        Returns:
            Number of indexed subject artifacts, summed over every cohort
            selected by `datasets`.
        """
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Load standardized batchable tensors for subject `idx`.

        Args:
            idx: Record index in `[0, len(self))`, across all selected cohorts.

        Returns:
            A mapping of this modality's tensors plus the `subject_id` and
            cohort name, so a batch can be traced back to its source. For `gen`
            the window is sampled per call unless `deterministic_window` was set,
            so two reads of the same index can differ.
        """
        return _load_single_artifact(
            self.records[idx],
            genomic_window_size=self.genomic_window_size,
            ehr_max_events=self.ehr_max_events,
            deterministic_window=self.deterministic_window,
        )


class PairedMultimodalDataset(Dataset[dict[str, Any]]):
    """Aligns subjects sharing the same `<subject_id>` across 2 or 3 modalities for bridge training.

    Ideal for cross-modal `SharedLatentSpace` alignment on paired bridge cohorts (such as
    `MIMIC-IV` + `MIMIC-CXR`, `OASIS-3`, `ADNI`, or `TCGA`) where the same `subject_id`
    appears under multiple modality trees in `data/preprocessed/{im,ehr,gen}/<dataset>/`.

    Args:
        dataset_name: Bridge cohort name present under multiple modality directories.
        preprocessed_root: Path to `data/preprocessed`.
        modalities: Modalities to align (requires each returned subject to have >= `min_modalities`).
        min_modalities: Minimum number of present modalities per subject (default `2`).
        genomic_window_size: Variant window length for genomic data.
        ehr_max_events: Sequence length for padded EHR events.
    """

    def __init__(
        self,
        dataset_name: str,
        preprocessed_root: Path | str = "datasets/preprocessed",
        modalities: Sequence[ModalityCode] = ("gen", "im", "ehr"),
        min_modalities: int = 2,
        genomic_window_size: int = 1024,
        ehr_max_events: int = 128,
    ) -> None:
        self.dataset_name = dataset_name
        self.preprocessed_root = Path(preprocessed_root)
        self.genomic_window_size = genomic_window_size
        self.ehr_max_events = ehr_max_events

        by_sid: dict[str, dict[ModalityCode, SubjectArtifact]] = {}
        for mod in modalities:
            for rec in discover_subjects(
                self.preprocessed_root, modality=mod, datasets=[dataset_name]
            ):
                by_sid.setdefault(rec.subject_id, {})[mod] = rec

        self.paired_subjects: list[tuple[str, dict[ModalityCode, SubjectArtifact]]] = [
            (sid, mod_map)
            for sid, mod_map in sorted(by_sid.items())
            if len(mod_map) >= min_modalities
        ]

    def __len__(self) -> int:
        """Return number of subjects having at least `min_modalities` preprocessed artifacts.

        Returns:
            Number of indexed subjects. This is the complete-case count under
            `min_modalities`, not the cohort's total subject count.
        """
        return len(self.paired_subjects)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return a nested dictionary containing all available modalities for subject `idx`.

        Args:
            idx: Record index in `[0, len(self))`.

        Returns:
            A mapping keyed by modality code, each holding that modality's
            tensors, plus the shared `subject_id`. A subject missing one of the
            requested modalities simply lacks that key -- it is not padded with
            an empty tensor -- so a consumer must check before indexing. Only
            subjects with at least `min_modalities` present are indexed at all.
        """
        sid, mod_map = self.paired_subjects[idx]
        item: dict[str, Any] = {
            "subject_id": sid,
            "dataset": self.dataset_name,
            "available_modalities": sorted(mod_map.keys()),
        }
        for mod, rec in mod_map.items():
            item[mod] = _load_single_artifact(
                rec,
                genomic_window_size=self.genomic_window_size,
                ehr_max_events=self.ehr_max_events,
                deterministic_window=True,
            )
        return item
