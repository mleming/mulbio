"""Longitudinal EHR event sequence structures and PyTorch Dataset classes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class EHRVisitEvent:
    """Single timestamped clinical measurement or coded event in a patient trajectory.

    Attributes:
        code_id: Integer token index representing an ICD diagnosis, medication, or lab item.
        value: Standardized continuous measurement value (e.g., z-scored lab or vital; `0.0` if discrete).
        hours_from_admission: Elapsed time in hours since index hospital/ICU admission.
    """

    code_id: int
    value: float
    hours_from_admission: float


class EHRSequenceDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch Dataset padding or truncating longitudinal EHR trajectories to `max_events`.

    Designed for harmonized hospital and ICU timelines from MIMIC-IV and eICU-CRD.

    Args:
        patients: Sequence of per-patient `EHRVisitEvent` lists.
        max_events: Fixed sequence length for batching.
    """

    def __init__(
        self, patients: Sequence[Sequence[EHRVisitEvent]], max_events: int = 128
    ) -> None:
        self.patients = list(patients)
        self.max_events = max_events

    def __len__(self) -> int:
        """Return number of patient trajectories."""
        return len(self.patients)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Encode a single patient's clinical event history into padded tensors.

        Returns:
            Dictionary containing `code_ids` `(max_events,)`, `values` `(max_events,)`,
            `timestamps` `(max_events,)`, and boolean `padding_mask` `(max_events,)`
            where `True` indicates padded positions.
        """
        events = list(self.patients[idx])[: self.max_events]
        n = len(events)

        code_ids = torch.zeros(self.max_events, dtype=torch.long)
        values = torch.zeros(self.max_events, dtype=torch.float32)
        timestamps = torch.zeros(self.max_events, dtype=torch.float32)
        padding_mask = torch.ones(self.max_events, dtype=torch.bool)

        if n > 0:
            code_ids[:n] = torch.tensor([e.code_id for e in events], dtype=torch.long)
            values[:n] = torch.tensor([e.value for e in events], dtype=torch.float32)
            timestamps[:n] = torch.tensor(
                [e.hours_from_admission for e in events], dtype=torch.float32
            )
            padding_mask[:n] = False

        return {
            "code_ids": code_ids,
            "values": values,
            "timestamps": timestamps,
            "padding_mask": padding_mask,
        }
