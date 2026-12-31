"""Genomic Zarr window dataset and hierarchical variant set grouping utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset


class GenomicWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset yielding fixed-length windows of variants directly from a Zarr store.

    Designed for whole-genome sequencing (WGS) profiles converted from 1000 Genomes
    or clinical VCFs into chunked Zarr arrays (`calldata/GT` and `variants/POS`).

    Args:
        gt_array: Zarr array or NumPy array of shape `(num_variants, 1, ploidy)`.
        pos_array: Zarr array or NumPy array of genomic coordinates `(num_variants,)`.
        window_size: Number of contiguous variants per window token block.
    """

    def __init__(self, gt_array: Any, pos_array: Any, window_size: int = 1024) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be a positive integer.")
        self.gt_array = gt_array
        self.pos_array = pos_array
        self.window_size = window_size
        self.num_windows = int(self.gt_array.shape[0]) // window_size

    @classmethod
    def from_zarr_path(
        cls, zarr_path: Path | str, window_size: int = 1024
    ) -> GenomicWindowDataset:
        """Open a local Zarr group in read-only mode and wrap it as a `GenomicWindowDataset`.

        Args:
            zarr_path: Filesystem path to `<subject>_whole_genome.zarr`.
            window_size: Number of variants per window.

        Returns:
            Initialized `GenomicWindowDataset`.
        """
        callset = zarr.open_group(str(zarr_path), mode="r")
        return cls(
            callset["calldata/GT"], callset["variants/POS"], window_size=window_size
        )

    def __len__(self) -> int:
        """Return total number of full genomic windows in the subject store."""
        return self.num_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice a single window from Zarr and compute diploid alternate allele dosage.

        Args:
            idx: Window index in `[0, len(self))`.

        Returns:
            Tuple `(positions, dosages)` where `positions` is `torch.long` of shape
            `(window_size,)` and `dosages` is `torch.float32` of shape `(window_size,)`
            with values in `{0.0, 1.0, 2.0}` (missing `-1` calls clipped to `0.0`).
        """
        if idx < 0 or idx >= self.num_windows:
            raise IndexError(
                f"Window index {idx} out of range for {self.num_windows} windows."
            )

        start = idx * self.window_size
        end = start + self.window_size

        gt_window = np.asarray(self.gt_array[start:end, 0, :])
        pos_window = np.asarray(self.pos_array[start:end])

        gt_tensor = (
            torch.as_tensor(gt_window, dtype=torch.float32).clamp(min=0.0).sum(dim=-1)
        )
        pos_tensor = torch.as_tensor(pos_window, dtype=torch.long)
        return pos_tensor, gt_tensor


def compress_variant_sets(
    positions: torch.Tensor,
    dosages: torch.Tensor,
    block_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group fine-grained variant windows into coarse hierarchical set descriptors.

    Aggregates `sequence_len` variants into `sequence_len // block_size` set blocks
    summarizing mean locus position, alternate allele burden, heterozygosity rate,
    and maximum dosage—providing compact tokens for Genomic JEPA context/target masking.

    Args:
        positions: Long tensor of base-pair coordinates with shape `(batch, seq_len)`.
        dosages: Float tensor of allele dosages (`0`, `1`, `2`) with shape `(batch, seq_len)`.
        block_size: Number of variants grouped per hierarchical block.

    Returns:
        Tuple `(block_centers, block_features)` where `block_centers` has shape
        `(batch, num_blocks)` and `block_features` has shape `(batch, num_blocks, 4)`.
    """
    batch_size, seq_len = dosages.shape
    num_blocks = seq_len // block_size
    if num_blocks == 0:
        raise ValueError(f"seq_len ({seq_len}) must be >= block_size ({block_size}).")

    trimmed_len = num_blocks * block_size
    pos_blocks = (
        positions[:, :trimmed_len].float().view(batch_size, num_blocks, block_size)
    )
    dos_blocks = (
        dosages[:, :trimmed_len].float().view(batch_size, num_blocks, block_size)
    )

    block_centers = pos_blocks.mean(dim=-1)
    alt_burden = dos_blocks.mean(dim=-1)
    het_fraction = (dos_blocks == 1.0).float().mean(dim=-1)
    hom_alt_fraction = (dos_blocks >= 2.0).float().mean(dim=-1)
    local_span = (
        (pos_blocks.max(dim=-1).values - pos_blocks.min(dim=-1).values)
        .clamp(min=1.0)
        .log1p()
    )

    block_features = torch.stack(
        [alt_burden, het_fraction, hom_alt_fraction, local_span], dim=-1
    )
    return block_centers, block_features
