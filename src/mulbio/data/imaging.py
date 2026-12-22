"""3D neuroimaging and 2D radiological patch dataset utilities."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset


def extract_3d_patches(volume: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    """Partition a 3D medical volume into non-overlapping flattened 3D patches.

    Args:
        volume: Float tensor of shape `(batch, channels, depth, height, width)`.
        patch_size: Cubic patch edge length `P` (each dimension must be divisible by `P`).

    Returns:
        Patch token tensor of shape `(batch, num_patches, channels * P^3)`.
    """
    if volume.ndim != 5:
        raise ValueError(f"Expected 5D tensor (B, C, D, H, W), got shape {tuple(volume.shape)}.")
    b, c, d, h, w = volume.shape
    p = patch_size
    if (d % p != 0) or (h % p != 0) or (w % p != 0):
        raise ValueError(f"Volume spatial dimensions {(d, h, w)} must be divisible by patch_size={p}.")

    nd, nh, nw = d // p, h // p, w // p
    patches = volume.view(b, c, nd, p, nh, p, nw, p)
    patches = patches.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
    return patches.view(b, nd * nh * nw, c * p * p * p)


class VolumePatchDataset(Dataset[torch.Tensor]):
    """In-memory or pre-loaded 3D neuroimaging dataset returning normalized patch tokens.

    Suitable for skull-stripped, MNI-registered T1/FLAIR MRI volumes from cohorts
    such as OASIS-3 and ABIDE.

    Args:
        volumes: Sequence of 4D tensors `(channels, depth, height, width)`.
        patch_size: Cubic patch edge length in voxels.
    """

    def __init__(self, volumes: Sequence[torch.Tensor], patch_size: int = 16) -> None:
        self.volumes = list(volumes)
        self.patch_size = patch_size

    def __len__(self) -> int:
        """Return number of scans in the dataset."""
        return len(self.volumes)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Return z-score intensity normalized 3D patch tokens `(num_patches, patch_dim)`."""
        vol = self.volumes[idx].float()
        std = vol.std().clamp(min=1e-6)
        norm_vol = (vol - vol.mean()) / std
        tokens = extract_3d_patches(norm_vol.unsqueeze(0), patch_size=self.patch_size)
        return tokens.squeeze(0)
