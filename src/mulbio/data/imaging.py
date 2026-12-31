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
        raise ValueError(
            f"Expected 5D tensor (B, C, D, H, W), got shape {tuple(volume.shape)}."
        )
    b, c, d, h, w = volume.shape
    p = patch_size
    if (d % p != 0) or (h % p != 0) or (w % p != 0):
        raise ValueError(
            f"Volume spatial dimensions {(d, h, w)} must be divisible by patch_size={p}."
        )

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


CANONICAL_BODY_PARTS: tuple[str, ...] = (
    "brain",
    "head_neck",
    "chest",
    "cardiac",
    "abdomen",
    "pelvis",
    "spine",
    "msk",
    "breast",
    "retina",
    "whole_body",
)
DEFAULT_IMAGING_BODY_PART: str = "brain"

_BODY_PART_ALIASES: dict[str, str] = {
    "brain": "brain",
    "neuro": "brain",
    "cranium": "brain",
    "skull": "brain",
    "head": "brain",
    "head_neck": "head_neck",
    "headneck": "head_neck",
    "neck": "head_neck",
    "chest": "chest",
    "thorax": "chest",
    "lung": "chest",
    "lungs": "chest",
    "cxr": "chest",
    "cardiac": "cardiac",
    "heart": "cardiac",
    "abdomen": "abdomen",
    "abdominal": "abdomen",
    "liver": "abdomen",
    "pelvis": "pelvis",
    "pelvic": "pelvis",
    "prostate": "pelvis",
    "spine": "spine",
    "spinal": "spine",
    "msk": "msk",
    "knee": "msk",
    "shoulder": "msk",
    "extremity": "msk",
    "breast": "breast",
    "mammogram": "breast",
    "retina": "retina",
    "eye": "retina",
    "fundus": "retina",
    "oct": "retina",
    "whole_body": "whole_body",
    "wholebody": "whole_body",
    "total_body": "whole_body",
}


def normalize_body_part(
    body_part: str | None, default: str = DEFAULT_IMAGING_BODY_PART
) -> str:
    """Normalize an anatomical region label onto `CANONICAL_BODY_PARTS`."""
    if not body_part:
        return default
    cleaned = body_part.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in CANONICAL_BODY_PARTS:
        return cleaned
    if cleaned in _BODY_PART_ALIASES:
        return _BODY_PART_ALIASES[cleaned]
    raise ValueError(
        f"Unsupported imaging body_part={body_part!r}; expected one of {CANONICAL_BODY_PARTS}."
    )


def extract_im_body_part(
    rel_path: object, default: str = DEFAULT_IMAGING_BODY_PART
) -> str:
    """Extract `<body_part>` from `im/<body_part>/<file>` or `<sid>/im/<body_part>/<file>`."""
    parts = [p for p in str(rel_path).replace("\\", "/").split("/") if p and p != "."]
    if "im" in parts:
        idx = parts.index("im")
        if idx + 2 < len(parts):
            cand = parts[idx + 1].lower()
            return _BODY_PART_ALIASES.get(cand, cand)
    return default
