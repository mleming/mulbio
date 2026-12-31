"""Readers that turn user-supplied files into the payloads each JEPA encoder expects.

Kept deliberately permissive: a genome may arrive as a VCF, a Tier-3 `.pt`, a sparse
`.npz` from `2_preprocess.py`, or a two-column text file of positions and dosages, and all
four should reach `GenomicJEPA.encode` without the caller converting anything first.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from mulbio._env import install_hint

GENOMIC_SUFFIXES = (".vcf", ".vcf.gz", ".npz", ".pt", ".tsv", ".csv", ".txt", ".zarr")
IMAGING_SUFFIXES = (".nii", ".nii.gz", ".pt", ".npy")

NIFTI_SUFFIXES = (".nii", ".nii.gz")


class MissingImagingDependency(RuntimeError):
    """Raised when NIfTI I/O is requested but the optional imaging extra is absent."""


def require_nibabel(action: str) -> Any:
    """Import nibabel, or explain how to get it.

    nibabel is in the optional `imaging` extra, not the core dependencies, so a plain
    `pip install mulbio` followed by the README's first example would otherwise hit a
    bare ModuleNotFoundError traceback at the point the file is written.
    """
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover - exercised via the simulated test
        raise MissingImagingDependency(
            f"{action} needs nibabel, which ships in the optional imaging extra.\n"
            f"{install_hint('mulbio[imaging]')}\n"
            "Or choose a .npy output path, which needs only numpy."
        ) from exc
    return nib


def _pad_or_trim(x: torch.Tensor, length: int, pad_value: float = 0.0) -> torch.Tensor:
    if x.shape[-1] >= length:
        return x[..., :length]
    pad = torch.full((*x.shape[:-1], length - x.shape[-1]), pad_value, dtype=x.dtype)
    return torch.cat([x, pad], dim=-1)


def read_genomics(
    path: Path, num_variants: int = 1024, sample: str | None = None
) -> dict[str, torch.Tensor]:
    """Load variant positions and alt dosages as `(1, num_variants)` tensors."""
    path = Path(path)
    name = path.name.lower()

    if name.endswith(".pt"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            for pk, dk in (
                ("positions", "dosages"),
                ("pos", "dosage"),
                ("variant_pos", "variant_dosage"),
            ):
                if pk in payload and dk in payload:
                    pos = torch.as_tensor(payload[pk]).flatten().long()
                    dos = torch.as_tensor(payload[dk]).flatten().float()
                    break
            else:
                raise ValueError(
                    f"{path} has no positions/dosages pair; keys={sorted(payload)[:8]}"
                )
        else:
            raise ValueError(f"{path} does not contain a payload dict")

    elif name.endswith(".npz"):
        import numpy as np

        with np.load(path) as data:
            keys = set(data.files)
            pos_key = next(
                (k for k in ("pos", "positions", "variant_pos") if k in keys), None
            )
            dos_key = next(
                (k for k in ("dosage", "dosages", "alt_dosage") if k in keys), None
            )
            if pos_key is None or dos_key is None:
                raise ValueError(
                    f"{path} lacks position/dosage arrays; found {sorted(keys)[:8]}"
                )
            pos = torch.as_tensor(data[pos_key]).flatten().long()
            dos = torch.as_tensor(data[dos_key]).flatten().float()

    elif name.endswith((".vcf", ".vcf.gz")):
        pos, dos = _read_vcf(path, num_variants=num_variants, sample=sample)

    elif name.endswith((".tsv", ".csv", ".txt")):
        sep = "," if name.endswith(".csv") else None
        rows = [
            ln.split(sep) if sep else ln.split()
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
        pos = torch.tensor([int(float(r[0])) for r in rows], dtype=torch.long)
        dos = torch.tensor([float(r[1]) for r in rows], dtype=torch.float32)
    else:
        raise ValueError(
            f"unsupported genomic input {path.suffix!r}; expected one of {GENOMIC_SUFFIXES}"
        )

    if pos.numel() == 0:
        raise ValueError(f"{path} yielded no variants")
    order = torch.argsort(pos)
    pos, dos = pos[order], dos[order]
    return {
        "positions": _pad_or_trim(
            pos.unsqueeze(0), num_variants, pad_value=int(pos[-1])
        ),
        "dosages": _pad_or_trim(dos.unsqueeze(0), num_variants, pad_value=0.0),
        "n_variants_read": torch.tensor(int(order.numel())),
    }


def _read_vcf(
    path: Path, num_variants: int, sample: str | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream a VCF with cyvcf2 when present, else parse the text directly."""
    try:
        from cyvcf2 import VCF  # type: ignore[import-not-found]

        vcf = VCF(str(path), samples=[sample] if sample else None)
        positions: list[int] = []
        dosages: list[float] = []
        for var in vcf:
            if len(positions) >= num_variants:
                break
            gts = var.genotypes
            if not gts:
                continue
            gt = gts[0]
            positions.append(int(var.POS))
            dosages.append(
                float(
                    (1 if gt[0] == 1 else 0) + (1 if len(gt) > 1 and gt[1] == 1 else 0)
                )
            )
        return torch.tensor(positions, dtype=torch.long), torch.tensor(
            dosages, dtype=torch.float32
        )
    except ImportError:
        pass

    import gzip

    opener = gzip.open if path.name.endswith(".gz") else open
    positions, dosages = [], []
    sample_col: int | None = None
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:  # type: ignore[operator]
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\n").split("\t")
                if sample and sample in cols:
                    sample_col = cols.index(sample)
                elif len(cols) > 9:
                    sample_col = 9
                continue
            if len(positions) >= num_variants:
                break
            f = line.rstrip("\n").split("\t")
            if len(f) < 2:
                continue
            try:
                pos_v = int(f[1])
            except ValueError:
                continue
            dose = 0.0
            if sample_col is not None and len(f) > sample_col:
                gt = f[sample_col].split(":", 1)[0].replace("|", "/")
                dose = float(sum(1 for a in gt.split("/") if a == "1"))
            positions.append(pos_v)
            dosages.append(dose)
    return torch.tensor(positions, dtype=torch.long), torch.tensor(
        dosages, dtype=torch.float32
    )


def read_imaging(
    path: Path, patch_size: int = 8, grid: int = 64
) -> dict[str, torch.Tensor]:
    """Load a volume and patchify it for `ImagingJEPA.encode`."""
    from mulbio.data.imaging import extract_3d_patches

    path = Path(path)
    name = path.name.lower()
    if name.endswith(NIFTI_SUFFIXES):
        import numpy as np

        nib = require_nibabel(f"Reading {path.name}")
        img = nib.as_closest_canonical(nib.load(str(path)))
        arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
        vol = torch.from_numpy(arr)[None, None]
        affine = torch.from_numpy(np.asarray(img.affine, dtype=np.float32))
    elif name.endswith(".npy"):
        import numpy as np

        vol = torch.from_numpy(np.load(path).astype("float32"))[None, None]
        affine = torch.eye(4)
    elif name.endswith(".pt"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        vol = (
            payload["volume"]
            if isinstance(payload, dict) and "volume" in payload
            else payload
        )
        vol = torch.as_tensor(vol).float()
        while vol.ndim < 5:
            vol = vol.unsqueeze(0)
        affine = torch.eye(4)
    else:
        raise ValueError(
            f"unsupported imaging input {path.suffix!r}; expected one of {IMAGING_SUFFIXES}"
        )

    vol = torch.nn.functional.interpolate(
        vol, size=(grid, grid, grid), mode="trilinear", align_corners=False
    )
    lo, hi = float(vol.min()), float(vol.max())
    if hi > lo:
        vol = (vol - lo) / (hi - lo)
    return {
        "volume": vol,
        "patches": extract_3d_patches(vol, patch_size=patch_size),
        "affine": affine,
    }


def read_ehr_tab(path: Path, max_events: int = 256) -> dict[str, torch.Tensor]:
    """Load a tabular trajectory as code/value/timestamp tensors."""
    path = Path(path)
    if path.name.endswith(".pt"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        codes = torch.as_tensor(payload["code_ids"]).flatten().long()
        values = torch.as_tensor(payload["values"]).flatten().float()
        times = (
            torch.as_tensor(payload.get("timestamps", torch.zeros_like(values)))
            .flatten()
            .float()
        )
    elif path.suffix in (".csv", ".tsv"):
        sep = "," if path.suffix == ".csv" else "\t"
        rows = [
            ln.split(sep)
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lower().startswith(("code", "#"))
        ]
        codes = torch.tensor([int(float(r[0])) for r in rows], dtype=torch.long)
        values = torch.tensor([float(r[1]) for r in rows], dtype=torch.float32)
        times = torch.tensor(
            [float(r[2]) if len(r) > 2 else 0.0 for r in rows], dtype=torch.float32
        )
    else:
        raise ValueError(
            f"unsupported tabular input {path.suffix!r}; expected .pt, .csv or .tsv"
        )

    return {
        "code_ids": _pad_or_trim(codes.unsqueeze(0), max_events, pad_value=0).long(),
        "values": _pad_or_trim(values.unsqueeze(0), max_events, pad_value=0.0),
        "timestamps": _pad_or_trim(times.unsqueeze(0), max_events, pad_value=0.0),
    }
