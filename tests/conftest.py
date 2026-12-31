"""Synthetic in-memory fixtures for fast CI testing without external dataset access."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr


def zarr_write_array(
    group: zarr.Group, name: str, data: np.ndarray, chunks: tuple[int, ...]
) -> None:
    """Write one array into a Zarr group, across the v2/v3 API change.

    Zarr 3 removed `Group.create_dataset` in favour of `create_array`. Only the
    test fixtures ever wrote Zarr -- the library itself just opens groups and
    indexes them -- so this shim is what lets the pin span both majors, and with
    it Python 3.14, where no `numcodecs<0.16` wheel exists and building the
    vendored c-blosc fails under a C23 compiler.
    """
    if hasattr(group, "create_array"):
        group.create_array(name, shape=data.shape, dtype=data.dtype, chunks=chunks)[
            ...
        ] = data
    else:  # zarr < 3
        group.create_dataset(name, data=data, chunks=chunks)

@pytest.fixture()
def synthetic_zarr_path(tmp_path: Path) -> Path:
    """Create a tiny chunked 1000-Genomes-style Zarr store in `tmp_path`."""
    store_path = tmp_path / "HG00096_whole_genome.zarr"
    root = zarr.open_group(str(store_path), mode="w")

    num_variants = 256
    rng = np.random.default_rng(123)
    gt = rng.integers(low=-1, high=2, size=(num_variants, 1, 2), dtype=np.int8)
    pos = np.cumsum(
        rng.integers(low=10, high=500, size=(num_variants,)), dtype=np.int64
    )

    zarr_write_array(root, "calldata/GT", gt, (64, 1, 2))
    zarr_write_array(root, "variants/POS", pos, (64,))
    return store_path
