"""Synthetic in-memory fixtures for fast CI testing without external dataset access."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import zarr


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

    root.create_dataset("calldata/GT", data=gt, chunks=(64, 1, 2))
    root.create_dataset("variants/POS", data=pos, chunks=(64,))
    return store_path
