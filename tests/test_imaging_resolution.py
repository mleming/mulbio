"""The imaging decoder must not discard resolution silently.

`_resize_to_grid` resamples every volume onto `base_grid`. That step decides what the
model can represent at all: structure finer than twice the new voxel size is not
attenuated but unrepresentable, so a run could report a clean reconstruction loss
while being physically incapable of resolving the thing it was built to measure.
Measured over a 192 mm field of view, resampling 128^3 down and back keeps 84% of
24 mm detail, 52% of 12 mm, 7% of 6 mm (sulcal folding) and 2% of 3 mm (cortical
thickness).

The ETL stores 128^3. The stage-3 training default used to be 32, which keeps 1.6%
of the voxels and cannot resolve sulcal folding, let alone cortex.
"""

from __future__ import annotations

import warnings

import pytest
import torch

from mulbio.models.cvae_decoders import ImagingLatentCVAE


def model(base_grid: int) -> ImagingLatentCVAE:
    torch.manual_seed(0)
    return ImagingLatentCVAE(
        spatial_dims=3, base_grid=base_grid, jepa_dim=32, nuisance_dim=8, base_ch=8
    )


def test_downsampling_warns() -> None:
    m = model(32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.forward_elbo(torch.randn(1, 1, 128, 128, 128), torch.randn(1, 32))
    assert caught, "a 4x downsample passed silently"
    text = str(caught[0].message)
    assert "1.6%" in text, f"did not report how much was kept: {text}"
    assert "Nyquist" in text


def test_the_warning_fires_once_not_per_batch() -> None:
    """Per-batch warnings become spam, get filtered, and are then never read."""
    m = model(32)
    vol, z = torch.randn(1, 1, 128, 128, 128), torch.randn(1, 32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(4):
            m.forward_elbo(vol, z)
    assert len(caught) == 1, f"warned {len(caught)} times across 4 batches"


def test_no_warning_at_native_resolution() -> None:
    m = model(32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.forward_elbo(torch.randn(1, 1, 32, 32, 32), torch.randn(1, 32))
    assert not caught, "warned without resampling anything"


def test_no_warning_when_upsampling() -> None:
    """Upsampling invents nothing but discards nothing either."""
    m = model(64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.forward_elbo(torch.randn(1, 1, 32, 32, 32), torch.randn(1, 32))
    assert not caught, "warned about an upsample"


def test_default_keeps_the_resolution_the_etl_stores() -> None:
    """The ETL writes 128^3; the decoder default must not quietly throw that away."""
    m = ImagingLatentCVAE(spatial_dims=3, jepa_dim=32, nuisance_dim=8, base_ch=8)
    assert m.base_grid == 128, (
        f"default base_grid is {m.base_grid}, which silently discards "
        f"{1 - m.base_grid ** 3 / 128 ** 3:.1%} of every stored volume"
    )


@pytest.mark.parametrize("grid", [32, 64, 128])
def test_bottleneck_tracks_the_grid(grid: int) -> None:
    assert model(grid).bottleneck_grid == grid // 16


def test_a_full_resolution_forward_and_backward_runs() -> None:
    """128^3 is reachable, not merely nominal."""
    m = model(128)
    out = m.forward_elbo(torch.randn(1, 1, 128, 128, 128), torch.randn(1, 32))
    out.loss.backward()
    assert torch.isfinite(out.loss)


def test_stage3_cli_defaults_to_native_resolution() -> None:
    import ast
    import pathlib

    # Resolved from this file, not the working directory: the old relative path
    # silently read nothing whenever pytest ran from anywhere but the repo root.
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    src = (repo_root / "scripts" / "submit_job.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        args = [
            a
            for a in node.args
            if isinstance(a, ast.Constant) and a.value == "--base-grid"
        ]
        if not args:
            continue
        for kw in node.keywords:
            if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                found.append(int(kw.value.value))
    assert found, "--base-grid argument not found"
    assert all(
        v == 128 for v in found
    ), f"--base-grid defaults to {found}, expected 128"
