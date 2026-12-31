"""End-to-end tests for the `mulbio` inference CLI.

Before these, nothing exercised the published entry point: `api.main` built the pipeline
with no encoders or decoders, so every inference path raised `RuntimeError: ... requires
...` and no test noticed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from mulbio.cli import main as cli_main
from mulbio.hub import MODEL_REGISTRY
from mulbio.inputs import MissingImagingDependency, read_genomics, require_nibabel
from mulbio.models.cvae_decoders import ImagingLatentCVAE, TabularLatentCVAE
from mulbio.models.genomic_jepa import GenomicJEPA
from mulbio.models.latent_space import SharedLatentSpace
from mulbio.pipeline import DECODER_IDS, infer_architecture, load_models
from mulbio.runner import main as run_main

VCF = """##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1
1\t10500\t.\tA\tG\t50\tPASS\t.\tGT\t0/1
1\t10645\t.\tC\tT\t50\tPASS\t.\tGT\t1/1
1\t11200\t.\tG\tA\t50\tPASS\t.\tGT\t0/0
"""


@pytest.fixture()
def vcf_path(tmp_path: Path) -> Path:
    p = tmp_path / "sample.vcf"
    p.write_text(VCF, encoding="utf-8")
    return p


@pytest.fixture(scope="module")
def weights_dir(tmp_path_factory) -> Path:
    """Small but architecturally non-default checkpoints, as real ones would be."""
    d = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)
    dim, grid = 32, 16
    modules = {
        "mulbio-genomic-jepa-base": GenomicJEPA(
            embed_dim=dim,
            block_size=8,
            num_heads=4,
            depth=1,
            predictor_depth=1,
            vocab_size=256,
            ntv3_dim=8,
        ),
        "mulbio-shared-latent-v1": SharedLatentSpace(dim, dim, dim, dim),
        "mulbio-imaging-decoder-v1": ImagingLatentCVAE(
            spatial_dims=3, in_channels=1, base_grid=grid, jepa_dim=dim, nuisance_dim=8
        ),
        "mulbio-ehr-tab-decoder-v1": TabularLatentCVAE(
            num_features=24, jepa_dim=dim, nuisance_dim=8
        ),
    }
    for name, mod in modules.items():
        save_file(
            {k: v.contiguous() for k, v in mod.state_dict().items()},
            str(d / f"{name}.safetensors"),
        )
    return d


def test_decoders_are_registered() -> None:
    """Without decoder entries nothing can be synthesised from Z."""
    for modality, model_id in DECODER_IDS.items():
        assert (
            model_id in MODEL_REGISTRY
        ), f"{modality} decoder {model_id} missing from registry"
        assert MODEL_REGISTRY[model_id].modality.endswith("_decoder")


def test_read_genomics_from_vcf(vcf_path: Path) -> None:
    payload = read_genomics(vcf_path, num_variants=8)
    assert payload["positions"].shape == (1, 8)
    assert payload["dosages"].shape == (1, 8)
    assert int(payload["n_variants_read"]) == 3
    # 0/1 -> 1, 1/1 -> 2, 0/0 -> 0
    assert payload["dosages"][0, :3].tolist() == [1.0, 2.0, 0.0]


def test_refuses_untrained_by_default(tmp_path: Path) -> None:
    """Decoding random weights yields a file that looks real and is not; require opt-in."""
    out = tmp_path / "brain.nii.gz"
    rc = run_main(
        ["--seed", "1", "--out-age", "5", "--image", "-o", str(out), "--offline"]
    )
    assert rc == 2
    assert not out.exists()


def test_untrained_output_is_labelled(tmp_path: Path) -> None:
    out = tmp_path / "brain.nii.gz"
    rc = run_main(
        [
            "--seed",
            "1",
            "--out-age",
            "5",
            "--image",
            "-o",
            str(out),
            "--offline",
            "--allow-untrained",
            "--latent-dim",
            "32",
            "--grid",
            "16",
        ]
    )
    assert rc == 0 and out.is_file()
    meta = json.loads(Path(str(out) + ".meta.json").read_text())
    assert meta["is_real_prediction"] is False
    assert "not a meaningful prediction" in meta["warning"]


def test_generate_image_at_age_with_local_weights(
    tmp_path: Path, weights_dir: Path
) -> None:
    """`mulbio --seed 42 --out-age 5 --image` — the headline generation path."""
    outs = {}
    for age in (5.0, 70.0):
        out = tmp_path / f"brain_{int(age)}.nii.gz"
        rc = run_main(
            [
                "--seed",
                "42",
                "--out-age",
                str(age),
                "--image",
                "-o",
                str(out),
                "--weights",
                str(weights_dir),
                "--offline",
                "--latent-dim",
                "32",
                "--grid",
                "16",
            ]
        )
        assert rc == 0, f"age {age} failed"
        assert out.is_file()
        meta = json.loads(Path(str(out) + ".meta.json").read_text())
        assert meta["is_real_prediction"] is True, meta["weights"]
        assert meta["age_out_years"] == age
        outs[age] = torch.load(out, weights_only=False) if out.suffix == ".pt" else out

    import nibabel as nib
    import numpy as np

    a = nib.load(str(tmp_path / "brain_5.nii.gz")).get_fdata()
    b = nib.load(str(tmp_path / "brain_70.nii.gz")).get_fdata()
    assert a.shape == b.shape
    assert np.abs(a - b).mean() > 1e-6, "target age had no effect on the decoded volume"


def test_genome_to_tabular_and_image(
    tmp_path: Path, weights_dir: Path, vcf_path: Path
) -> None:
    """Cross-modal: encode a genome, project into Z, decode another modality."""
    labs = tmp_path / "labs.json"
    rc = run_main(
        [
            "--genomics",
            str(vcf_path),
            "--ehr-tab",
            "-o",
            str(labs),
            "--weights",
            str(weights_dir),
            "--offline",
            "--latent-dim",
            "32",
        ]
    )
    assert rc == 0
    payload = json.loads(labs.read_text())
    assert len(payload["values"]) == 24
    assert payload["_provenance"]["is_real_prediction"] is True
    assert "sample.vcf" in payload["_provenance"]["source"]

    brain = tmp_path / "brain.nii.gz"
    rc = run_main(
        [
            "--genomics",
            str(vcf_path),
            "--image",
            "--out-age",
            "60",
            "-o",
            str(brain),
            "--weights",
            str(weights_dir),
            "--offline",
            "--latent-dim",
            "32",
            "--grid",
            "16",
        ]
    )
    assert rc == 0 and brain.is_file()


def test_latent_export(tmp_path: Path, weights_dir: Path, vcf_path: Path) -> None:
    out = tmp_path / "z.pt"
    rc = run_main(
        [
            "--genomics",
            str(vcf_path),
            "--latent",
            "-o",
            str(out),
            "--weights",
            str(weights_dir),
            "--offline",
            "--latent-dim",
            "32",
        ]
    )
    assert rc == 0
    payload = torch.load(out, weights_only=False)
    assert payload["z"].shape == (1, 32)
    assert abs(float(payload["z"].norm()) - 1.0) < 1e-4


def test_architecture_is_inferred_from_checkpoint(weights_dir: Path) -> None:
    """Registry defaults cannot describe a checkpoint; the shapes must be read back."""
    from safetensors.torch import load_file

    sd = load_file(str(weights_dir / "mulbio-genomic-jepa-base.safetensors"))
    arch = infer_architecture("mulbio-genomic-jepa-base", sd)
    assert arch["vocab_size"] == 256  # registry default is 65536
    assert arch["embed_dim"] == 32  # registry default is 256
    assert arch["ntv3_dim"] == 8  # registry default is 64

    models = load_models(
        modalities=("gen",),
        decoders=(),
        weights_dir=weights_dir,
        device="cpu",
        latent_dim=32,
        offline=True,
    )
    assert models.status.fully_pretrained, models.status.as_dict()


def test_mismatched_checkpoint_is_reported_not_silently_half_loaded(
    tmp_path: Path,
) -> None:
    """A checkpoint missing tensors must mark the component untrained, not load partially."""
    save_file(
        {"context_encoder.code_embed.weight": torch.randn(8, 4)},
        str(tmp_path / "mulbio-ehr-jepa-base.safetensors"),
    )
    models = load_models(
        modalities=("ehr_tab",),
        decoders=(),
        weights_dir=tmp_path,
        device="cpu",
        latent_dim=32,
        offline=True,
    )
    assert not models.status.fully_pretrained
    assert "encoder:ehr_tab" in models.status.untrained


def test_run_subcommand_help_does_not_crash() -> None:
    """`mulbio run --help` exited 2: argparse REMAINDER does not shield --help."""
    with pytest.raises(SystemExit) as exc:
        cli_main(["run", "--help"])
    assert exc.value.code == 0


def test_list_includes_encoders_and_decoders(capsys) -> None:
    assert cli_main(["list"]) == 0
    out = capsys.readouterr().out
    assert "mulbio-genomic-jepa-base" in out
    assert "mulbio-imaging-decoder-v1" in out


def test_missing_nibabel_is_explained_not_a_traceback(
    tmp_path: Path, monkeypatch
) -> None:
    """nibabel is an optional extra, so NIfTI paths must say how to get it.

    A plain `pip install mulbio` has no nibabel, and the README's first example writes
    a .nii.gz -- without this the user gets a bare ModuleNotFoundError from deep inside
    the write path, after the decode work has already been done.
    """
    monkeypatch.setitem(sys.modules, "nibabel", None)

    with pytest.raises(MissingImagingDependency) as exc:
        require_nibabel("Writing brain.nii.gz")
    assert "mulbio[imaging]" in str(exc.value)

    out = tmp_path / "brain.nii.gz"
    rc = run_main(
        [
            "--seed",
            "1",
            "--out-age",
            "5",
            "--image",
            "-o",
            str(out),
            "--offline",
            "--allow-untrained",
            "--latent-dim",
            "32",
            "--grid",
            "16",
        ]
    )
    assert rc == 3, "a missing optional dependency should be its own exit code"
    assert not out.exists()


def test_npy_output_needs_no_nibabel(
    tmp_path: Path, weights_dir: Path, monkeypatch
) -> None:
    """The .npy fallback the error message suggests must actually work without nibabel."""
    monkeypatch.setitem(sys.modules, "nibabel", None)
    out = tmp_path / "brain.npy"
    rc = run_main(
        [
            "--seed",
            "42",
            "--out-age",
            "5",
            "--image",
            "-o",
            str(out),
            "--weights",
            str(weights_dir),
            "--offline",
            "--latent-dim",
            "32",
            "--grid",
            "16",
        ]
    )
    assert rc == 0, "writing .npy must not require the imaging extra"
    assert out.is_file()

    import numpy as np

    assert np.load(out).ndim == 3
