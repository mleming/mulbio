"""Tests for the unified `mulbio-view` executable (`mulbio.view`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mulbio.cli import main as mulbio_cli_main
from mulbio.view.cli import AmbiguousViewTargetError, detect_view_mode, main
from mulbio.view.medical import SliceState, combine_inputs, render_ansi_frame

SAMPLE_VCF = """##fileformat=VCFv4.2
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tHG00096
19\t44908684\t.\tT\tC\t99\tPASS\t.\tGT\t0|1
19\t44908822\t.\tC\tT\t99\tPASS\t.\tGT\t1|1
"""


def test_pyproject_registers_mulbio_view_console_script() -> None:
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'mulbio-view = "mulbio.view.cli:main"' in pyproject


def test_top_level_help_and_mulbio_view_subcommand(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "mulbio-view im" in out
    assert "mulbio-view gen" in out

    assert mulbio_cli_main(["view", "--help"]) == 0
    assert "mulbio-view" in capsys.readouterr().out


def test_auto_detection_across_medical_and_genomic_artifacts(tmp_path: Path) -> None:
    vcf_p = tmp_path / "chr19.vcf"
    vcf_p.write_text(SAMPLE_VCF, encoding="utf-8")
    assert detect_view_mode([str(vcf_p)]) == ("genomics", [str(vcf_p)])

    im_pt = tmp_path / "2010-05-01_d+00000_t1.pt"
    torch.save({"volume": torch.randn(1, 8, 8, 8), "modality_subtype": "T1w"}, im_pt)
    assert detect_view_mode([str(im_pt)]) == ("medical", [str(im_pt)])

    gen_pt = tmp_path / "custom_genome_payload.pt"
    torch.save(
        {
            "is_static": True,
            "window_bp": 50_000,
            "common_window_ids": torch.tensor([95_898], dtype=torch.long),
            "common_positions": torch.tensor(
                [19 * 250_000_000 + 44_908_684], dtype=torch.long
            ),
            "common_base_token_ids": torch.tensor([1], dtype=torch.long),
            "common_dosages": torch.tensor([1.0], dtype=torch.float32),
        },
        gen_pt,
    )
    assert detect_view_mode([str(gen_pt)]) == ("genomics", [str(gen_pt)])

    gen_npz = tmp_path / "variants.npz"
    np.savez(
        gen_npz,
        chrom_id=np.array([19], dtype=np.uint8),
        pos=np.array([44908684], dtype=np.int32),
        allele_hash=np.array([12345], dtype=np.uint64),
        dosage=np.array([1], dtype=np.uint8),
    )
    assert detect_view_mode([str(gen_npz)]) == ("genomics", [str(gen_npz)])

    im_npz = tmp_path / "phantom.npz"
    np.savez(im_npz, arr=np.zeros((8, 8, 8), dtype=np.float32))
    assert detect_view_mode([str(im_npz)]) == ("medical", [str(im_npz)])


def test_multimodal_subject_dir_disambiguation_and_subcommands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    subj = tmp_path / "002_S_0413"
    (subj / "im" / "brain").mkdir(parents=True)
    (subj / "gen").mkdir(parents=True)

    torch.save({"volume": torch.ones(1, 8, 8, 8)}, subj / "im" / "brain" / "scan.pt")
    torch.save(
        {
            "is_static": True,
            "window_bp": 50_000,
            "common_window_ids": torch.tensor([5001], dtype=torch.long),
            "common_positions": torch.tensor([250_050_100], dtype=torch.long),
            "common_base_token_ids": torch.tensor([2], dtype=torch.long),
            "common_dosages": torch.tensor([1.0], dtype=torch.float32),
        },
        subj / "gen" / "static_gen.pt",
    )

    with pytest.raises(AmbiguousViewTargetError):
        detect_view_mode([str(subj)])

    assert main([str(subj)]) == 2
    err = capsys.readouterr().err
    assert "mulbio-view im" in err and "mulbio-view gen" in err

    assert main(["im", str(subj), "--summary"]) == 0
    assert "(8, 8, 8)" in capsys.readouterr().out

    assert main(["gen", str(subj), "--summary"]) == 0
    assert "Subject : 002_S_0413" in capsys.readouterr().out


def test_medical_resampling_and_ansi_frame_need_no_scipy(tmp_path: Path) -> None:
    a = tmp_path / "a.npy"
    b = tmp_path / "b.npy"
    np.save(a, np.linspace(0.0, 1.0, 8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8))
    np.save(b, np.linspace(1.0, 0.0, 4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4))

    vol, is_rgb, _ = combine_inputs(
        [str(a), str(b)], rg_overlay=True, shuffle_slices=False
    )
    assert is_rgb is True and vol.shape == (8, 8, 8, 3)

    state = SliceState(X=vol, is_rgb=is_rgb, title="overlay", meta="test")
    frame = render_ansi_frame(state, term_cols=60, term_rows=20)
    assert "overlay" in frame and "▀" in frame
