"""Tests for `scripts/upload_hf.py` discovery, safetensors conversion, DUA leak scrubbing & Hub upload."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from mulbio.models.cvae_decoders import TabularLatentCVAE
from mulbio.models.fusion import ModalityFusionBlock
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.models.latent_space import SharedLatentSpace
from mulbio.models.spatial_autoencoder import ImagingSpatialAutoencoder
from mulbio.models.spatial_flow_decoder import SpatialLatentRectifiedFlow

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_upload_hf():
    spec = importlib.util.spec_from_file_location(
        "mulbio_upload_hf", REPO_ROOT / "scripts" / "upload_hf.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mulbio_upload_hf"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeCommitInfo:
    def __init__(self, repo_id: str, pr: bool = False) -> None:
        self.commit_url = f"https://huggingface.co/{repo_id}/commit/abc1234"
        self.pr_url = f"https://huggingface.co/{repo_id}/discussions/1" if pr else ""


class _FakeHfApi:
    def __init__(self) -> None:
        self.created_repos: list[dict[str, Any]] = []
        self.uploaded_folders: list[dict[str, Any]] = []

    def create_repo(
        self, *, repo_id: str, repo_type: str, private: bool, exist_ok: bool
    ) -> None:
        self.created_repos.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "private": private,
                "exist_ok": exist_ok,
            }
        )

    def upload_folder(
        self,
        *,
        repo_id: str,
        repo_type: str,
        folder_path: str,
        revision: str,
        commit_message: str,
        create_pr: bool,
    ) -> _FakeCommitInfo:
        staged = sorted(p.name for p in Path(folder_path).iterdir())
        self.uploaded_folders.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "files": staged,
                "revision": revision,
                "commit_message": commit_message,
                "create_pr": create_pr,
            }
        )
        return _FakeCommitInfo(repo_id, pr=create_pr)


def test_safetensors_roundtrip_and_metadata(tmp_path: Path) -> None:
    uhf = _load_upload_hf()
    src = {
        "w_fp32": torch.randn(8, 4, dtype=torch.float32),
        "w_bf16": torch.randn(4, 4, dtype=torch.bfloat16),
        "idx": torch.tensor([1, 2, 3], dtype=torch.int64),
    }
    out_p = uhf.save_safetensors_file(
        src, tmp_path / "model.safetensors", metadata={"arch": "test"}
    )
    loaded, meta = uhf.load_safetensors_file(out_p)
    assert meta.get("arch") == "test"
    assert set(loaded.keys()) == set(src.keys())
    assert torch.allclose(loaded["w_fp32"], src["w_fp32"])
    assert torch.equal(loaded["idx"], src["idx"])


def test_discovers_all_stages_strips_subject_ids_and_uploads_via_mock_hub(
    tmp_path: Path, monkeypatch
) -> None:
    uhf = _load_upload_hf()
    monkeypatch.setattr(uhf, "UPLOAD_LOG_PATH", tmp_path / "logs" / "hf_uploads.jsonl")

    ckpt_root = tmp_path / "checkpoints"
    staging_root = tmp_path / "staging"

    # 1. Stage 1 ImagingJEPA + sibling config_resolved.json (with local path) + splits_seed42.json (with DUA IDs!)
    s1_dir = ckpt_root / "stage1_im_brain"
    s1_dir.mkdir(parents=True)
    im_model = ImagingJEPA(
        in_channels=1, patch_size=8, embed_dim=64, num_heads=4, depth=2
    )
    uhf.save_safetensors_file(im_model.state_dict(), s1_dir / "jepa_im.safetensors")
    (s1_dir / "config_resolved.json").write_text(
        json.dumps(
            {
                "model": {
                    "modality": "im",
                    "embed_dim": 64,
                    "patch_size": 8,
                    "depth": 2,
                },
                "data": {
                    "dataset": ["adni", "oasis"],
                    "split_file": "/home/researcher/secret_vm/datasets/adni/3_tensor/splits_seed42.json",
                    "tier_root": "/home/researcher/secret_vm/datasets/adni/3_tensor",
                },
            }
        ),
        encoding="utf-8",
    )
    # Plant sensitive ADNI PTIDs and 7-digit UKB-like EIDs in splits_seed42.json: MUST NEVER reach staging!
    (s1_dir / "splits_seed42.json").write_text(
        json.dumps(
            {
                "dataset": "adni+oasis",
                "seed": 42,
                "splits": {
                    "train": ["002_S_0413", "011_S_0002", "1234567"],
                    "val": ["OAS30001"],
                    "test": ["002_S_0685"],
                },
            }
        ),
        encoding="utf-8",
    )

    # 2. Stage 2 `fusion_predictor.pt` bundle
    s2_dir = ckpt_root / "stage2_fusion"
    s2_dir.mkdir(parents=True)
    ls = SharedLatentSpace(genomic_dim=64, imaging_dim=64, ehr_dim=64, shared_dim=64)
    fb = ModalityFusionBlock(modalities=("im", "ehr_tab"), latent_dim=64, num_heads=4)
    torch.save(
        {
            "schema_version": "1.1",
            "stage": "stage2_fusion_predictor",
            "modalities": ["im", "ehr_tab"],
            "latent_dim": 64,
            "cohort_subjects": {"adni": 120, "mimic_iv": 300},
            "loaded_sources": {
                "im": ["/home/researcher/checkpoints/jepa_im.safetensors"]
            },
            "adapters": {"im.0.weight": torch.randn(64, 64)},
            "fusion": fb.state_dict(),
            "latent_space": ls.state_dict(),
            "final_loss": 0.412,
        },
        s2_dir / "fusion_predictor.pt",
    )

    # 3. Stage 3B Spatial Rectified Flow
    s3_dir = ckpt_root / "stage3_decoders"
    s3_dir.mkdir(parents=True)
    ae = ImagingSpatialAutoencoder(
        spatial_dims=3,
        base_ch=8,
        latent_channels=4,
        downsample_factor=4,
        ch_mult=(1, 2),
    )
    flow = SpatialLatentRectifiedFlow(
        spatial_ae=ae,
        spatial_dims=3,
        base_grid=16,
        jepa_dim=64,
        unet_base_ch=16,
        unet_ch_mult=(1, 2),
        num_res_blocks=1,
        attn_resolutions=(2,),
    )
    uhf.save_safetensors_file(
        flow.state_dict(), s3_dir / "rectified_flow_brain_3d.safetensors"
    )

    cands = uhf.discover_publish_candidates(ckpt_root)
    assert len(cands) == 3
    by_arch = {c.arch_class: c for c in cands}
    assert {"ImagingJEPA", "SharedLatentSpace", "SpatialLatentRectifiedFlow"} == set(
        by_arch.keys()
    )
    assert all(c.verdict == "PASS" for c in cands)

    # Verify split COUNTS were preserved while subject IDs & host paths were completely stripped!
    im_cand = by_arch["ImagingJEPA"]
    assert im_cand.split_counts == {"train": 3, "val": 1, "test": 1}

    fake_api = _FakeHfApi()
    rc = uhf.main(
        [
            "--ckpt-dir",
            str(ckpt_root),
            "--staging-dir",
            str(staging_root),
            "--namespace",
            "test-org",
            "--private",
            "--push",
        ],
        api_factory=lambda _tok: fake_api,
    )
    assert rc == 0
    assert len(fake_api.created_repos) == 3
    assert len(fake_api.uploaded_folders) == 3

    # Inspect staged files on disk to verify zero `.pt` files and zero leaked IDs / paths
    for staged_sub in staging_root.iterdir():
        assert (staged_sub / "model.safetensors").is_file()
        assert (staged_sub / "config.json").is_file()
        assert (staged_sub / "README.md").is_file()
        assert not list(
            staged_sub.glob("*.pt")
        ), "pickle .pt file leaked into HF staging bundle"
        for text_file in (staged_sub / "config.json", staged_sub / "README.md"):
            content = text_file.read_text(encoding="utf-8")
            assert "002_S_0413" not in content
            assert "1234567" not in content
            assert "/home/researcher" not in content

    # Stage 2 bundle also exported companion zero-pickle `stage2_fusion_adapters.safetensors`
    s2_staged = staging_root / "test-org__shared-latent-v1"
    assert (s2_staged / "stage2_fusion_adapters.safetensors").is_file()


def test_nan_checkpoint_is_blocked_and_ukb_generative_blocks_public_upload(
    tmp_path: Path, monkeypatch
) -> None:
    uhf = _load_upload_hf()
    monkeypatch.setattr(uhf, "UPLOAD_LOG_PATH", tmp_path / "logs" / "hf_uploads.jsonl")
    ckpt_root = tmp_path / "ckpts"
    ckpt_root.mkdir()

    # 1. Corrupt NaN checkpoint -> BLOCK
    bad_sd = {"context_encoder.patch_proj.weight": torch.tensor([[float("nan"), 1.0]])}
    uhf.save_safetensors_file(bad_sd, ckpt_root / "corrupt_im.safetensors")

    # 2. Generative CVAE trained on UK Biobank -> WARN + refuses PUBLIC upload without exemption
    ukb_dir = ckpt_root / "ukb_tab_dec"
    ukb_dir.mkdir()
    dec = TabularLatentCVAE(num_features=16, jepa_dim=32, nuisance_dim=8, hidden_dim=32)
    torch.save({"state_dict": dec.state_dict()}, ukb_dir / "cvae_ehr_tab.pt")
    (ukb_dir / "config_resolved.json").write_text(
        json.dumps({"data": {"dataset": ["uk_biobank"]}}),
        encoding="utf-8",
    )

    cands = uhf.discover_publish_candidates(ckpt_root)
    by_name = {c.source_path.name: c for c in cands}

    assert by_name["corrupt_im.safetensors"].verdict == "BLOCK"
    with pytest.raises(ValueError, match="Refusing to stage blocked"):
        uhf.stage_candidate_bundle(
            by_name["corrupt_im.safetensors"], "mulbio", tmp_path / "stage"
        )

    ukb_cand = by_name["cvae_ehr_tab.pt"]
    assert ukb_cand.verdict == "WARN"
    assert ukb_cand.requires_private_ukb

    fake_api = _FakeHfApi()
    with pytest.raises(PermissionError, match="Refusing PUBLIC upload"):
        uhf.upload_candidate_to_hub(
            ukb_cand,
            namespace="mulbio",
            token="hf_fake",
            private=False,
            staging_root=tmp_path / "stage",
            api_client=fake_api,
        )

    # Private upload succeeds cleanly
    receipt = uhf.upload_candidate_to_hub(
        ukb_cand,
        namespace="mulbio",
        token="hf_fake",
        private=True,
        staging_root=tmp_path / "stage",
        api_client=fake_api,
    )
    assert receipt["private"] is True
    assert receipt["repo_id"] == "mulbio/ehr-tab-decoder-v1"
