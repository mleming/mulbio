"""Unit tests for Stage 1.5 Generalized Orthogonal Procrustes Alignment."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mulbio.models.procrustes_align import (
    ProcrustesFitResult,
    ProcrustesPreAlign,
    fit_generalized_procrustes,
    scan_tier3_multimodal_subjects,
    solve_orthogonal_procrustes,
)


def _random_orthogonal(dim: int, generator: torch.Generator) -> torch.Tensor:
    mat = torch.randn((dim, dim), generator=generator)
    q, _ = torch.linalg.qr(mat)
    return q


def _build_partial_overlap_embeddings(
    dim: int = 24,
    noise_std: float = 0.02,
    seed: int = 42,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Build 4-modality embeddings across 3 partially overlapping cohorts + unpaired pool."""
    g = torch.Generator().manual_seed(seed)
    n_total = 360
    world_z = torch.randn((n_total, dim), generator=g)

    mods = ("im", "gen", "ehr_tab", "ehr_txt")
    true_q = {m: _random_orthogonal(dim, g) for m in mods}
    shifts = {m: torch.randn((dim,), generator=g) * 3.0 for m in mods}
    scales = {"im": 1.5, "gen": 0.4, "ehr_tab": 2.2, "ehr_txt": 0.8}

    embs: dict[str, dict[str, torch.Tensor]] = {m: {} for m in mods}
    for i in range(n_total):
        s_key = f"subj_{i:04d}"
        if i < 100:
            present = ("im", "gen", "ehr_tab")
        elif i < 200:
            present = ("im", "ehr_tab", "ehr_txt")
        elif i < 280:
            present = ("gen", "ehr_txt")
        else:
            # Unpaired single-modality subjects used for mean/RMS estimation
            present = (mods[i % len(mods)],)

        for m in present:
            eps = torch.randn((dim,), generator=g) * noise_std
            embs[m][s_key] = scales[m] * (true_q[m] @ world_z[i] + eps) + shifts[m]

    return embs, true_q


def test_solve_orthogonal_procrustes_recovers_exact_rotation() -> None:
    g = torch.Generator().manual_seed(7)
    dim = 16
    x = torch.randn((80, dim), generator=g)
    q_true = _random_orthogonal(dim, g)
    y = x @ q_true.T

    q_est = solve_orthogonal_procrustes(x, y)
    assert q_est.shape == (dim, dim)
    assert torch.allclose(q_est.T @ q_est, torch.eye(dim), atol=1e-5)
    assert torch.allclose(x @ q_est.T, y, atol=1e-4)


def test_solve_orthogonal_procrustes_proper_rotation_enforces_positive_det() -> None:
    g = torch.Generator().manual_seed(11)
    dim = 8
    x = torch.randn((64, dim), generator=g)
    # Construct an improper orthogonal matrix (reflection, det = -1)
    q_refl = _random_orthogonal(dim, g)
    if torch.linalg.det(q_refl) > 0:
        q_refl[:, -1] = -q_refl[:, -1]
    y = x @ q_refl.T

    q_od = solve_orthogonal_procrustes(x, y, proper_rotation=False)
    assert float(torch.linalg.det(q_od).item()) < 0.0

    q_sod = solve_orthogonal_procrustes(x, y, proper_rotation=True)
    assert float(torch.linalg.det(q_sod).item()) == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(q_sod.T @ q_sod, torch.eye(dim), atol=1e-5)


def test_solve_orthogonal_procrustes_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="matching 2D tensors"):
        solve_orthogonal_procrustes(torch.zeros(4, 8), torch.zeros(4, 6))
    with pytest.raises(ValueError, match="matching 2D tensors"):
        solve_orthogonal_procrustes(torch.zeros(8), torch.zeros(8))


def test_fit_generalized_procrustes_aligns_partial_overlap_modalities() -> None:
    embs, _ = _build_partial_overlap_embeddings(dim=24, noise_std=0.02, seed=42)
    fit = fit_generalized_procrustes(embs, anchor="ehr_tab")

    assert fit.anchor == "ehr_tab"
    assert fit.latent_dim == 24
    assert torch.allclose(fit.rotations["ehr_tab"], torch.eye(24), atol=1e-6)

    for m, q in fit.rotations.items():
        assert torch.allclose(q.T @ q, torch.eye(24), atol=1e-5), f"{m} rotation not orthogonal"

    # All 6 modality pairs should jump from near-zero to > 0.99 cosine similarity
    assert len(fit.post_cosine) == 6
    for pair, post_c in fit.post_cosine.items():
        assert post_c > 0.95, f"Expected >0.95 alignment for {pair}, got {post_c:.4f}"
        assert post_c > fit.pre_cosine[pair] + 0.5


def test_fit_generalized_procrustes_auto_selects_highest_coverage_anchor() -> None:
    embs, _ = _build_partial_overlap_embeddings(dim=12, seed=99)
    # Remove half of ehr_tab paired subjects so 'im' strictly leads paired coverage
    for i in range(0, 80):
        embs["ehr_tab"].pop(f"subj_{i:04d}", None)
    fit = fit_generalized_procrustes(embs, anchor=None)
    assert fit.anchor == "im"


def test_fit_generalized_procrustes_error_cases() -> None:
    with pytest.raises(ValueError, match="at least 2 modalities"):
        fit_generalized_procrustes({"im": {"s1": torch.ones(4)}})

    with pytest.raises(ValueError, match="No subjects share >= 2 modalities"):
        fit_generalized_procrustes(
            {
                "im": {"s1": torch.ones(4)},
                "gen": {"s2": torch.ones(4)},
            }
        )

    with pytest.raises(ValueError, match="Anchor modality"):
        fit_generalized_procrustes(
            {
                "im": {"s1": torch.randn(4), "s2": torch.randn(4)},
                "gen": {"s1": torch.randn(4), "s2": torch.randn(4)},
            },
            anchor="ehr_txt",
        )


def test_procrustes_save_load_roundtrip_and_pre_align_module(tmp_path: Path) -> None:
    embs, _ = _build_partial_overlap_embeddings(dim=16, noise_std=0.01, seed=123)
    fit = fit_generalized_procrustes(embs, anchor="im")

    ckpt_path = tmp_path / "stage1_5" / "procrustes_rotations.pt"
    fit.save(ckpt_path)
    assert ckpt_path.is_file()

    reloaded = ProcrustesFitResult.load(ckpt_path)
    assert reloaded.anchor == fit.anchor
    assert reloaded.latent_dim == fit.latent_dim
    assert reloaded.pair_counts == fit.pair_counts
    for m in fit.rotations:
        assert torch.allclose(reloaded.rotations[m], fit.rotations[m])
        assert torch.allclose(reloaded.means[m], fit.means[m])
        assert torch.allclose(reloaded.scales[m], fit.scales[m])

    pre_align = ProcrustesPreAlign.from_checkpoint(ckpt_path)
    # Buffers must be non-trainable
    assert list(pre_align.parameters()) == []

    # Verify batch alignment on shared subjects matches high cross-modal cosine
    shared = sorted(set(embs["im"]) & set(embs["gen"]))[:32]
    z_im = torch.stack([embs["im"][s] for s in shared])
    z_gen = torch.stack([embs["gen"][s] for s in shared])
    out = pre_align({"im": z_im, "gen": z_gen, "uncalibrated": torch.ones(32, 16)})

    cos_post = float(F.cosine_similarity(out["im"], out["gen"], dim=-1).mean().item())
    assert cos_post > 0.95
    # Uncalibrated modality passes through untouched
    assert torch.equal(out["uncalibrated"], torch.ones(32, 16))

    # Stage-2 checkpoint state_dict roundtrip compatibility
    stage2_blob = {
        "procrustes_align": pre_align.state_dict(),
        "procrustes_anchor": pre_align.anchor,
    }
    stage2_ckpt = tmp_path / "fusion_predictor.pt"
    torch.save(stage2_blob, stage2_ckpt)
    loaded_blob = torch.load(stage2_ckpt, map_location="cpu", weights_only=True)
    assert loaded_blob["procrustes_anchor"] == "im"
    restored = ProcrustesPreAlign(fit)
    restored.load_state_dict(loaded_blob["procrustes_align"])
    assert torch.allclose(restored.align_one("gen", z_gen), out["gen"])


def test_scan_tier3_multimodal_subjects(tmp_path: Path) -> None:
    adni = tmp_path / "adni"
    mimic = tmp_path / "mimic_iv"

    # Nested body-part layout under im/ plus standard flat layouts
    (adni / "im" / "brain").mkdir(parents=True)
    (adni / "gen").mkdir(parents=True)
    (adni / "ehr_tab").mkdir(parents=True)
    (mimic / "ehr_tab").mkdir(parents=True)
    (mimic / "ehr_txt").mkdir(parents=True)

    (adni / "im" / "brain" / "sub01.pt").write_bytes(b"")
    (adni / "gen" / "sub01.pt").write_bytes(b"")
    (adni / "ehr_tab" / "sub01.pt").write_bytes(b"")
    (adni / "gen" / "sub02.pt").write_bytes(b"")
    # Ignored files
    (adni / "gen" / ".hidden.pt").write_bytes(b"")
    (adni / "gen" / "tier3_manifest.pt").write_bytes(b"")

    (mimic / "ehr_tab" / "p100.pt").write_bytes(b"")
    (mimic / "ehr_txt" / "p100.pt").write_bytes(b"")

    index = scan_tier3_multimodal_subjects([adni, mimic, tmp_path / "missing_cohort"])

    assert set(index.keys()) == {"adni/sub01", "adni/sub02", "mimic_iv/p100"}
    assert set(index["adni/sub01"].keys()) == {"im", "gen", "ehr_tab"}
    assert set(index["adni/sub02"].keys()) == {"gen"}
    assert set(index["mimic_iv/p100"].keys()) == {"ehr_tab", "ehr_txt"}
