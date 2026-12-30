"""The fusion objective must reference the inputs and must make collapse costly.

Stage 2's previous loss had neither property: with `world_dynamics` zero-init it
reduced to `MSE(z, normalize(z))`, for which any constant unit-norm vector scores a
perfect zero. These tests fail if either property is lost again.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mulbio.models.fusion_objective import FusionObjective

MODS = ("im", "ehr_tab", "ehr_txt", "gen")
B, D = 64, 32


def latents(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {m: torch.randn(B, D, generator=g) for m in MODS}


def obj() -> FusionObjective:
    torch.manual_seed(0)
    return FusionObjective(MODS, latent_dim=D)


# ------------------------------------------------------------------ anti-collapse


def test_a_collapsed_latent_is_penalised() -> None:
    """The failure the old objective scored as perfect."""
    o = obj()
    lat = latents()
    constant = F.normalize(torch.randn(1, D), p=2, dim=-1).repeat(B, 1)
    varied = torch.randn(B, D)
    assert o(constant, lat).var_loss.item() > o(varied, lat).var_loss.item()
    assert o(constant, lat).var_loss.item() > 0.5, "a constant latent barely penalised"


def test_variance_hinge_is_inactive_once_the_floor_is_met() -> None:
    o = obj()
    healthy = torch.randn(B, D) * 2.0  # std ~2, above gamma=1
    assert o(healthy, latents()).var_loss.item() == pytest.approx(0.0, abs=1e-6)


def test_covariance_penalty_fires_on_duplicated_dimensions() -> None:
    o = obj()
    lat = latents()
    g = torch.Generator().manual_seed(1)
    independent = torch.randn(B, D, generator=g)
    duplicated = independent[:, :1].repeat(1, D)  # every dimension identical
    assert o(duplicated, lat).cov_loss.item() > o(independent, lat).cov_loss.item()


# ------------------------------------------------------- reconstruction references inputs


def test_reconstruction_rewards_a_latent_that_carries_the_modalities() -> None:
    """Measured on HELD-OUT rows: with enough capacity a head memorises any mapping on
    the rows it trained on, so only generalisation distinguishes an informative latent
    from an unrelated one."""
    g = torch.Generator().manual_seed(7)
    n = 256
    factor = torch.randn(n, D, generator=g)          # shared content across modalities
    lat = {m: factor + 0.5 * torch.randn(n, D, generator=g) for m in MODS}
    informative = factor                              # a latent that carries it
    unrelated = torch.randn(n, D, generator=g)        # one that does not
    tr, te = slice(0, 192), slice(192, n)

    def heldout_recon(z: torch.Tensor) -> float:
        torch.manual_seed(0)
        o = FusionObjective(MODS, latent_dim=D)
        opt = torch.optim.Adam(o.parameters(), lr=0.02)
        lat_tr = {m: v[tr] for m, v in lat.items()}
        for _ in range(300):
            opt.zero_grad()
            o(z[tr], lat_tr).recon_loss.backward()
            opt.step()
        with torch.no_grad():
            return float(o(z[te], {m: v[te] for m, v in lat.items()}).recon_loss)

    good, bad = heldout_recon(informative), heldout_recon(unrelated)
    assert good < bad, (
        f"held-out reconstruction did not prefer the informative latent "
        f"({good:.4f} vs {bad:.4f}); the objective may not reference its inputs"
    )


def test_targets_are_detached() -> None:
    """Stage-1 trunks are frozen in stage 2; the objective must not drag them."""
    o = obj()
    lat = {m: z.clone().requires_grad_(True) for m, z in latents().items()}
    o(torch.randn(B, D, requires_grad=True), lat).loss.backward()
    assert all(z.grad is None for z in lat.values()), "gradient reached the modality latents"


def test_a_large_scale_modality_does_not_dominate() -> None:
    """Targets are standardised per modality, so scale alone must not shift the loss."""
    o = obj()
    lat = latents()
    z = torch.randn(B, D)
    scaled = dict(lat)
    scaled["gen"] = lat["gen"] * 1000.0
    assert o(z, lat).recon_loss.item() == pytest.approx(o(z, scaled).recon_loss.item(), rel=1e-3)


# ----------------------------------------------------------------------- masking


def test_a_masked_row_is_excluded_from_its_modality() -> None:
    o = obj()
    lat = latents()
    z = torch.randn(B, D)
    masks = {m: torch.ones(B) for m in MODS}
    masks["gen"] = torch.zeros(B)
    masks["gen"][:8] = 1.0
    full = o(z, lat, masks={m: torch.ones(B) for m in MODS}).per_modality["gen"]
    part = o(z, lat, masks=masks).per_modality["gen"]
    assert full != pytest.approx(part), "masking changed nothing"


def test_a_wholly_absent_modality_is_skipped_without_nan() -> None:
    o = obj()
    out = o(torch.randn(B, D), latents(),
            masks={**{m: torch.ones(B) for m in MODS}, "gen": torch.zeros(B)})
    assert "gen" not in out.per_modality
    assert torch.isfinite(out.loss)


def test_input_masks_never_strand_a_row() -> None:
    o = obj()
    g = torch.Generator().manual_seed(0)
    masks = o.sample_input_masks(256, torch.device("cpu"), dropout=0.9, generator=g)
    kept = torch.stack([masks[m] for m in MODS], dim=1).sum(dim=1)
    assert bool((kept >= 1).all()), "a row lost every modality"


def test_input_masks_reject_a_bad_rate() -> None:
    with pytest.raises(ValueError, match=r"dropout must be in \[0, 1\)"):
        obj().sample_input_masks(8, torch.device("cpu"), dropout=1.0)


# ------------------------------------------------------------------- edge cases


def test_single_row_has_no_variance_terms_and_no_nan() -> None:
    o = obj()
    out = o(torch.randn(1, D), {m: torch.randn(1, D) for m in MODS})
    assert out.var_loss.item() == 0.0 and out.cov_loss.item() == 0.0
    assert torch.isfinite(out.loss)


def test_a_mis_shaped_latent_is_rejected() -> None:
    with pytest.raises(ValueError, match="expected"):
        obj()(torch.randn(B, D), {**latents(), "im": torch.randn(B, D + 1)})


def test_a_non_matrix_fused_latent_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"must be \(B, D\)"):
        obj()(torch.randn(B, D, 2), latents())


def test_no_modalities_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one modality"):
        FusionObjective([], latent_dim=D)


def test_metrics_are_reported_per_term() -> None:
    m = obj()(torch.randn(B, D), latents()).as_metrics()
    assert {"fusion_loss", "fusion_recon", "fusion_var", "fusion_cov"} <= set(m)
    assert all(f"fusion_recon_{mod}" in m for mod in MODS)


# ---------------------------------------------------------- synthetic cohort loci
# Kept here rather than in a cohort-specific file because it is the fixture that
# feeds every control in this suite.


def test_synthetic_variant_loci_are_shared_across_subjects() -> None:
    """Loci belong to the cohort, not the subject.

    A VCF has one fixed set of variant sites; each sample carries a genotype at each.
    Drawing them per subject gave variant j a different coordinate for every subject,
    and since `GenomicJEPA._flat_to_window_sets` hashes token ids from position, the
    trunk had no stable token identity to learn. Measured against a raw-dosage ceiling
    of R^2 +0.866: per-subject loci scored -0.001, shared loci +0.822.

    Checked by reading the source rather than by running `build_synthetic_cohort`.
    That module binds `torch` inside a `try` guarded by matplotlib, which lives in the
    `pages` extra and is not installed in CI, so importing it there leaves `torch`
    unbound and the test fails for a reason that has nothing to do with loci. An AST
    check needs no optional dependency and still catches the only regression that
    matters: a locus tensor built per subject instead of per cohort.
    """
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path("scripts/build_pages_assets.py").read_text())
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "gen_pos" for t in node.targets
        )
    ]
    assert assignments, "no `gen_pos` assignment found in build_pages_assets.py"
    for node in assignments:
        src = ast.unparse(node)
        assert ".repeat(" in src, (
            f"`gen_pos` is not broadcast from a single shared row:\n    {src}\n"
            "Every subject would get its own coordinate for variant j."
        )
        # the randint shape must start at 1: one row of loci, repeated per subject
        shapes = [
            t for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "randint"
            for t in call.args
            if isinstance(t, ast.Tuple)
        ]
        assert shapes, f"could not find the randint shape in:\n    {src}"
        for shape in shapes:
            first = shape.elts[0]
            assert isinstance(first, ast.Constant) and first.value == 1, (
                f"loci are drawn with a leading dimension of "
                f"{ast.unparse(first)}, not 1, so they differ per subject:\n    {src}"
            )
