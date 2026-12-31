"""Stages 4 and 5 must score a real model on real subjects, or say why they cannot.

The page builder used to train a small model in-process on a simulated cohort and
publish its scores under headings that read as an evaluation of the pipeline. These
tests pin the replacement: latents come from checkpoint weights over tensors on disk,
and anything the data cannot support is reported with a reason instead of a number.

The fixtures write genuine Tier-3 trees and genuine checkpoints rather than mocking the
loaders, because the failure being guarded against is precisely a path that looks like
it loaded something and did not.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from mulbio.eval.real_cohort import (
    PLANTED_ONLY_FACTORS,
    RealCohortError,
    load_evaluation_cohort,
)
from mulbio.eval.real_data import index_tier3_subjects, load_stage2, load_trunks
from mulbio.eval.real_stages import (
    build_real_stage1,
    build_real_stage2,
    build_real_stage3,
    build_real_stage4,
    build_real_stage5,
)
from mulbio.models.ehr_jepa import EHRJEPA
from mulbio.models.fusion import ModalityFusionBlock
from mulbio.models.imaging_jepa import ImagingJEPA
from mulbio.models.latent_space import SharedLatentSpace

DIM = 32
CPU = torch.device("cpu")


def _write_tier3(
    root: Path, cohorts: dict[str, int], *, with_covariates: bool = True
) -> Path:
    """A Tier-3 tree in the real layout, with age planted into both payloads.

    Seeded, so two trees written with the same arguments are byte-identical: a test
    that varies the checkpoint must not also be varying the data.
    """
    torch.manual_seed(1234)
    data = root / "datasets"
    for cohort, n in cohorts.items():
        for i in range(n):
            subject = data / cohort / "3_tensor" / f"sub-{i:03d}"
            (subject / "ehr_tab").mkdir(parents=True)
            (subject / "im" / "brain").mkdir(parents=True)
            age = 55.0 + (i % 30)
            torch.save(
                {
                    "codes": torch.randint(1, 400, (24,)),
                    "values": torch.full((24,), age / 100.0),
                },
                subject / "ehr_tab" / "events.pt",
            )
            torch.save(
                {"volume": torch.randn(16, 16, 16) + age / 200.0},
                subject / "im" / "brain" / "2010-01-01_d+00000_t1.pt",
            )
            if with_covariates:
                (subject / "subject_timeline.json").write_text(
                    json.dumps(
                        {
                            "static_covariates": {
                                "age_years": age,
                                "sex": "M" if i % 2 else "F",
                                "diagnosis": "AD" if i % 3 == 0 else "CN",
                            }
                        }
                    ),
                    encoding="utf-8",
                )
    return data


def _write_trunks(root: Path, *, seed: int = 0) -> dict[str, Path]:
    torch.manual_seed(seed)
    ckpt = root / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    im = ImagingJEPA(in_channels=1, patch_size=8, embed_dim=DIM, num_heads=4, depth=2)
    ehr = EHRJEPA(vocab_size=512, embed_dim=DIM, num_heads=4, depth=2)
    torch.save(im.state_dict(), ckpt / f"jepa_im_{seed}.pt")
    torch.save(ehr.state_dict(), ckpt / f"jepa_ehr_tab_{seed}.pt")
    return {
        "im": ckpt / f"jepa_im_{seed}.pt",
        "ehr_tab": ckpt / f"jepa_ehr_tab_{seed}.pt",
    }


def _write_stage2(root: Path, modalities: tuple[str, ...] = ("im", "ehr_tab")) -> Path:
    torch.manual_seed(7)
    ckpt = root / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    adapters = nn.ModuleDict(
        {
            h: nn.Sequential(
                nn.LayerNorm(DIM), nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, DIM)
            )
            for h in modalities
        }
    )
    fusion = ModalityFusionBlock(modalities=modalities, latent_dim=DIM, num_heads=4)
    space = SharedLatentSpace(
        genomic_dim=DIM, imaging_dim=DIM, ehr_dim=DIM, shared_dim=DIM
    )
    path = ckpt / "fusion_predictor.pt"
    torch.save(
        {
            "schema_version": "1.1",
            "stage": "stage2_fusion_predictor",
            "modalities": list(modalities),
            "latent_dim": DIM,
            "head_specs": {h: {"embed_dim": DIM} for h in modalities},
            "adapters": adapters.state_dict(),
            "fusion": fusion.state_dict(),
            "latent_space": space.state_dict(),
        },
        path,
    )
    return path


def _cohort(root: Path, seed: int = 0, **kwargs: Any):
    data = _write_tier3(root, {"adni": 30, "oasis": 24})
    records = index_tier3_subjects(data)
    encoders, specs = load_trunks(
        _write_trunks(root, seed=seed), device=CPU, fallback_dim=DIM
    )
    return load_evaluation_cohort(
        records, encoders, specs, device=CPU, im_grid=16, ehr_seq_len=24, **kwargs
    )


# --------------------------------------------------------------- latents are the model's


def test_latents_come_from_the_checkpoint_weights(tmp_path: Path) -> None:
    """Different weights must give different latents, or nothing here measures a model."""
    a = _cohort(tmp_path / "a", seed=1).latents["ehr_tab"]
    b = _cohort(tmp_path / "b", seed=2).latents["ehr_tab"]
    assert a.shape == b.shape
    assert not torch.allclose(
        a, b
    ), "two different checkpoints produced identical latents"
    assert float(a.std(dim=0).mean()) > 0.0, "latents are constant across subjects"


def test_same_checkpoint_is_reproducible(tmp_path: Path) -> None:
    first = _cohort(tmp_path / "a", seed=3).latents["ehr_tab"]
    second = _cohort(tmp_path / "a2", seed=3).latents["ehr_tab"]
    assert torch.allclose(first, second, atol=1e-5)


def test_stage2_checkpoint_round_trips(tmp_path: Path) -> None:
    """A fusion block must load back bit-for-bit, not merely load without error."""
    path = _write_stage2(tmp_path)
    loaded = load_stage2(path, device=CPU)
    assert loaded["modalities"] == ("im", "ehr_tab")
    assert loaded["latent_dim"] == DIM
    raw = torch.load(path, map_location="cpu", weights_only=False)
    reference = ModalityFusionBlock(
        modalities=("im", "ehr_tab"), latent_dim=DIM, num_heads=4
    )
    reference.load_state_dict(raw["fusion"])
    reference.eval()
    sample = {h: torch.randn(4, DIM) for h in ("im", "ehr_tab")}
    with torch.no_grad():
        assert torch.allclose(reference(sample), loaded["fusion"](sample), atol=1e-6)


# ------------------------------------------------------------------- honest availability


def test_planted_factors_are_unavailable_not_substituted(tmp_path: Path) -> None:
    """`inflammation` and friends exist only in simulation; a proxy would be a fiction."""
    cohort = _cohort(tmp_path)
    for name in PLANTED_ONLY_FACTORS:
        assert name not in cohort.factors, f"{name} cannot come from real data"
        assert name in cohort.unavailable, f"{name} must be reported with a reason"
        assert cohort.unavailable[name].strip(), f"{name} has an empty reason"


def test_real_covariates_become_targets(tmp_path: Path) -> None:
    cohort = _cohort(tmp_path)
    assert "chrono_age" in cohort.targets
    assert "sex_male" in cohort.targets
    assert any(
        k.startswith("dx_") for k in cohort.targets
    ), "diagnosis never became a target"
    ages = cohort.targets["chrono_age"]
    assert float(ages.min()) >= 50.0, "real ages must stay in years, not be rescaled"


def test_a_cohort_without_covariates_reports_gaps(tmp_path: Path) -> None:
    """No timelines means no ground truth, and that must be visible rather than silent."""
    data = _write_tier3(tmp_path, {"adni": 16}, with_covariates=False)
    encoders, specs = load_trunks(_write_trunks(tmp_path), device=CPU, fallback_dim=DIM)
    cohort = load_evaluation_cohort(
        index_tier3_subjects(data),
        encoders,
        specs,
        device=CPU,
        im_grid=16,
        ehr_seq_len=24,
    )
    assert "chrono_age" not in cohort.targets
    assert "chrono_age" in cohort.unavailable
    assert (
        cohort.n == 16
    ), "subjects should still be encoded; only their labels are missing"


# -------------------------------------------------------------------------- refusals


def test_refuses_when_there_are_no_subjects() -> None:
    with pytest.raises(RealCohortError, match="no real Tier-3 subjects"):
        load_evaluation_cohort([], {"im": object()}, {}, device=CPU)


def test_refuses_when_no_trunks_were_loaded(tmp_path: Path) -> None:
    data = _write_tier3(tmp_path, {"adni": 4})
    with pytest.raises(RealCohortError, match="random weights"):
        load_evaluation_cohort(index_tier3_subjects(data), {}, {}, device=CPU)


def test_refuses_a_missing_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_trunks({"im": tmp_path / "absent.pt"}, device=CPU)


def test_refuses_a_checkpoint_that_is_not_stage2(tmp_path: Path) -> None:
    path = tmp_path / "wrong.pt"
    torch.save({"something": "else"}, path)
    with pytest.raises(ValueError, match="stage-2 checkpoint"):
        load_stage2(path, device=CPU)


# ------------------------------------------------------------------ the stages themselves


def test_real_stage4_scores_held_out_subjects(tmp_path: Path) -> None:
    cohort = _cohort(tmp_path)
    stage2 = load_stage2(_write_stage2(tmp_path), device=CPU)
    built = build_real_stage4(cohort, stage2["fusion"], stage2["adapters"])
    metrics = built["metrics"]
    assert metrics["source"] == "tier3_real"
    probes = metrics["probes"][metrics["probe_space"]]
    scored = {k: v for k, v in probes.items() if v.get("available")}
    assert scored, "no readout was scored at all"
    for name, entry in scored.items():
        assert entry["n_test"] > 0, f"{name} reports no held-out subjects"
        assert entry["n_train"] + entry["n_test"] <= cohort.n
    assert metrics["provenance"]["n_encoded"] == cohort.n


def test_real_stage5_runs_benchmarks_and_records_skips(tmp_path: Path) -> None:
    cohort = _cohort(tmp_path)
    stage2 = load_stage2(_write_stage2(tmp_path), device=CPU)
    metrics = build_real_stage5(cohort, stage2["fusion"], stage2["adapters"])["metrics"]
    names = {b["name"] for b in metrics["benchmarks"]}
    assert {"sex_auroc", "brain_age_mae", "site_accuracy"} <= names
    assert metrics["cohort"]["cohorts"] == ["adni", "oasis"]
    for planted in PLANTED_ONLY_FACTORS:
        assert planted in metrics["skipped"], f"{planted} must be listed as skipped"


def test_age_probe_tracks_the_signal_actually_in_the_data(tmp_path: Path) -> None:
    """Age is planted into both payloads, so the probe should find it; sex is not.

    This is what distinguishes a real score from a decorative one: the number has to
    move with what the tensors contain.
    """
    cohort = _cohort(tmp_path)
    stage2 = load_stage2(_write_stage2(tmp_path), device=CPU)
    probes = build_real_stage4(cohort, stage2["fusion"], stage2["adapters"])["metrics"][
        "probes"
    ]
    fused = probes[next(iter(probes))]
    assert fused["chrono_age"]["available"]
    assert fused["chrono_age"]["r2"] > fused["sex_male"]["r2"], (
        "age was planted into the payloads and sex was not, so the age probe must score "
        "higher; if it does not, the probe is not reading these tensors"
    )


# ------------------------------------------------------------------------- survival


def _write_tier3_with_censoring(
    root: Path, cohort: str, n: int, *, schema: str
) -> Path:
    """A cohort whose timelines carry the `censoring` section the ETL writes."""
    torch.manual_seed(99)
    data = root / "datasets"
    for i in range(n):
        subject = data / cohort / "3_tensor" / f"sub-{i:03d}"
        (subject / "ehr_tab").mkdir(parents=True)
        torch.save(
            {"codes": torch.randint(1, 400, (24,)), "values": torch.randn(24)},
            subject / "ehr_tab" / f"2010-01-01_d+{i * 7:05d}_ev.pt",
        )
        died = i % 4 == 0
        if schema == "mimic":
            censoring: dict[str, Any] = (
                {"deceased": True, "death_days_from_t0": 90.0 + i * 4}
                if died
                else {"deceased": False, "censor_days_from_t0": 420.0 + i}
            )
        else:
            censoring = {
                "hospital_mortality": died,
                "censor_days_from_t0": 30.0 + i * 2,
            }
        (subject / "subject_timeline.json").write_text(
            json.dumps(
                {
                    "static_covariates": {
                        "age_years": 60.0 + i,
                        "sex": "M" if i % 2 else "F",
                    },
                    "censoring": censoring,
                }
            ),
            encoding="utf-8",
        )
    return data


def _cohort_from(data: Path, root: Path):
    encoders, specs = load_trunks(_write_trunks(root), device=CPU, fallback_dim=DIM)
    return load_evaluation_cohort(
        index_tier3_subjects(data),
        encoders,
        specs,
        device=CPU,
        im_grid=16,
        ehr_seq_len=24,
    )


@pytest.mark.parametrize("schema", ("mimic", "eicu"))
def test_survival_is_read_from_the_censoring_the_etl_writes(
    tmp_path: Path, schema: str
) -> None:
    """`censoring` is already written to Tier 3; survival needs reading it, not new ETL."""
    data = _write_tier3_with_censoring(
        tmp_path, "mimic_iv" if schema == "mimic" else "eicu", 24, schema=schema
    )
    cohort = _cohort_from(data, tmp_path)
    survival = cohort.provenance["survival"]
    assert survival["n_with_followup"] == cohort.n
    assert survival["n_events"] > 0, "a quarter of this fixture died"
    assert "survival" not in cohort.unavailable


def test_survival_stays_aligned_with_the_latents(tmp_path: Path) -> None:
    """`build_survival_labels` drops unusable subjects; these arrays must not."""
    data = _write_tier3_with_censoring(tmp_path, "mimic_iv", 20, schema="mimic")
    cohort = _cohort_from(data, tmp_path)
    assert cohort.event_time.numel() == cohort.n
    assert cohort.event_observed.numel() == cohort.n
    assert cohort.survival_mask.numel() == cohort.n
    assert int(cohort.survival_mask.sum()) == cohort.n


def test_a_cohort_without_mortality_reports_survival_unavailable(
    tmp_path: Path,
) -> None:
    """ADNI and friends record no deaths; a C-index there would be undefined."""
    cohort = _cohort(tmp_path)
    assert "survival" in cohort.unavailable
    assert "all-censored" in cohort.unavailable["survival"]
    assert int(cohort.survival_mask.sum()) == 0


def test_stage4_reports_a_c_index_when_events_exist(tmp_path: Path) -> None:
    data = _write_tier3_with_censoring(tmp_path, "mimic_iv", 120, schema="mimic")
    cohort = _cohort_from(data, tmp_path)
    stage2 = load_stage2(_write_stage2(tmp_path, modalities=("ehr_tab",)), device=CPU)
    survival = build_real_stage4(cohort, stage2["fusion"], stage2["adapters"])[
        "metrics"
    ]["survival"]
    assert survival["available"], survival.get("reason")
    assert 0.0 <= survival["c_index"] <= 1.0
    assert survival["n_events_test"] >= 2


def test_stage4_survival_refuses_an_all_censored_cohort(tmp_path: Path) -> None:
    cohort = _cohort(tmp_path)
    stage2 = load_stage2(_write_stage2(tmp_path), device=CPU)
    survival = build_real_stage4(cohort, stage2["fusion"], stage2["adapters"])[
        "metrics"
    ]["survival"]
    assert not survival["available"]
    assert "censored" in survival["reason"]


# ---------------------------------------------------------------------- stages 1 to 3


def test_stage1_scores_every_loaded_trunk_on_real_data(tmp_path: Path) -> None:
    data = _write_tier3(tmp_path, {"adni": 20})
    encoders, specs = load_trunks(_write_trunks(tmp_path), device=CPU, fallback_dim=DIM)
    metrics = build_real_stage1(
        index_tier3_subjects(data),
        encoders,
        specs,
        device=CPU,
        im_grid=16,
        ehr_seq_len=24,
    )["metrics"]
    assert metrics["source"] == "tier3_real"
    for mod in ("im", "ehr_tab"):
        entry = metrics["per_modality"][mod]
        assert entry["available"], f"{mod}: {entry.get('reason')}"
        assert entry["r2_vs_ema_target"] is not None
        assert entry["n_subjects"] > 0
        assert entry["pooled_std_min"] >= 0.0


def test_stage1_does_not_invent_a_training_curve(tmp_path: Path) -> None:
    """A loss curve belongs to a run, not a checkpoint; drawing one would be a fiction."""
    data = _write_tier3(tmp_path, {"adni": 12})
    encoders, specs = load_trunks(_write_trunks(tmp_path), device=CPU, fallback_dim=DIM)
    metrics = build_real_stage1(
        index_tier3_subjects(data),
        encoders,
        specs,
        device=CPU,
        im_grid=16,
        ehr_seq_len=24,
    )["metrics"]
    assert "training_curve" in metrics["unavailable"]
    assert "loss_curve" not in metrics


def test_stage2_checks_the_loaded_latent_space(tmp_path: Path) -> None:
    cohort = _cohort(tmp_path)
    stage2 = load_stage2(_write_stage2(tmp_path), device=CPU)
    metrics = build_real_stage2(cohort, stage2, device=CPU)["metrics"]
    rollout = metrics["rollout"]
    assert rollout["available"]
    assert rollout["identity_at_zero"]["value"] is not None
    maha = rollout["mahalanobis"]
    assert maha["mean_distance"] == maha["mean_distance"], "Mahalanobis came back NaN"
    assert 0.0 <= maha["fraction_on_manifold"] <= 1.0
    assert metrics["checkpoint"]["path"].endswith("fusion_predictor.pt")


def test_stage2_without_a_latent_space_says_so(tmp_path: Path) -> None:
    cohort = _cohort(tmp_path)
    metrics = build_real_stage2(cohort, {}, device=CPU)["metrics"]
    assert not metrics["rollout"]["available"]
    assert "latent_space" in metrics["rollout"]["reason"]


def test_stage3_reconstructs_real_volumes_through_a_loaded_decoder(
    tmp_path: Path,
) -> None:
    from mulbio.models.cvae_decoders import ImagingLatentCVAE

    data = _write_tier3(tmp_path, {"adni": 16})
    encoders, specs = load_trunks(_write_trunks(tmp_path), device=CPU, fallback_dim=DIM)
    records = index_tier3_subjects(data)
    cohort = load_evaluation_cohort(
        records, encoders, specs, device=CPU, im_grid=16, ehr_seq_len=24
    )
    decoder = tmp_path / "ckpt" / "cvae_im.pt"
    torch.save(
        ImagingLatentCVAE(
            spatial_dims=3,
            in_channels=1,
            base_grid=16,
            jepa_dim=DIM,
            nuisance_dim=16,
            base_ch=16,
        ).state_dict(),
        decoder,
    )
    metrics = build_real_stage3(
        cohort, records, decoder, device=CPU, base_grid=16, max_volumes=6
    )["metrics"]
    recon = metrics["reconstruction"]
    assert recon["available"], recon.get("reason")
    assert recon["n_volumes"] > 0
    assert recon["voxel_mse_mean"] >= 0.0


def test_stage3_without_a_decoder_reports_why(tmp_path: Path) -> None:
    data = _write_tier3(tmp_path, {"adni": 8})
    encoders, specs = load_trunks(_write_trunks(tmp_path), device=CPU, fallback_dim=DIM)
    records = index_tier3_subjects(data)
    cohort = load_evaluation_cohort(
        records, encoders, specs, device=CPU, im_grid=16, ehr_seq_len=24
    )
    metrics = build_real_stage3(cohort, records, None, device=CPU)["metrics"]
    assert not metrics["reconstruction"]["available"]
    assert "--decoder-ckpt" in metrics["reconstruction"]["reason"]


# ------------------------------------------------- batched encoding is the same encoding


def test_batched_encoding_matches_one_subject_at_a_time(tmp_path: Path) -> None:
    """Cohort encoding runs a chunk of subjects per forward pass; it must change nothing.

    At batch size 1 a GPU spends its time on kernel launches rather than on the
    model, which is why the loop batches -- but a throughput change that moved a
    latent would invalidate every score downstream of it.
    """
    one = _cohort(tmp_path / "a", encode_batch_size=1)
    many = _cohort(tmp_path / "b", encode_batch_size=16)

    assert one.subject_ids == many.subject_ids
    assert set(one.latents) == set(many.latents)
    for mod, mat in one.latents.items():
        # Not bit-identical: batched and unbatched matmuls take different kernels.
        # The defect this guards against (a batch-size-seeded random crop inside
        # `forward_jepa`) moved a subject's embedding by ~1e-01, so this tolerance
        # sits four orders of magnitude below it. See test_encode_is_batch_invariant.
        torch.testing.assert_close(
            mat,
            many.latents[mod],
            rtol=1e-4,
            atol=1e-5,
            msg=f"{mod} latents differ between batch size 1 and 16",
        )
        assert torch.equal(
            one.present[mod], many.present[mod]
        ), f"{mod} presence mask differs"


def test_an_unreadable_payload_does_not_take_its_batch_down_with_it(
    tmp_path: Path,
) -> None:
    """One corrupt subject must cost one subject, whatever the batch size.

    A batched forward fails for the whole chunk, so the loop re-runs a failed
    chunk one subject at a time; without that, a single bad file would silently
    drop everyone it happened to be batched beside.
    """
    root = tmp_path / "corrupt"
    data = _write_tier3(root, {"adni": 20})
    victim = sorted(data.glob("adni/3_tensor/*/ehr_tab/*.pt"))[3]
    victim.write_bytes(b"not a torch file")

    records = index_tier3_subjects(data)
    encoders, specs = load_trunks(
        _write_trunks(root, seed=0), device=CPU, fallback_dim=DIM
    )
    kept = {}
    for batch_size in (1, 16):
        cohort = load_evaluation_cohort(
            records,
            encoders,
            specs,
            device=CPU,
            im_grid=16,
            ehr_seq_len=24,
            encode_batch_size=batch_size,
        )
        kept[batch_size] = (cohort.subject_ids, cohort.present["ehr_tab"].clone())

    assert kept[1][0] == kept[16][0], "batch size changed which subjects survived"
    assert torch.equal(
        kept[1][1], kept[16][1]
    ), "batch size changed which payloads were usable"
    assert (
        int(kept[16][1].sum()) == len(records) - 1
    ), "exactly one subject had an unreadable ehr_tab payload, so exactly one should be missing it"
