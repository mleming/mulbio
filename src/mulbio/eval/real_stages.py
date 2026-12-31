"""Stages 4 and 5 computed from real subjects and trained weights.

These are separate builders rather than branches inside the simulated ones, because the
two cases do not score the same quantities. The simulated cohort plants five targets and
six factors and knows the right answer for each; a real cohort has whatever its ETL
recorded -- age, sex, site, a diagnosis label, sometimes MMSE -- and nothing else. Trying
to serve both from one function means either rescaling real ages as though they were
planted z-scores (the simulated path maps `chrono_age` through `* 12.0 + 62.0`) or
quietly dropping panels, and both failures look like working output.

Every number here is a held-out score from latents produced by loaded checkpoints over
tensors on disk. Anything the cohort cannot support is reported with the reason it
cannot, never computed against a stand-in.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

    from mulbio.eval.real_cohort import EvaluationCohort

__all__ = [
    "build_real_stage1",
    "build_real_stage2",
    "build_real_stage3",
    "build_real_stage4",
    "build_real_stage5",
]


def _fuse(
    cohort: EvaluationCohort, fusion: Any, adapters: Any, device: Any
) -> dict[str, torch.Tensor]:
    """Per-modality latents plus the fused one, for the whole cohort.

    The adapters are part of the stage-2 checkpoint and sit between each trunk and the
    fusion block, so skipping them would feed the fusion inputs it was never trained on.
    """
    import torch

    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        adapted: dict[str, torch.Tensor] = {}
        for mod, mat in cohort.latents.items():
            z = mat.to(device)
            if adapters is not None and mod in adapters:
                z = adapters[mod](z)
            adapted[mod] = z
            out[mod] = z.detach().cpu()
        if fusion is not None and adapted:
            try:
                out["fused"] = fusion(adapted).detach().cpu()
            except (RuntimeError, KeyError, TypeError):
                # A fusion block trained on a different modality set cannot be coerced
                # into one here; saying so beats publishing a mean of mismatched latents.
                out.pop("fused", None)
    return out


def _probe_targets(
    cohort: EvaluationCohort, z: torch.Tensor, ridge: float = 1.0
) -> dict[str, Any]:
    """Held-out ridge probe for every target the cohort actually records."""
    import torch

    from mulbio.eval.clinical import linear_probe

    tr, te = cohort.train_idx, cohort.test_idx
    scores: dict[str, Any] = {}
    for name, values in sorted(cohort.targets.items()):
        mask = cohort.target_masks.get(name)
        if mask is None:
            mask = torch.ones(cohort.n, dtype=torch.bool)
        tr_i = torch.tensor(
            [int(i) for i in tr if bool(mask[int(i)])], dtype=torch.long
        )
        te_i = torch.tensor(
            [int(i) for i in te if bool(mask[int(i)])], dtype=torch.long
        )
        if tr_i.numel() < 8 or te_i.numel() < 8:
            scores[name] = {
                "available": False,
                "reason": (
                    f"{int(tr_i.numel())} train and {int(te_i.numel())} test subjects "
                    "record this; 8 of each are needed for a held-out score"
                ),
            }
            continue
        result = linear_probe(z[tr_i], values[tr_i], z[te_i], values[te_i], ridge=ridge)
        scores[name] = {
            "available": True,
            "r2": float(result.r2),
            "mae": float(result.mae),
            "n_train": int(tr_i.numel()),
            "n_test": int(te_i.numel()),
        }
    return scores


def build_real_stage4(
    cohort: EvaluationCohort,
    fusion: Any = None,
    adapters: Any = None,
    *,
    device: Any = "cpu",
    ridge: float = 1.0,
) -> dict[str, Any]:
    """Score held-out real subjects on every readout their cohort records."""
    z_all = _fuse(cohort, fusion, adapters, device)
    probe_space = "fused" if "fused" in z_all else sorted(z_all)[0]

    per_space: dict[str, Any] = {}
    for space, matrix in sorted(z_all.items()):
        per_space[space] = _probe_targets(cohort, matrix, ridge=ridge)

    metrics: dict[str, Any] = {
        # Taken from the cohort, never assumed: a simulated run that labelled itself
        # `tier3_real` would be rendered by stage 5 as though it were a measurement.
        "source": str(cohort.provenance.get("source", "tier3_real")),
        "probe_space": probe_space,
        "latent_spaces": sorted(z_all),
        "probes": per_space,
        "survival": _survival_block(
            cohort, z_all.get(probe_space, next(iter(z_all.values())))
        ),
        "availability": cohort.availability(),
        "provenance": cohort.provenance,
        "unavailable": cohort.unavailable,
    }
    return {"metrics": metrics, "figures": [], "charts": []}


def build_real_stage5(
    cohort: EvaluationCohort,
    fusion: Any = None,
    adapters: Any = None,
    *,
    device: Any = "cpu",
) -> dict[str, Any]:
    """Run the benchmark suite over real latents, skipping what real data cannot support."""
    from mulbio.eval.benchmarks import (
        brain_age_probe,
        leave_one_cohort_out,
        sex_probe,
        site_probe,
    )

    z_all = _fuse(cohort, fusion, adapters, device)
    z = z_all.get("fused")
    if z is None:
        z = z_all[sorted(z_all)[0]]

    results: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}

    if "sex_male" in cohort.factors:
        results.append(
            sex_probe(
                z, cohort.factors["sex_male"], cohort.factor_masks.get("sex_male")
            ).to_dict()
        )
    else:
        skipped["sex_probe"] = cohort.unavailable.get(
            "sex_male", "this cohort records no sex covariate"
        )

    if "chrono_age" in cohort.factors:
        # Real ages are already in years; the simulated path's `* 12.0 + 62.0` rescaling
        # exists only because its `chrono_age` is a planted standardised factor.
        age_years = cohort.factors["chrono_age"]
        mask = cohort.factor_masks.get("chrono_age")
        results.append(brain_age_probe(z, age_years, mask).to_dict())
        if len(set(cohort.cohort_of)) >= 2:
            for res in leave_one_cohort_out(
                z, age_years, cohort.cohort_of, task="regression", mask=mask
            ):
                results.append(res.to_dict())
        else:
            skipped["leave_one_cohort_out"] = (
                f"only one cohort ({cohort.cohort_of[0] if cohort.cohort_of else 'none'}) "
                "is present, so there is nothing to hold out"
            )
    else:
        skipped["brain_age_probe"] = cohort.unavailable.get(
            "chrono_age", "this cohort records no age covariate"
        )
        skipped["leave_one_cohort_out"] = skipped["brain_age_probe"]

    if len(set(cohort.cohort_of)) >= 2:
        results.append(site_probe(z, list(cohort.cohort_of)).to_dict())
    else:
        skipped["site_probe"] = "a site probe needs at least two cohorts to separate"

    for name, why in sorted(cohort.unavailable.items()):
        skipped.setdefault(name, why)

    metrics: dict[str, Any] = {
        "source": str(cohort.provenance.get("source", "tier3_real")),
        "latent_space": "fused" if "fused" in z_all else sorted(z_all)[0],
        "latent_dim": int(z.shape[1]),
        "benchmarks": results,
        "skipped": skipped,
        "cohort": {
            "n_subjects": cohort.n,
            "n_test": int(cohort.test_idx.numel()),
            "cohorts": sorted(set(cohort.cohort_of)),
        },
        "availability": cohort.availability(),
        "provenance": cohort.provenance,
    }
    return {"metrics": metrics, "figures": [], "charts": []}


def _survival_block(cohort: EvaluationCohort, z: torch.Tensor) -> dict[str, Any]:
    """Held-out concordance from a ridge risk score, when the cohort records events."""
    import torch

    from mulbio.eval.benchmarks import _ridge_fit_predict
    from mulbio.eval.clinical import concordance_index

    if "survival" in cohort.unavailable:
        return {"available": False, "reason": cohort.unavailable["survival"]}

    mask = cohort.survival_mask
    tr = torch.tensor(
        [int(i) for i in cohort.train_idx if bool(mask[int(i)])], dtype=torch.long
    )
    te = torch.tensor(
        [int(i) for i in cohort.test_idx if bool(mask[int(i)])], dtype=torch.long
    )
    n_events_te = int(cohort.event_observed[te].sum()) if te.numel() else 0
    if tr.numel() < 8 or te.numel() < 8 or n_events_te < 2:
        return {
            "available": False,
            "reason": (
                f"{int(tr.numel())} train and {int(te.numel())} test subjects have follow-up "
                f"and the held-out fold carries {n_events_te} event(s); concordance needs at "
                "least 2 to have any comparable pair"
            ),
        }

    # Risk is fitted against negative time-to-event, so a higher score means sooner.
    # `ProbeResult` carries only summary statistics, so the held-out predictions are
    # produced directly rather than read off a probe that does not return them.
    risk = _ridge_fit_predict(z[tr], -cohort.event_time[tr], z[te], ridge=1.0)
    value = concordance_index(risk, cohort.event_time[te], cohort.event_observed[te])
    return {
        "available": True,
        "c_index": float(value),
        "n_train": int(tr.numel()),
        "n_test": int(te.numel()),
        "n_events_test": n_events_te,
        "baseline": 0.5,
        "baseline_label": "random ordering",
    }


def _ehr_inputs(
    payload: Any, vocab_size: int, seq_len: int, device: Any
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(code_ids, values, timestamps)` padded to `seq_len`, as the EHR trunk expects.

    Mirrors the normalisation in `real_data.encode_ehr_payload`, which returns a pooled
    embedding and so cannot be reused where the masked pass itself is what is wanted.
    """
    import torch

    codes = vals = times = None
    if isinstance(payload, Mapping):
        for key in ("codes", "concept_ids", "token_ids", "input_ids", "tokens"):
            if key in payload and hasattr(payload[key], "shape"):
                codes = payload[key].long().view(-1)
                break
        for key in ("values", "numeric_values", "vals", "weights"):
            if key in payload and hasattr(payload[key], "shape"):
                vals = payload[key].float().view(-1)
                break
        for key in ("times", "timestamps", "hours", "days_from_t0", "time_delta"):
            if (
                key in payload
                and hasattr(payload[key], "shape")
                and payload[key].ndim >= 1
            ):
                times = payload[key].float().view(-1)
                break
    elif hasattr(payload, "shape"):
        codes = payload.long().view(-1)
    if codes is None or codes.numel() == 0:
        raise KeyError("no EHR token tensor in payload")

    n = min(seq_len, int(codes.numel()))
    codes = (codes[:n].abs() % max(2, vocab_size - 1)) + 1
    vals = vals[:n] if (vals is not None and vals.numel() >= n) else torch.zeros(n)
    times = (
        times[:n]
        if (times is not None and times.numel() >= n)
        else torch.linspace(0.0, 24.0, n)
    )
    if n < seq_len:
        pad = seq_len - n
        codes = torch.cat([codes, torch.zeros(pad, dtype=torch.long)])
        vals = torch.cat([vals, torch.zeros(pad)])
        times = torch.cat([times, torch.full((pad,), float(times[-1]) if n else 0.0)])
    return (
        codes.unsqueeze(0).to(device),
        vals.unsqueeze(0).to(device),
        times.unsqueeze(0).to(device),
    )


def build_real_stage1(
    records: Any,
    encoders: Any,
    specs: Any,
    *,
    device: Any = "cpu",
    im_grid: int = 64,
    gen_seq_len: int = 1024,
    ehr_seq_len: int = 64,
    mask_ratio: float = 0.3,
    max_subjects: int = 64,
    source: str = "tier3_real",
) -> dict[str, Any]:
    """Score each loaded trunk's masked latent prediction on real subjects.

    This is the one stage-1 quantity that survives without retraining: the trunk still
    holds both its context encoder and its EMA target encoder, so running `forward_jepa`
    over real payloads measures how well the trained predictor recovers target latents
    it did not see -- the same quantity the training curve plots, evaluated on data
    rather than on a simulated cohort.

    The training curve itself is not reconstructed. It is a property of a run, not of a
    checkpoint, and inventing one from a final loss would be a drawing, not a measurement.
    """
    import torch

    from mulbio.eval.real_data import encode_gen_payload, prepare_im_payload

    per_modality: dict[str, Any] = {}
    subset = list(records)[:max_subjects]

    for mod, enc in encoders.items():
        losses: list[float] = []
        preds: list[torch.Tensor] = []
        truths: list[torch.Tensor] = []
        pooled: list[torch.Tensor] = []
        spec = dict(specs.get(mod, {}))
        for rec in subset:
            paths = (rec["files"] or {}).get(mod) or []
            if not paths:
                continue
            try:
                payload = torch.load(paths[0], map_location="cpu", weights_only=False)
                with torch.no_grad():
                    if mod == "im":
                        # `prepare_im_payload` already returns the patches; deriving
                        # them a second time here is how two copies drift apart.
                        patches, _volume = prepare_im_payload(
                            payload, int(spec.get("patch_size", 8)), im_grid
                        )
                        out = enc.forward_jepa(
                            patches.unsqueeze(0).to(device), mask_ratio=mask_ratio
                        )
                    elif mod == "gen":
                        if isinstance(payload, dict) and "common_base_token_ids" in payload:
                            from mulbio.eval.real_data import (
                                GEN_WINDOW_KEYS,
                                build_gen_view_compiler,
                                prepare_gen_window_payload,
                            )

                            g_pt = Path(paths[0]).parents[2] / "gen_grammar_compiled.pt"
                            k_d = int(getattr(enc, "ntv3_dim", 64) or 64)
                            comp = build_gen_view_compiler(g_pt, ntv3_dim=k_d)
                            if comp is None:
                                from mulbio.data.genomic_views import (
                                    GenomicWindowViewConfig,
                                    StochasticGenomicViewCompiler,
                                )

                                comp = StochasticGenomicViewCompiler(
                                    None, cfg=GenomicWindowViewConfig(ntv3_dim=k_d), is_train=False
                                )
                            wp = prepare_gen_window_payload(payload, comp)
                            b_wp = {k: wp[k].unsqueeze(0).to(device) for k in GEN_WINDOW_KEYS}
                            out = enc.forward_jepa_windows(
                                window_coords=b_wp["window_coords"],
                                window_valid_mask=b_wp["window_valid_mask"],
                                student_token_ids=b_wp["token_ids"],
                                student_dosages=b_wp["dosages"],
                                student_ntv3_deltas=b_wp["ntv3_deltas"],
                                student_is_ntv3_only=b_wp["is_ntv3_only"],
                                student_token_mask=b_wp["token_mask"],
                                teacher_token_ids=b_wp["token_ids"],
                                teacher_dosages=b_wp["dosages"],
                                teacher_ntv3_deltas=b_wp["ntv3_deltas"],
                                teacher_is_ntv3_only=b_wp["is_ntv3_only"],
                                teacher_token_mask=b_wp["token_mask"],
                                mask_ratio=mask_ratio,
                            )
                        else:
                            positions = payload.get(
                                "positions", payload.get("common_positions")
                            )
                            dosages = payload.get("dosages", payload.get("common_dosages"))
                            pos = positions.long().view(-1)[:gen_seq_len].unsqueeze(0).to(device)
                            dos = dosages.float().view(-1)[:gen_seq_len].unsqueeze(0).to(device)
                            out = enc.forward_jepa(pos, dos, mask_ratio=mask_ratio)
                    else:
                        codes, vals, times = _ehr_inputs(
                            payload,
                            int(spec.get("vocab_size", 512)),
                            ehr_seq_len,
                            device,
                        )
                        out = enc.forward_jepa(
                            codes, vals, times, forecast_horizon_ratio=mask_ratio
                        )
            except (
                OSError,
                KeyError,
                TypeError,
                ValueError,
                RuntimeError,
                AttributeError,
            ):
                continue
            losses.append(float(out.loss.detach().cpu()))
            preds.append(out.predicted_targets.detach().reshape(-1).cpu())
            truths.append(out.ground_truth_targets.detach().reshape(-1).cpu())
            pooled.append(out.pooled_embedding.detach().reshape(-1).cpu())

        if not losses:
            per_modality[mod] = {
                "available": False,
                "reason": (
                    "no real payload for this modality could be run through a masked pass; "
                    "EHR trunks are scored through the probe stages instead"
                ),
            }
            continue

        pred = torch.cat(preds)
        truth = torch.cat(truths)
        residual = float(((pred - truth) ** 2).sum())
        total = float(((truth - truth.mean()) ** 2).sum())
        bank = torch.stack(pooled) if len(pooled) > 1 else None
        entry: dict[str, Any] = {
            "available": True,
            "n_subjects": len(losses),
            "jepa_loss": sum(losses) / len(losses),
            "r2_vs_ema_target": (1.0 - residual / total) if total > 0 else None,
            "mask_ratio": mask_ratio,
        }
        if bank is not None:
            std = bank.float().std(dim=0, unbiased=False)
            entry["pooled_std_mean"] = float(std.mean())
            entry["pooled_std_min"] = float(std.min())
            # The trunks train against a VICReg floor at gamma=1.0; a collapsed trunk
            # sits far below it and still produces latents, so this is worth stating.
            entry["below_vicreg_floor_fraction"] = float((std < 1.0).float().mean())
        per_modality[mod] = entry

    metrics = {
        # Explicit rather than assumed: this builder takes records, not a cohort, so it
        # has no provenance to read and must be told what it is looking at.
        "source": source,
        "per_modality": per_modality,
        "n_subjects_sampled": len(subset),
        "unavailable": {
            "training_curve": (
                "a loss curve belongs to a training run, not to a checkpoint; this stage "
                "reports held-out masked prediction on real data instead"
            )
        },
    }
    return {"metrics": metrics, "figures": [], "charts": []}


def build_real_stage2(
    cohort: EvaluationCohort,
    stage2: Any,
    *,
    device: Any = "cpu",
    horizon_months: float = 12.0,
) -> dict[str, Any]:
    """Check the loaded shared latent space against real fused latents."""
    import torch

    from mulbio.eval.benchmarks import identity_at_zero

    fusion = stage2.get("fusion")
    adapters = stage2.get("adapters")
    space = stage2.get("latent_space")
    z_all = _fuse(cohort, fusion, adapters, device)
    z = z_all.get("fused")
    if z is None:
        z = z_all[sorted(z_all)[0]]

    metrics: dict[str, Any] = {
        "source": str(cohort.provenance.get("source", "tier3_real")),
        "modalities": list(stage2.get("modalities") or sorted(cohort.latents)),
        "latent_dim": int(z.shape[1]),
        "checkpoint": {
            "path": stage2.get("path"),
            "final_loss": stage2.get("final_loss"),
            "schema_version": stage2.get("schema_version"),
            "training_cohorts": stage2.get("cohort_subjects"),
        },
        "n_subjects": cohort.n,
    }

    if space is None:
        metrics["rollout"] = {
            "available": False,
            "reason": "the stage-2 checkpoint carried no latent_space weights",
        }
        return {"metrics": metrics, "figures": [], "charts": []}

    with torch.no_grad():
        z_dev = z.to(device)
        space.fit_manifold_distribution(z_dev)
        check = space.mahalanobis_check(z_dev)
        rolled = space.rollout_trajectory(z_dev, horizon_months=horizon_months)
        drift = float((rolled - z_dev).pow(2).mean())
        identity = identity_at_zero(
            lambda zz, months: space.rollout_trajectory(zz, horizon_months=months),
            z_dev,
        )

    metrics["rollout"] = {
        "available": True,
        "identity_at_zero": identity.to_dict(),
        f"drift_mse_at_{int(horizon_months)}m": drift,
        "mahalanobis": {
            "fitted_on": "the real cohort's own fused latents",
            "mean_distance": float(check.distance.mean()),
            "median_distance": float(check.distance.median()),
            "fraction_on_manifold": float(check.is_in_distribution.float().mean()),
            "threshold": float(check.threshold),
        },
    }
    return {"metrics": metrics, "figures": [], "charts": []}


def build_real_stage3(
    cohort: EvaluationCohort,
    records: Any,
    decoder_ckpt: Any = None,
    *,
    device: Any = "cpu",
    base_grid: int = 32,
    max_volumes: int = 24,
) -> dict[str, Any]:
    """Reconstruct real volumes through a loaded decoder, or say why it cannot."""
    import torch
    import torch.nn.functional as F

    metrics: dict[str, Any] = {
        "source": str(cohort.provenance.get("source", "tier3_real"))
    }
    if decoder_ckpt is None:
        metrics["reconstruction"] = {
            "available": False,
            "reason": (
                "no --decoder-ckpt was given, so there is no trained decoder to "
                "reconstruct through. Stage 3 writes cvae_im.pt."
            ),
        }
        return {"metrics": metrics, "figures": [], "charts": []}

    from mulbio.eval.real_data import load_checkpoint_any
    from mulbio.models.cvae_decoders import ImagingLatentCVAE

    latent_dim = int(next(iter(cohort.latents.values())).shape[1])
    cvae = ImagingLatentCVAE(
        spatial_dims=3,
        in_channels=1,
        base_grid=base_grid,
        jepa_dim=latent_dim,
        nuisance_dim=16,
        base_ch=16,
    ).to(device)
    state = load_checkpoint_any(Path(decoder_ckpt))
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    cvae.load_state_dict(state, strict=False)
    cvae.eval()

    index_of = {sid: i for i, sid in enumerate(cohort.subject_ids)}
    errors: list[float] = []
    used = 0
    with torch.no_grad():
        for rec in list(records):
            if used >= max_volumes:
                break
            idx = index_of.get(str(rec["subject_id"]))
            paths = (rec["files"] or {}).get("im") or []
            if idx is None or not paths or "im" not in cohort.latents:
                continue
            try:
                payload = torch.load(paths[0], map_location="cpu", weights_only=False)
                raw = payload["volume"] if isinstance(payload, dict) else payload
                vol = raw.float()
                while vol.ndim < 5:
                    vol = vol.unsqueeze(0)
                vol = F.interpolate(
                    vol, size=(base_grid,) * 3, mode="trilinear", align_corners=False
                ).to(device)
                z = cohort.latents["im"][idx].unsqueeze(0).to(device)
                out = cvae.forward_elbo(vol, z)
                recon = getattr(out, "reconstruction", None)
                errors.append(
                    float(F.mse_loss(recon, vol))
                    if recon is not None
                    else float(out.loss.detach().cpu())
                )
                used += 1
            except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                continue

    if not errors:
        metrics["reconstruction"] = {
            "available": False,
            "reason": "no real imaging volume could be reconstructed through the decoder",
        }
    else:
        ordered = sorted(errors)
        metrics["reconstruction"] = {
            "available": True,
            "n_volumes": len(errors),
            "voxel_mse_mean": sum(errors) / len(errors),
            "voxel_mse_median": ordered[len(ordered) // 2],
            "base_grid": base_grid,
            "decoder_ckpt": str(decoder_ckpt),
        }
    return {"metrics": metrics, "figures": [], "charts": []}
