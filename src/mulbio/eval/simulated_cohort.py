"""A simulated population whose generative factors are known exactly.

Real cohorts have no ground truth for the things an ablation needs to measure. Nobody
records a scalar called `severity`, and nothing in an EHR is guaranteed independent of
imaging the way a controlled experiment requires. Without a planted-factor cohort there
is no way to ask whether fusion preserves the genomic signal, because on real data there
is no quantity to score the answer against.

So this exists, and it is deliberately quarantined rather than deleted:

  * Its provenance is `simulated`, never `tier3_real`. Stage 5 refuses to render a
    results folder whose source is anything else, so an ablation cannot reach the site.
  * Checkpoints trained on it carry that provenance, and `load_trunks` and `load_stage2`
    refuse them unless the caller passes `allow_simulated=True`. An ablation checkpoint
    and a trained one are otherwise indistinguishable: both produce latents, both train,
    both report a loss.
  * It lives here rather than in the page builder, which is where it used to be and is
    how a simulated run came to be published as though it were a measurement.

The factors are planted so that each probes something different: `genetic` is carried
only by genotypes, `severity` reaches both imaging and notes, and `inflammation` is in
the tabular EHR and nowhere near imaging -- which is what makes it the right target for
a unimodal ablation, and exactly what no real covariate can be relied upon to be.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch

__all__ = ["SimulatedCohort", "build_simulated_cohort", "encode_simulated_cohort"]

#: Factors this generator plants, and what each is for.
PLANTED_FACTORS: dict[str, str] = {
    "genetic": "carried only by the genotypes; the target for asking whether fusion keeps them",
    "severity": "reaches imaging and clinical notes, so it is recoverable from either",
    "inflammation": "tabular EHR only, never imaging; the unimodal-ablation target",
    "chrono_age": "standardised, not years: the simulated analogue of a real age covariate",
    "sex_male": "binary, planted independently of the rest",
    "cohort_idx": "which simulated site a subject came from",
}


#: Simulated site labels, named so nobody mistakes one for a real cohort directory.
COHORT_LABELS = ("adni_like", "oasis_like", "mimic_like", "eicu_like")


@dataclass
class SimulatedCohort:
    """A simulated multimodal population whose generative factors are known exactly."""

    subject_ids: list[str]
    cohort_of: list[str]
    factors: dict[str, torch.Tensor]
    targets: dict[str, torch.Tensor]
    im_patches: torch.Tensor
    volumes: torch.Tensor
    gen_pos: torch.Tensor
    gen_dos: torch.Tensor
    ehr: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    event_time: torch.Tensor
    event_observed: torch.Tensor
    train_idx: torch.Tensor
    test_idx: torch.Tensor

    @property
    def n(self) -> int:
        return len(self.subject_ids)

    @property
    def source(self) -> str:
        """Always `simulated`. Stage 5 renders only `tier3_real`."""
        return "simulated"


def build_simulated_cohort(
    n_subjects: int, device: Any, seed: int, grid: int = 32, n_patches: int = 64
) -> SimulatedCohort:
    import torch

    """Simulate a four-cohort population with planted cross-modal structure.

    Each modality encodes a known subset of the latent factors, so a held-out probe that
    recovers a variable from a modality is measuring real signal transfer rather than
    coincidence, and a probe that fails is a true negative.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rnd(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g)

    n = n_subjects
    genetic = rnd(n)
    chrono_age = rnd(n)
    severity = 0.45 * genetic + 0.86 * rnd(n)  # partly genetic, mostly not
    inflammation = rnd(n)

    sex_male = (torch.rand(n, generator=g) > 0.5).float()

    cohort_idx = torch.randint(0, len(COHORT_LABELS), (n,), generator=g)
    site_shift = torch.tensor([0.0, 0.25, -0.2, 0.4])[cohort_idx]
    site_noise = torch.tensor([0.25, 0.45, 0.35, 0.7])[cohort_idx]

    # --- imaging: carries age and atrophy severity, plus a site effect ---
    patch_dim = 8**3
    im_basis = rnd(3, n_patches, patch_dim) * 0.5
    im_patches = (
        chrono_age.view(n, 1, 1) * im_basis[0]
        + severity.view(n, 1, 1) * im_basis[1]
        + (sex_male - 0.5).view(n, 1, 1) * im_basis[2]
        + site_shift.view(n, 1, 1) * 0.3
        + rnd(n, n_patches, patch_dim) * site_noise.view(n, 1, 1)
    )

    lin = torch.linspace(-1.0, 1.0, grid)
    zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")
    radius = torch.sqrt(xx**2 + yy**2 + (zz * 1.15) ** 2)
    # Ventricle expansion with severity gives the decoder something anatomical to track.
    shrink = 0.80 - 0.12 * severity.view(n, 1, 1, 1)
    volumes = torch.sigmoid((shrink - radius.unsqueeze(0)) * 7.0).unsqueeze(1)
    volumes = volumes + 0.03 * rnd(n, 1, grid, grid, grid)

    # --- genomics: carries the polygenic factor only ---
    n_variants = 64
    effect = rnd(n_variants) * 0.8
    logit = genetic.view(n, 1) * effect.view(1, n_variants)
    gen_dos = torch.binomial(
        torch.full((n, n_variants), 2.0),
        torch.sigmoid(logit).clamp(0.02, 0.98),
        generator=g,
    )
    # Loci are a property of the COHORT, not of a subject: a VCF has one fixed set of
    # variant sites and each sample carries a genotype at each of them. Drawing them
    # per subject -- `(n, n_variants)` -- gave every subject a different coordinate for
    # variant j, and because GenomicJEPA hashes its token ids from position
    # (`_flat_to_window_sets`), variant j then had a different identity for every
    # subject and there was nothing stable left to learn. Measured on the planted
    # polygenic factor, with the raw-dosage ceiling at R^2 +0.866: per-subject loci
    # scored -0.001 after 600 steps, shared loci +0.822. The trunk was fine; this line
    # was what made it look broken.
    gen_pos = torch.cumsum(
        torch.randint(10, 100, (1, n_variants), generator=g), dim=1
    ).repeat(n, 1)

    # --- EHR: tabular carries physiology, text carries severity with its own noise ---
    n_events = 32
    ehr: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for key, mix in (("ehr_tab", (0.9, 0.8, 0.15)), ("ehr_txt", (0.8, 0.2, 0.5))):
        w_sev, w_infl, w_age = mix
        codes = torch.randint(1, 512, (n, n_events), generator=g)
        vals = (
            w_sev * severity.view(n, 1)
            + w_infl * inflammation.view(n, 1)
            + w_age * chrono_age.view(n, 1)
            + rnd(n, n_events) * 0.6
        )
        times = (
            torch.linspace(0.0, 24.0, n_events).unsqueeze(0).expand(n, -1).contiguous()
        )
        ehr[key] = (codes, vals, times)

    # --- clinical readout variables ---
    targets = {
        "polygenic_risk_score": genetic + 0.1 * rnd(n),
        "apoe4_carrier": (genetic > 0.6).float(),
        "brain_age_gap": 4.0 * chrono_age + 1.2 * severity + 0.8 * rnd(n),
        "cognitive_score": (
            26.0 - 3.2 * severity - 0.9 * chrono_age + 0.7 * rnd(n)
        ).clamp(0, 30),
        "creatinine": (
            1.0 + 0.35 * inflammation + 0.12 * severity + 0.08 * rnd(n)
        ).clamp_min(0.2),
        "haemoglobin": 13.5 - 1.1 * inflammation + 0.4 * rnd(n),
    }

    # --- right-censored follow-up driven by severity and genetics ---
    hazard = torch.exp(0.85 * severity + 0.45 * genetic).clamp(0.05, 20.0)
    u = torch.rand(n, generator=g).clamp_min(1e-6)
    true_time = (-torch.log(u) / hazard) * 8.0
    censor_time = torch.rand(n, generator=g) * 12.0 + 2.0
    event_time = torch.minimum(true_time, censor_time)
    event_observed = (true_time <= censor_time).float()

    perm = torch.randperm(n, generator=g)
    n_train = int(n * 0.75)
    train_idx, test_idx = perm[:n_train], perm[n_train:]

    to = lambda t: t.to(device)  # noqa: E731
    return SimulatedCohort(
        subject_ids=[f"SYN{i:05d}" for i in range(n)],
        cohort_of=[COHORT_LABELS[int(c)] for c in cohort_idx],
        factors={
            "genetic": genetic,
            "chrono_age": chrono_age,
            "severity": severity,
            "inflammation": inflammation,
            "sex_male": sex_male,
            "cohort_idx": cohort_idx.float(),
        },
        targets=targets,
        im_patches=to(im_patches),
        volumes=to(volumes),
        gen_pos=to(gen_pos),
        gen_dos=to(gen_dos),
        ehr={k: (to(a), to(b), to(c)) for k, (a, b, c) in ehr.items()},
        event_time=event_time,
        event_observed=event_observed,
        train_idx=train_idx,
        test_idx=test_idx,
    )


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------


def encode_simulated_cohort(
    cohort: SimulatedCohort, encoders: Any, *, device: Any = "cpu"
) -> Any:
    """Encode a simulated cohort into the shape the stage builders consume.

    Returns an `EvaluationCohort`, so `build_real_stage4` and `build_real_stage5` run on
    simulated subjects unchanged and an ablation is scored by exactly the code that
    scores a real run. Its provenance says `simulated`, which is what stops the result
    being rendered: stage 5 refuses any source but `tier3_real`.
    """
    import torch

    from mulbio.eval.real_cohort import EvaluationCohort

    latents: dict[str, torch.Tensor] = {}
    present: dict[str, torch.Tensor] = {}
    n = cohort.n
    with torch.no_grad():
        for mod, enc in encoders.items():
            if mod == "im":
                out = enc.forward_jepa(cohort.im_patches.to(device), mask_ratio=0.0)
            elif mod == "gen":
                out = enc.forward_jepa(
                    cohort.gen_pos.long().to(device),
                    cohort.gen_dos.float().to(device),
                    mask_ratio=0.0,
                )
            elif mod in cohort.ehr:
                codes, values, times = cohort.ehr[mod]
                out = enc.forward_jepa(
                    codes.long().to(device),
                    values.float().to(device),
                    times.float().to(device),
                    forecast_horizon_ratio=0.0,
                )
            else:
                continue
            latents[mod] = out.pooled_embedding.detach().float().cpu()
            present[mod] = torch.ones(n, dtype=torch.bool)

    if not latents:
        raise ValueError("no encoder matched any modality in this simulated cohort")

    factor_masks = {k: torch.ones(n, dtype=torch.bool) for k in cohort.factors}
    # The planted factors are what an ablation is asking about, so they are probed as
    # targets too. On a real cohort `targets` are clinical readouts and the factors do
    # not exist at all; here they are the ground truth the experiment is scored against.
    probe_targets = {**cohort.targets, **cohort.factors}
    target_masks = {k: torch.ones(n, dtype=torch.bool) for k in probe_targets}
    return EvaluationCohort(
        subject_ids=list(cohort.subject_ids),
        cohort_of=list(cohort.cohort_of),
        latents=latents,
        present=present,
        factors=dict(cohort.factors),
        factor_masks=factor_masks,
        targets=probe_targets,
        target_masks=target_masks,
        event_time=cohort.event_time.cpu(),
        event_observed=cohort.event_observed.cpu(),
        survival_mask=torch.ones(n, dtype=torch.bool),
        train_idx=cohort.train_idx.cpu(),
        test_idx=cohort.test_idx.cpu(),
        # Nothing is unavailable here: that is the whole point of a planted cohort, and
        # the reason its numbers must never be published as measurements.
        unavailable={},
        provenance={
            "source": "simulated",
            "n_subjects": n,
            "cohorts": {
                c: cohort.cohort_of.count(c) for c in sorted(set(cohort.cohort_of))
            },
            "planted_factors": sorted(cohort.factors),
            "warning": (
                "generative factors are planted, so every probe has a correct answer by "
                "construction. These numbers describe an experiment, not a model's "
                "performance on patients."
            ),
        },
    )
