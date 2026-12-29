"""
Clinical and structural benchmarks over a shared latent `Z`.

Ordered by what they tell you, not by how interesting they are. The cheap
diagnostics come first because they decide whether the rest is worth reading:

  sex_probe              Sex from brain MRI is close to trivially learnable.
                         Below ~0.9 AUROC the imaging encoder is broken and every
                         downstream number is noise. A floor check, not a result.
  site_probe             The adversarial counterpart. If acquisition site is
                         highly predictable from Z, the latent encodes scanner
                         rather than anatomy, and any cross-cohort claim is
                         confounded. Here HIGH accuracy is the bad outcome.
  brain_age_probe        The standard anatomical readout. MAE against a
                         predict-the-mean baseline, so a flat latent cannot look
                         good by inheriting the age distribution.
  leave_one_cohort_out   Generalization with site effects left in, which is the
                         only version anyone should believe.
  test_retest_icc        Same subject, different scanner. Pairs with site_probe:
                         they fail in different ways.

Then the world-model invariants. These are checked against a specific known
failure: `run_smoke_e2e` zero-inits all of `world_dynamics`, which makes the
dt=0 identity pass perfectly while the model predicts no change at ANY horizon.
`identity_at_zero` therefore reports movement at a non-zero horizon alongside the
identity residual, so a zeroed dynamics field is visible rather than flattering.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from mulbio.eval.clinical import linear_probe

__all__ = [
    "BenchmarkResult",
    "sex_probe",
    "site_probe",
    "brain_age_probe",
    "leave_one_cohort_out",
    "test_retest_icc",
    "identity_at_zero",
    "multistep_additivity",
    "time_reversal_consistency",
    "persistence_skill",
]


@dataclass
class BenchmarkResult:
    """One benchmark's verdict, with enough context to read it without the code."""

    name: str
    value: float | None
    unit: str = ""
    baseline: float | None = None
    baseline_label: str = ""
    higher_is_better: bool = True
    n: int = 0
    interpretation: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def skill(self) -> float | None:
        """Improvement over the baseline, signed so that positive is always better."""
        if self.value is None or self.baseline is None:
            return None
        delta = self.value - self.baseline
        return delta if self.higher_is_better else -delta

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "baseline": self.baseline,
            "baseline_label": self.baseline_label,
            "higher_is_better": self.higher_is_better,
            "skill": self.skill,
            "n": self.n,
            "interpretation": self.interpretation,
            "detail": self.detail,
        }


def _ridge_fit_predict(
    z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, ridge: float = 1.0
) -> torch.Tensor:
    """Closed-form ridge with a standardized, unpenalized intercept.

    `linear_probe` returns scores rather than predictions, which is the right API
    for a single target; the multiclass site probe needs the raw one-vs-rest
    columns to argmax over, so it fits its own.
    """
    mu, sd = z_tr.mean(dim=0, keepdim=True), z_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    xt, xe = (z_tr - mu) / sd, (z_te - mu) / sd
    y_mu = y_tr.mean(dim=0, keepdim=True)
    yc = y_tr - y_mu
    d = xt.shape[1]
    gram = xt.T @ xt + ridge * torch.eye(d, dtype=xt.dtype)
    w = torch.linalg.solve(gram, xt.T @ yc)
    return xe @ w + y_mu


def _split(n: int, train_frac: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    cut = max(1, int(n * train_frac))
    return perm[:cut], perm[cut:]


# ---------------------------------------------------------------------------
# Cheap diagnostics
# ---------------------------------------------------------------------------

def sex_probe(
    z: torch.Tensor, sex_male: torch.Tensor, mask: torch.Tensor | None = None,
    train_frac: float = 0.7, seed: int = 42, floor: float = 0.90,
) -> BenchmarkResult:
    """Sex from the latent. A floor check: failure invalidates everything downstream."""
    if mask is not None:
        z, sex_male = z[mask], sex_male[mask]
    n = int(z.shape[0])
    if n < 8 or int(sex_male.unique().numel()) < 2:
        return BenchmarkResult("sex_auroc", None, "AUROC", n=n,
                               interpretation="too few subjects or only one sex present")
    tr, te = _split(n, train_frac, seed)
    probe = linear_probe(z[tr], sex_male[tr], z[te], sex_male[te])
    score = probe.auroc
    verdict = (
        "below the floor: the encoder is not capturing basic anatomy"
        if score is not None and score < floor
        else "passes the floor check"
    )
    return BenchmarkResult(
        "sex_auroc", score, "AUROC", baseline=0.5, baseline_label="chance",
        higher_is_better=True, n=n, interpretation=verdict,
        detail={"floor": floor, "n_train": int(tr.numel()), "n_test": int(te.numel())},
    )


def site_probe(
    z: torch.Tensor, sites: Sequence[str | None],
    train_frac: float = 0.7, seed: int = 42,
) -> BenchmarkResult:
    """
    Adversarial: how well does the latent predict acquisition site?

    HIGH accuracy is the bad outcome. Scored against the majority-class rate, so a
    cohort dominated by one site cannot look confounded purely from imbalance.
    """
    keep = [i for i, s in enumerate(sites) if s is not None]
    if len(keep) < 16:
        return BenchmarkResult("site_accuracy", None, "accuracy", higher_is_better=False,
                               n=len(keep), interpretation="too few subjects with a site label")
    idx = torch.tensor(keep, dtype=torch.long)
    labels = [sites[i] for i in keep]
    vocab = sorted({s for s in labels if s is not None})
    if len(vocab) < 2:
        return BenchmarkResult("site_accuracy", None, "accuracy", higher_is_better=False,
                               n=len(keep), interpretation="only one site present; nothing to separate")
    lut = {s: i for i, s in enumerate(vocab)}
    y = torch.tensor([lut[s] for s in labels], dtype=torch.long)  # type: ignore[index]
    zz = z[idx]

    n = int(zz.shape[0])
    tr, te = _split(n, train_frac, seed)
    # One-vs-rest ridge, argmax over columns: a linear read of site from Z.
    targets = torch.zeros((n, len(vocab)), dtype=torch.float32)
    targets[torch.arange(n), y] = 1.0
    scores = _ridge_fit_predict(zz[tr], targets[tr], zz[te])
    pred = scores.argmax(dim=1)
    acc = float((pred == y[te]).float().mean())

    counts = torch.bincount(y[te], minlength=len(vocab)).float()
    majority = float(counts.max() / counts.sum()) if counts.sum() > 0 else 0.0
    excess = acc - majority
    verdict = (
        "site is strongly linearly decodable: Z encodes scanner, so cross-cohort results are confounded"
        if excess > 0.25 else
        "site is weakly decodable: little evidence the latent is dominated by acquisition"
    )
    return BenchmarkResult(
        "site_accuracy", acc, "accuracy", baseline=majority, baseline_label="majority class",
        higher_is_better=False, n=n, interpretation=verdict,
        detail={"n_sites": len(vocab), "sites": vocab[:24], "excess_over_majority": round(excess, 4)},
    )


def brain_age_probe(
    z: torch.Tensor, age_years: torch.Tensor, mask: torch.Tensor | None = None,
    train_frac: float = 0.7, seed: int = 42,
) -> BenchmarkResult:
    """Chronological age from the latent, in MAE years against predict-the-mean."""
    if mask is not None:
        z, age_years = z[mask], age_years[mask]
    n = int(z.shape[0])
    if n < 16:
        return BenchmarkResult("brain_age_mae", None, "years", higher_is_better=False, n=n,
                               interpretation="too few subjects with an age label")
    tr, te = _split(n, train_frac, seed)
    probe = linear_probe(z[tr], age_years[tr], z[te], age_years[te])
    mae = probe.mae
    baseline = float((age_years[te] - age_years[tr].mean()).abs().mean())
    return BenchmarkResult(
        "brain_age_mae", mae, "years", baseline=baseline, baseline_label="predict train mean",
        higher_is_better=False, n=n,
        interpretation=("beats the mean baseline" if mae < baseline
                        else "no better than predicting the mean age"),
        detail={"r2": round(probe.r2, 4),
                "age_range": [round(float(age_years.min()), 1), round(float(age_years.max()), 1)]},
    )


def leave_one_cohort_out(
    z: torch.Tensor, y: torch.Tensor, cohorts: Sequence[str],
    task: str = "regression", mask: torch.Tensor | None = None,
) -> list[BenchmarkResult]:
    """
    Train on every cohort but one, test on the held-out cohort.

    The honest version of cross-cohort generalization: site effects are left in,
    so a latent that solved the task by memorizing acquisition will fail here even
    when within-cohort scores look strong.
    """
    if mask is not None:
        keep = torch.nonzero(mask, as_tuple=True)[0]
        z, y = z[keep], y[keep]
        cohorts = [cohorts[int(i)] for i in keep]
    out: list[BenchmarkResult] = []
    uniq = sorted(set(cohorts))
    if len(uniq) < 2:
        return out
    coh = torch.tensor([uniq.index(c) for c in cohorts], dtype=torch.long)

    for i, held in enumerate(uniq):
        te = torch.nonzero(coh == i, as_tuple=True)[0]
        tr = torch.nonzero(coh != i, as_tuple=True)[0]
        if te.numel() < 8 or tr.numel() < 16:
            continue
        probe = linear_probe(z[tr], y[tr], z[te], y[te])
        if task == "classification":
            score = probe.auroc
            out.append(BenchmarkResult(
                f"loco_auroc::{held}", score, "AUROC", baseline=0.5, baseline_label="chance",
                higher_is_better=True, n=int(te.numel()),
                interpretation=f"trained on {len(uniq) - 1} cohorts, tested zero-shot on {held}",
                detail={"held_out": held, "n_train": int(tr.numel())},
            ))
        else:
            mae = probe.mae
            base = float((y[te] - y[tr].mean()).abs().mean())
            out.append(BenchmarkResult(
                f"loco_mae::{held}", mae, "years", baseline=base, baseline_label="train mean",
                higher_is_better=False, n=int(te.numel()),
                interpretation=f"trained on {len(uniq) - 1} cohorts, tested zero-shot on {held}",
                detail={"held_out": held, "n_train": int(tr.numel()),
                        "r2": round(probe.r2, 4)},
            ))
    return out


def test_retest_icc(z: torch.Tensor, subject_ids: Sequence[str]) -> BenchmarkResult:
    """
    ICC(1,1): the share of latent variance that is between-subject rather than
    within-subject. On travelling-heads data (same people, different scanners)
    this is the direct measure of scanner invariance.
    """
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(subject_ids):
        groups.setdefault(str(s), []).append(i)
    repeats = {k: v for k, v in groups.items() if len(v) >= 2}
    if len(repeats) < 3:
        return BenchmarkResult("latent_icc", None, "ICC", n=len(repeats),
                               interpretation="needs at least 3 subjects with repeat scans")

    means, within, counts = [], 0.0, 0
    for idx in repeats.values():
        block = z[torch.tensor(idx, dtype=torch.long)]
        m = block.mean(dim=0)
        means.append(m)
        within += float(((block - m) ** 2).sum())
        counts += block.shape[0] - 1
    stacked = torch.stack(means)
    grand = stacked.mean(dim=0)
    k = sum(len(v) for v in repeats.values()) / len(repeats)
    between = float(((stacked - grand) ** 2).sum()) * k / max(1, len(repeats) - 1)
    ms_w = within / max(1, counts)
    ms_b = between / max(1.0, float(z.shape[1]))
    icc = (ms_b - ms_w) / (ms_b + (k - 1) * ms_w) if (ms_b + (k - 1) * ms_w) > 0 else 0.0
    icc = max(-1.0, min(1.0, icc))
    return BenchmarkResult(
        "latent_icc", icc, "ICC(1,1)", baseline=0.0, baseline_label="no subject structure",
        higher_is_better=True, n=len(repeats),
        interpretation=("latent is dominated by subject identity, not acquisition" if icc > 0.75
                        else "within-subject variance rivals between-subject: weak scanner invariance"),
        detail={"n_subjects_with_repeats": len(repeats), "mean_scans_per_subject": round(k, 2)},
    )


# ---------------------------------------------------------------------------
# World-model invariants
# ---------------------------------------------------------------------------

def identity_at_zero(
    rollout: Callable[[torch.Tensor, float], torch.Tensor],
    z: torch.Tensor, probe_horizon_months: float = 12.0, identity_tol: float = 1e-3,
) -> BenchmarkResult:
    """
    `rollout(z, 0)` should return `z`. On its own this is a weak test: a model whose
    dynamics are identically zero passes it perfectly while predicting no change at
    any horizon. So the movement at a real horizon is reported alongside, and a
    zero there is called out as the degenerate pass it is.
    """
    with torch.no_grad():
        same = rollout(z, 0.0)
        moved = rollout(z, probe_horizon_months)
    resid = float((same - z).norm(dim=-1).mean())
    scale = float(z.norm(dim=-1).mean()) or 1.0
    movement = float((moved - z).norm(dim=-1).mean())
    rel_resid = resid / scale
    rel_move = movement / scale
    degenerate = rel_move < 1e-4
    violated = rel_resid > identity_tol

    if violated:
        verdict = (
            f"IDENTITY VIOLATED: rollout(z, 0) moves the latent by {rel_resid:.1%} of its "
            "norm. The predictor adds world_dynamics([z, dt]) to z, and nothing forces that "
            "term to vanish at dt=0, so the identity holds only if the network happens to "
            "output zero. Scaling the dynamics output by dt would make it structural."
        )
    elif degenerate:
        verdict = (
            "DEGENERATE: dt=0 is exact only because the dynamics predict no change at any "
            f"horizon (+{probe_horizon_months:.0f}m moves the latent by {rel_move:.2e} of "
            "its norm). Check that world_dynamics is not zero-initialised."
        )
    else:
        verdict = "dt=0 is near-identity and the dynamics are non-trivial"

    return BenchmarkResult(
        "identity_at_zero", rel_resid, "relative residual",
        baseline=0.0, baseline_label="exact identity", higher_is_better=False,
        n=int(z.shape[0]), interpretation=verdict,
        detail={"relative_movement_at_probe_horizon": rel_move,
                "probe_horizon_months": probe_horizon_months,
                "degenerate": degenerate, "identity_violated": violated,
                "identity_tol": identity_tol},
    )


def multistep_additivity(
    rollout: Callable[[torch.Tensor, float], torch.Tensor],
    z: torch.Tensor, step_months: float = 12.0,
) -> BenchmarkResult:
    """
    Semigroup property: rolling +step twice should land where rolling +2*step once
    lands. The invariant an identity-mapping model cannot fake, since both sides
    are trivially equal only when nothing moves (which `identity_at_zero` catches).
    """
    with torch.no_grad():
        twice = rollout(rollout(z, step_months), step_months)
        once = rollout(z, 2.0 * step_months)
    scale = float(z.norm(dim=-1).mean()) or 1.0
    gap = float((twice - once).norm(dim=-1).mean()) / scale
    return BenchmarkResult(
        "multistep_additivity", gap, "relative gap", baseline=0.0,
        baseline_label="exact semigroup", higher_is_better=False, n=int(z.shape[0]),
        interpretation=("composition is consistent with one-shot rollout" if gap < 0.1
                        else "two half-steps diverge from one full step: dynamics are not composable"),
        detail={"step_months": step_months},
    )


def time_reversal_consistency(
    rollout: Callable[[torch.Tensor, float], torch.Tensor],
    z: torch.Tensor, step_months: float = 12.0,
) -> BenchmarkResult:
    """Roll forward then back by the same interval and measure the return error."""
    with torch.no_grad():
        back = rollout(rollout(z, step_months), -step_months)
    scale = float(z.norm(dim=-1).mean()) or 1.0
    err = float((back - z).norm(dim=-1).mean()) / scale
    return BenchmarkResult(
        "time_reversal_error", err, "relative error", baseline=0.0,
        baseline_label="perfect cycle", higher_is_better=False, n=int(z.shape[0]),
        interpretation=("forward/backward rollout returns near the origin" if err < 0.15
                        else "the cycle does not close: forward and reverse dynamics disagree"),
        detail={"step_months": step_months},
    )


def persistence_skill(
    z_pred: torch.Tensor, z_true: torch.Tensor, z_context: torch.Tensor,
) -> BenchmarkResult:
    """
    The baseline that kills most longitudinal results: predicting no change.

    Skill is the fraction of persistence error removed. Zero means the rollout is
    worth exactly as much as assuming the patient does not change.
    """
    with torch.no_grad():
        err_model = float((z_pred - z_true).norm(dim=-1).mean())
        err_persist = float((z_context - z_true).norm(dim=-1).mean())
    skill = 1.0 - (err_model / err_persist) if err_persist > 0 else 0.0
    return BenchmarkResult(
        "persistence_skill", skill, "fraction of error removed", baseline=0.0,
        baseline_label="persistence (no change)", higher_is_better=True,
        n=int(z_true.shape[0]),
        interpretation=("the rollout beats assuming no change" if skill > 0
                        else "the rollout is no better than assuming the patient does not change"),
        detail={"model_error": err_model, "persistence_error": err_persist},
    )
