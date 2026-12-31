"""Clinically interpretable readout metrics over the shared patient latent space `Z`.

These answer the questions a clinical reviewer asks of a world model, rather than the
self-supervised objective value:

  - Does the latent actually carry a given clinical variable? (`linear_probe`)
  - Which modality carries which variable? (`crossmodal_probe_matrix`)
  - How faithful is a generated image? (`psnr`, `ssim`)
  - Does the risk score discriminate, and is it calibrated? (`concordance_index`,
    `brier_score`, `calibration_curve`)

Every function takes held-out tensors and returns plain floats, so the caller decides what
is train and what is test. Probes are ridge-regularized closed-form least squares: the
point is to measure what is linearly decodable from a frozen representation, not to fit a
second model on top of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ProbeResult:
    """Held-out performance of a linear readout from a latent onto one target variable.

    Attributes:
        r2: Coefficient of determination on the test split (can be negative).
        mae: Mean absolute error on the test split, in target units.
        rmse: Root mean squared error on the test split.
        auroc: Area under the ROC curve when the target is binary, else `None`.
        n_train: Number of training rows used to fit the probe.
        n_test: Number of held-out rows scored.
    """

    r2: float
    mae: float
    rmse: float
    auroc: float | None
    n_train: int
    n_test: int


def _as_2d(x: torch.Tensor) -> torch.Tensor:
    return x if x.ndim == 2 else x.reshape(x.shape[0], -1)


def r2_score(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Coefficient of determination; 0.0 when the target has no variance."""
    y_true = y_true.flatten().double()
    y_pred = y_pred.flatten().double()
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    if ss_tot <= 0.0:
        return 0.0
    ss_res = float(((y_true - y_pred) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def auroc(y_true: torch.Tensor, scores: torch.Tensor) -> float | None:
    """Rank-based AUROC for a binary target; `None` when the target is not binary."""
    y = y_true.flatten().double()
    uniq = torch.unique(y)
    if uniq.numel() != 2:
        return None
    pos_label = float(uniq.max())
    pos = scores.flatten().double()[y == pos_label]
    neg = scores.flatten().double()[y != pos_label]
    if pos.numel() == 0 or neg.numel() == 0:
        return None
    # Mann-Whitney U via average ranks, handling ties at 0.5.
    allv = torch.cat([pos, neg])
    order = torch.argsort(allv)
    ranks = torch.empty_like(allv)
    ranks[order] = torch.arange(1, allv.numel() + 1, dtype=torch.double)
    # Average tied ranks
    for v in torch.unique(allv):
        m = allv == v
        if int(m.sum()) > 1:
            ranks[m] = ranks[m].mean()
    r_pos = float(ranks[: pos.numel()].sum())
    n_p, n_n = float(pos.numel()), float(neg.numel())
    return (r_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def linear_probe(
    z_train: torch.Tensor,
    y_train: torch.Tensor,
    z_test: torch.Tensor,
    y_test: torch.Tensor,
    ridge: float = 1.0,
) -> ProbeResult:
    """Fit a ridge readout on train latents and score it on held-out latents.

    Args:
        z_train: Training latents `(n_train, d)`.
        y_train: Training targets `(n_train,)`.
        z_test: Held-out latents `(n_test, d)`.
        y_test: Held-out targets `(n_test,)`.
        ridge: Tikhonov strength; standardization makes this scale-free.

    Returns:
        `ProbeResult` computed entirely on the held-out rows.
    """
    zt = _as_2d(z_train).double()
    ze = _as_2d(z_test).double()
    yt = y_train.flatten().double()
    ye = y_test.flatten().double()

    mu, sd = zt.mean(0, keepdim=True), zt.std(0, keepdim=True).clamp_min(1e-6)
    zt_n = torch.cat(
        [(zt - mu) / sd, torch.ones(zt.shape[0], 1, dtype=torch.double)], dim=1
    )
    ze_n = torch.cat(
        [(ze - mu) / sd, torch.ones(ze.shape[0], 1, dtype=torch.double)], dim=1
    )

    d = zt_n.shape[1]
    reg = ridge * torch.eye(d, dtype=torch.double)
    reg[-1, -1] = 0.0  # never penalize the intercept
    w = torch.linalg.solve(zt_n.T @ zt_n + reg, zt_n.T @ yt)
    pred = ze_n @ w

    err = pred - ye
    return ProbeResult(
        r2=r2_score(ye, pred),
        mae=float(err.abs().mean()),
        rmse=float((err**2).mean().sqrt()),
        auroc=auroc(ye, pred),
        n_train=int(zt.shape[0]),
        n_test=int(ze.shape[0]),
    )


def crossmodal_probe_matrix(
    latents_train: dict[str, torch.Tensor],
    latents_test: dict[str, torch.Tensor],
    targets_train: dict[str, torch.Tensor],
    targets_test: dict[str, torch.Tensor],
    ridge: float = 1.0,
) -> dict[str, dict[str, ProbeResult]]:
    """Score every (source modality -> target variable) readout on held-out data.

    This is the "which tabular variables does genomics actually predict" question: a row
    per modality latent, a column per clinical variable, each cell a held-out R².
    """
    out: dict[str, dict[str, ProbeResult]] = {}
    for mod in sorted(latents_train):
        if mod not in latents_test:
            continue
        out[mod] = {}
        for var in sorted(targets_train):
            if var not in targets_test:
                continue
            out[mod][var] = linear_probe(
                latents_train[mod],
                targets_train[var],
                latents_test[mod],
                targets_test[var],
                ridge=ridge,
            )
    return out


def psnr(
    reference: torch.Tensor,
    reconstruction: torch.Tensor,
    data_range: float | None = None,
) -> float:
    """Peak signal-to-noise ratio in dB over a whole volume or batch."""
    ref = reference.double()
    rec = reconstruction.double()
    if data_range is None:
        data_range = float(ref.max() - ref.min()) or 1.0
    mse = float(((ref - rec) ** 2).mean())
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * torch.log10(torch.tensor(data_range**2 / mse)))


def ssim(
    reference: torch.Tensor,
    reconstruction: torch.Tensor,
    window: int = 7,
    data_range: float | None = None,
) -> float:
    """Mean structural similarity over a 3D volume batch `(B, C, D, H, W)`.

    Uses a uniform window rather than a Gaussian one; the difference is immaterial at the
    grid sizes used here and it keeps the implementation dependency-free.
    """
    ref = reference.double()
    rec = reconstruction.double()
    if ref.ndim == 3:
        ref, rec = ref[None, None], rec[None, None]
    elif ref.ndim == 4:
        ref, rec = ref[None], rec[None]
    if data_range is None:
        data_range = float(ref.max() - ref.min()) or 1.0

    win = min(window, *ref.shape[-3:])
    if win % 2 == 0:
        win -= 1
    win = max(win, 3)
    pad = win // 2
    def pool(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool3d(t, kernel_size=win, stride=1, padding=pad, count_include_pad=False)

    mu_x, mu_y = pool(ref), pool(rec)
    sxx = pool(ref * ref) - mu_x * mu_x
    syy = pool(rec * rec) - mu_y * mu_y
    sxy = pool(ref * rec) - mu_x * mu_y

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2)
    return float((num / den.clamp_min(1e-12)).mean())


def concordance_index(
    risk_scores: torch.Tensor,
    event_times: torch.Tensor,
    event_observed: torch.Tensor,
) -> float:
    """Harrell's C-index for right-censored follow-up.

    A pair is comparable when the earlier of the two experienced the event. 0.5 is chance.
    Returns 0.5 when no comparable pair exists.
    """
    risk = risk_scores.flatten().double()
    time = event_times.flatten().double()
    obs = event_observed.flatten().double()
    n = risk.numel()

    concordant = 0.0
    permissible = 0.0
    for i in range(n):
        if obs[i] < 0.5:
            continue
        later = time > time[i]
        if not bool(later.any()):
            continue
        r_j = risk[later]
        permissible += float(later.sum())
        concordant += float((r_j < risk[i]).sum()) + 0.5 * float((r_j == risk[i]).sum())
    return concordant / permissible if permissible > 0 else 0.5


def brier_score(
    survival_probs: torch.Tensor,
    event_times: torch.Tensor,
    event_observed: torch.Tensor,
    horizon_index: int,
) -> float:
    """Brier score of `S(t_k | z)` at one discrete horizon, censoring-aware.

    Subjects censored before the horizon are excluded rather than imputed, which is the
    conservative choice when the censoring distribution is unknown.
    """
    s = survival_probs[:, horizon_index].flatten().double()
    t = event_times.flatten().double()
    obs = event_observed.flatten().double()
    k = float(horizon_index + 1)

    failed_by = (t <= k) & (obs > 0.5)
    survived_past = t > k
    usable = failed_by | survived_past
    if not bool(usable.any()):
        return float("nan")
    target = survived_past.double()[usable]
    return float(((s[usable] - target) ** 2).mean())


def calibration_curve(
    predicted: torch.Tensor,
    observed: torch.Tensor,
    n_bins: int = 10,
) -> tuple[list[float], list[float], list[int]]:
    """Reliability curve: mean predicted vs observed rate per equal-width probability bin.

    Returns `(mean_predicted, observed_rate, count)` for non-empty bins only.
    """
    p = predicted.flatten().double().clamp(0.0, 1.0)
    y = observed.flatten().double()
    edges = torch.linspace(0.0, 1.0, n_bins + 1, dtype=torch.double)
    mean_pred: list[float] = []
    obs_rate: list[float] = []
    counts: list[int] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        c = int(m.sum())
        if c == 0:
            continue
        mean_pred.append(float(p[m].mean()))
        obs_rate.append(float(y[m].mean()))
        counts.append(c)
    return mean_pred, obs_rate, counts


def expected_calibration_error(
    predicted: torch.Tensor, observed: torch.Tensor, n_bins: int = 10
) -> float:
    """Count-weighted mean gap between predicted probability and observed rate."""
    mp, orate, counts = calibration_curve(predicted, observed, n_bins=n_bins)
    if not counts:
        return float("nan")
    total = float(sum(counts))
    return (
        sum(abs(a - b) * c for a, b, c in zip(mp, orate, counts, strict=True)) / total
    )
