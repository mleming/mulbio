"""
src/mulbio/eval/leaderboard.py

Unified MulBio Leaderboard Benchmark Suite covering:
  - Task 1 (Post-JEPA CVAE): Multi-modal Synthetic Data Fidelity, TSTR Utility,
    and Privacy (DCR non-memorization).
  - Task 2 (Online & Post-JEPA): Longitudinal Latent-Space Forecasting
    (Persistence Skill Score, Delta-Velocity Cosine, Future-State Retrieval
    MRR / Recall@K, Horizon Stratification, and Zero-Shot Probed Future Accuracy).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class LeaderboardReport:
    task_name: str
    modality: str
    metrics: dict[str, float] = field(default_factory=dict)
    horizon_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_flat_mlflow_dict(self, prefix: str = "lb") -> dict[str, float]:
        flat = {
            f"{prefix}.{self.modality}.{k}": float(v) for k, v in self.metrics.items()
        }
        for h_bin, sub in self.horizon_breakdown.items():
            for k, v in sub.items():
                flat[f"{prefix}.{self.modality}.{h_bin}.{k}"] = float(v)
        return flat

    def format_markdown_table(self) -> str:
        lines = [
            f"### Leaderboard — {self.task_name} (`{self.modality}`)",
            "| Metric | Value | Interpretation |",
            "| :--- | :---: | :--- |",
        ]
        hints = {
            "skill_vs_persistence": "> 0 beats stay-put baseline (1.0 = oracle)",
            "delta_direction_cosine": "Alignment of predicted vs true progression vector",
            "future_mrr": "Mean Reciprocal Rank in held-out future visit pool",
            "future_recall_at_1": "Exact top-1 future patient-visit retrieval",
            "future_recall_at_5": "Top-5 future visit retrieval",
            "persistence_recall_at_5": "Stay-put baseline Recall@5 (reference floor)",
            "probed_future_r2": "Zero-shot clinical probe R2 on predicted z_{t+dt}",
            "frechet_dist": "Lower = closer 1st/2nd moment match to real cohort",
            "marginal_w1": "Mean 1D Wasserstein-1 feature distance (lower = better)",
            "corr_frobenius_err": "Pairwise feature correlation error (lower = better)",
            "tstr_r2_synthetic": "Train-on-Synthetic -> Test-on-Real R2",
            "trtr_r2_real_ceiling": "Train-on-Real -> Test-on-Real R2 ceiling",
            "privacy_dcr_ratio": "~1.0 = safe generalization; << 1.0 = memorization risk",
        }
        for k, v in self.metrics.items():
            lines.append(f"| `{k}` | {v:.4f} | {hints.get(k, '')} |")

        if self.horizon_breakdown:
            lines.append("")
            lines.append(
                "| Horizon Bin | N Pairs | Skill vs Stay-Put | Dir Cosine | Recall@5 |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for h_name, hm in self.horizon_breakdown.items():
                lines.append(
                    f"| `{h_name}` | {int(hm.get('n', 0))} | "
                    f"{hm.get('skill', 0.0):.4f} | {hm.get('dir_cos', 0.0):.4f} | "
                    f"{hm.get('recall_at_5', 0.0):.4f} |"
                )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Closed-Form Ridge Linear Probe Helper (Fast GPU/CPU, Zero Sklearn Dependency)
# ---------------------------------------------------------------------------
def fit_ridge_probe(
    X_train: torch.Tensor, y_train: torch.Tensor, l2_reg: float = 1.0
) -> torch.Tensor:
    """Fit `[D + 1, K]` linear ridge weights with intercept."""
    ones = torch.ones((X_train.shape[0], 1), device=X_train.device, dtype=X_train.dtype)
    Xa = torch.cat([X_train, ones], dim=-1)
    y_mat = y_train.unsqueeze(-1) if y_train.ndim == 1 else y_train
    d_plus = Xa.shape[1]
    eye = torch.eye(d_plus, device=Xa.device, dtype=Xa.dtype) * l2_reg
    eye[-1, -1] = 1e-6  # Do not regularize bias
    return torch.linalg.solve(Xa.T @ Xa + eye, Xa.T @ y_mat)


def score_ridge_r2(
    X_eval: torch.Tensor, y_eval: torch.Tensor, weights: torch.Tensor
) -> float:
    ones = torch.ones((X_eval.shape[0], 1), device=X_eval.device, dtype=X_eval.dtype)
    preds = (torch.cat([X_eval, ones], dim=-1) @ weights).squeeze(-1)
    y_true = y_eval.squeeze(-1) if y_eval.ndim > 1 and y_eval.shape[-1] == 1 else y_eval
    ss_res = float((y_true - preds).pow(2).sum().item())
    ss_tot = float((y_true - y_true.mean(dim=0, keepdim=True)).pow(2).sum().item())
    if ss_tot < 1e-8:
        return 0.0
    return max(-1.0, 1.0 - (ss_res / ss_tot))


# ---------------------------------------------------------------------------
# Task 2: Longitudinal Latent-Space Prediction Benchmark
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_longitudinal_latent_predictions(
    z_current: torch.Tensor,  # [N, D] latent at t
    z_pred_future: torch.Tensor,  # [N, D] model prediction for t + delta_t
    z_true_future: torch.Tensor,  # [N, D] EMA teacher target at t + delta_t
    delta_days: torch.Tensor,  # [N] elapsed time in days (> 0)
    modality: str = "joint",
    horizon_edges_days: tuple[float, ...] = (0.0, 7.0, 90.0, 365.0, 10_000.0),
    probe_train_z: torch.Tensor | None = None,
    probe_train_y: torch.Tensor | None = None,
    future_true_y: torch.Tensor | None = None,
) -> LeaderboardReport:
    """
    Compute scale-invariant longitudinal world-model metrics in latent space.
    L2-normalizes embeddings before computing skill & retrieval so shrinking
    latent norms cannot game MSE.
    """
    zc = F.normalize(z_current.detach().float(), dim=-1)
    zp = F.normalize(z_pred_future.detach().float(), dim=-1)
    zt = F.normalize(z_true_future.detach().float(), dim=-1)
    dt = delta_days.detach().float().cpu()

    n_total = zc.shape[0]
    if n_total == 0:
        return LeaderboardReport(
            task_name="Longitudinal Latent Prediction", modality=modality
        )

    # 1. Persistence Skill Score: 1 - MSE(pred, true) / MSE(current, true)
    err_model = (zp - zt).pow(2).sum(dim=-1)  # [N]
    err_stay = (zc - zt).pow(2).sum(dim=-1)  # [N]
    skill = 1.0 - float(err_model.mean().item()) / max(
        1e-6, float(err_stay.mean().item())
    )

    # 2. Progression Velocity Direction Cosine: cos(z_pred - z_curr, z_true - z_curr)
    v_pred = zp - zc
    v_true = zt - zc
    # Mask out near-zero stationary pairs so numerical noise doesn't dominate direction cosine
    moving_mask = v_true.norm(dim=-1) > 1e-3
    if bool(moving_mask.any()):
        dir_cos = float(
            F.cosine_similarity(v_pred[moving_mask], v_true[moving_mask], dim=-1)
            .mean()
            .item()
        )
    else:
        dir_cos = 0.0

    # 3. Future-State Retrieval (MRR, Recall@1, Recall@5 vs Stay-Put Baseline)
    sim_pred = zp @ zt.T  # [N, N]
    sim_stay = zc @ zt.T  # [N, N]
    diag_idx = torch.arange(n_total, device=zc.device)

    # Rank of true future state `i` among all `N` candidate future states (1-indexed)
    true_scores_p = sim_pred[diag_idx, diag_idx].unsqueeze(1)
    ranks_pred = 1 + (sim_pred > true_scores_p).sum(dim=1)  # [N]

    true_scores_s = sim_stay[diag_idx, diag_idx].unsqueeze(1)
    ranks_stay = 1 + (sim_stay > true_scores_s).sum(dim=1)

    k5 = min(5, n_total)
    mrr = float((1.0 / ranks_pred.float()).mean().item())
    r1 = float((ranks_pred <= 1).float().mean().item())
    r5 = float((ranks_pred <= k5).float().mean().item())
    stay_r5 = float((ranks_stay <= k5).float().mean().item())

    metrics: dict[str, float] = {
        "skill_vs_persistence": skill,
        "delta_direction_cosine": dir_cos,
        "future_mrr": mrr,
        "future_recall_at_1": r1,
        "future_recall_at_5": r5,
        "persistence_recall_at_5": stay_r5,
    }

    # 4. Optional Zero-Shot Clinical Outcome Probe on Predicted Future Latents
    if (
        probe_train_z is not None
        and probe_train_y is not None
        and future_true_y is not None
        and probe_train_z.shape[0] >= 8
    ):
        z_tr_norm = F.normalize(probe_train_z.detach().float(), dim=-1).to(zc.device)
        w_probe = fit_ridge_probe(
            z_tr_norm, probe_train_y.detach().float().to(zc.device)
        )
        metrics["probed_future_r2"] = score_ridge_r2(
            zp, future_true_y.detach().float().to(zc.device), w_probe
        )

    # 5. Horizon-Stratified Breakdown (e.g. <=7d ICU acute, 7-90d subacute, 90-365d, >1yr chronic)
    horizons: dict[str, dict[str, float]] = {}
    for lo, hi in zip(horizon_edges_days[:-1], horizon_edges_days[1:], strict=True):
        mask_h = (dt > lo) & (dt <= hi)
        cnt = int(mask_h.sum().item())
        if cnt < 2:
            continue
        dev_m = mask_h.to(zc.device)
        h_skill = 1.0 - float(err_model[dev_m].mean().item()) / max(
            1e-6, float(err_stay[dev_m].mean().item())
        )
        sub_mov = dev_m & moving_mask
        h_dir = (
            float(
                F.cosine_similarity(v_pred[sub_mov], v_true[sub_mov], dim=-1)
                .mean()
                .item()
            )
            if bool(sub_mov.any())
            else 0.0
        )
        h_r5 = float((ranks_pred[dev_m] <= k5).float().mean().item())
        label = f"dt_{int(lo)}d_to_{int(hi)}d" if hi < 9999 else f"dt_gt_{int(lo)}d"
        horizons[label] = {
            "n": float(cnt),
            "skill": h_skill,
            "dir_cos": h_dir,
            "recall_at_5": h_r5,
        }

    return LeaderboardReport(
        task_name="Longitudinal Latent Prediction",
        modality=modality,
        metrics=metrics,
        horizon_breakdown=horizons,
    )


# ---------------------------------------------------------------------------
# Task 1: Multi-Modal Synthetic Data Fidelity, TSTR Utility & Privacy Benchmark
# ---------------------------------------------------------------------------
def _symmetric_matrix_sqrt(mat: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(0.5 * (mat + mat.T))
    eigvals = np.clip(eigvals, 0.0, None)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def compute_gaussian_frechet_distance(
    real_feats: np.ndarray, syn_feats: np.ndarray
) -> float:
    """Closed-form Fréchet Distance between real and synthetic feature representations."""
    mu_r, mu_s = real_feats.mean(axis=0), syn_feats.mean(axis=0)
    cov_r = np.cov(real_feats, rowvar=False) + np.eye(real_feats.shape[1]) * 1e-5
    cov_s = np.cov(syn_feats, rowvar=False) + np.eye(syn_feats.shape[1]) * 1e-5

    sqrt_r = _symmetric_matrix_sqrt(cov_r)
    cov_prod_sqrt = _symmetric_matrix_sqrt(sqrt_r @ cov_s @ sqrt_r)
    diff_sq = float(np.sum((mu_r - mu_s) ** 2))
    trace_term = float(np.trace(cov_r + cov_s - 2.0 * cov_prod_sqrt))
    return max(0.0, diff_sq + trace_term)


@torch.no_grad()
def evaluate_synthetic_generation(
    real_train_features: torch.Tensor,  # [N_train, F] flattened/pooled real train features
    real_holdout_features: torch.Tensor,  # [N_eval, F] flattened/pooled real holdout features
    synthetic_features: torch.Tensor,  # [N_syn, F] CVAE-decoded synthetic features
    modality: str,
    real_train_targets: torch.Tensor | None = None,
    real_holdout_targets: torch.Tensor | None = None,
    synthetic_targets: torch.Tensor | None = None,
    max_feature_cols: int = 256,
) -> LeaderboardReport:
    """
    Evaluate Stage-2 CVAE synthetic outputs across Distributional Fidelity,
    Correlation Preservation, TSTR Downstream Utility, and DCR Privacy.
    """
    # Subsample feature columns deterministically if evaluating flattened 3D volumes
    f_total = real_holdout_features.shape[-1]
    if f_total > max_feature_cols:
        col_idx = torch.linspace(0, f_total - 1, steps=max_feature_cols).long()
        r_tr = real_train_features[:, col_idx].detach().float().cpu()
        r_ho = real_holdout_features[:, col_idx].detach().float().cpu()
        s_syn = synthetic_features[:, col_idx].detach().float().cpu()
    else:
        r_tr = real_train_features.detach().float().cpu()
        r_ho = real_holdout_features.detach().float().cpu()
        s_syn = synthetic_features.detach().float().cpu()

    r_ho_np = r_ho.numpy()
    s_np = s_syn.numpy()

    # 1. Distributional Fidelity: Fréchet Distance + 1D Marginal Wasserstein-1
    fd_val = compute_gaussian_frechet_distance(r_ho_np, s_np)

    # Exact 1D Wasserstein-1 via quantile matching across `Q = 100` quantiles
    q_grid = np.linspace(0.01, 0.99, 99)
    q_real = np.quantile(r_ho_np, q_grid, axis=0)
    q_syn = np.quantile(s_np, q_grid, axis=0)
    w1_mean = float(np.mean(np.abs(q_real - q_syn)))

    # 2. Structural Coupling: Normalized Pairwise Correlation Frobenius Error
    std_r = np.std(r_ho_np, axis=0) + 1e-6
    std_s = np.std(s_np, axis=0) + 1e-6
    corr_r = np.nan_to_num(
        np.corrcoef((r_ho_np - r_ho_np.mean(0)) / std_r, rowvar=False), nan=0.0
    )
    corr_s = np.nan_to_num(
        np.corrcoef((s_np - s_np.mean(0)) / std_s, rowvar=False), nan=0.0
    )
    corr_err = float(
        np.linalg.norm(corr_r - corr_s, ord="fro") / max(1, corr_r.shape[0])
    )

    # 3. Privacy / Non-Memorization: Distance to Closest Record (DCR) Ratio
    # Compare median L2 distance from synthetic samples to `real_train` vs `real_holdout`
    d_to_train = torch.cdist(s_syn, r_tr).min(dim=1).values.median().item()
    d_to_holdout = torch.cdist(s_syn, r_ho).min(dim=1).values.median().item()
    dcr_ratio = float(d_to_train / max(1e-6, d_to_holdout))

    metrics: dict[str, float] = {
        "frechet_dist": fd_val,
        "marginal_w1": w1_mean,
        "corr_frobenius_err": corr_err,
        "privacy_dcr_ratio": dcr_ratio,
    }

    # 4. Downstream Utility: TSTR (Train on Synthetic, Test on Real) vs TRTR Ceiling
    if (
        real_train_targets is not None
        and real_holdout_targets is not None
        and synthetic_targets is not None
        and s_syn.shape[0] >= 8
        and r_tr.shape[0] >= 8
    ):
        w_syn = fit_ridge_probe(s_syn, synthetic_targets.detach().float().cpu())
        w_real = fit_ridge_probe(r_tr, real_train_targets.detach().float().cpu())
        y_ho = real_holdout_targets.detach().float().cpu()
        metrics["tstr_r2_synthetic"] = score_ridge_r2(r_ho, y_ho, w_syn)
        metrics["trtr_r2_real_ceiling"] = score_ridge_r2(r_ho, y_ho, w_real)

    return LeaderboardReport(
        task_name="Synthetic Modality Generation (Stage-2 CVAE)",
        modality=modality,
        metrics=metrics,
    )
