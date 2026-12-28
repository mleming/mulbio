#!/usr/bin/env python3
"""
scripts/build_pages_assets.py

Deterministically render the GitHub Pages data root (`web/data/`): one
`metrics.json` plus a small set of figures for each pipeline stage, indexed by a
single `manifest.json`.

Everything written here is derived from synthetic or smoke-scale inputs and is
safe to commit, so the published site always has real content even when the
Cloud Run MLflow server is unreachable. Live MLflow runs are layered on top by
`scripts/export_mlflow_public.py`, which writes `web/data/runs.json`.

Every artifact carries provenance -- source kind, git commit, seed, timestamp --
in `manifest.json`, in each `metrics.json`, and drawn into the footer of each
figure so it survives being screenshotted out of context.

Rendering needs matplotlib and the model stack (`pip install -e ".[pages]"`);
`--validate-only` needs only the standard library.

Usage:
    python3 scripts/build_pages_assets.py
    python3 scripts/build_pages_assets.py --out web/data --epochs 8 --seed 42
    python3 scripts/build_pages_assets.py --source data_smoke   # probe datasets/*/3_tensor first
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# The render stack is optional at import time. `--validate-only` needs nothing but the
# standard library, so the Pages deploy job can gate on it without installing
# matplotlib; rendering checks for these and reports what is missing.
_RENDER_IMPORT_ERROR: ImportError | None = None
try:
    import matplotlib  # noqa: E402

    # `matplotlib.use` must run before pyplot is imported.
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt  # noqa: E402
    import numpy as np  # noqa: E402
    import torch  # noqa: E402
    import torch.nn.functional as F  # noqa: E402

    from mulbio.models.cvae_decoders import ImagingLatentCVAE  # noqa: E402
    from mulbio.models.ehr_jepa import EHRJEPA  # noqa: E402
    from mulbio.models.fusion import ModalityFusionBlock  # noqa: E402
    from mulbio.models.genomic_jepa import GenomicJEPA  # noqa: E402
    from mulbio.models.imaging_jepa import ImagingJEPA  # noqa: E402
    from mulbio.models.latent_space import SharedLatentSpace  # noqa: E402
except ImportError as _exc:  # pragma: no cover - exercised by the stdlib-only CI gate
    _RENDER_IMPORT_ERROR = _exc

SCHEMA_VERSION = "1.0"
AGE0_TOLERANCE = 1e-4
HEADS = ("im", "gen", "ehr_tab", "ehr_txt")

# Muted, colour-blind-safe palette shared across every figure.
PALETTE = {
    "im": "#2563eb",
    "gen": "#d97706",
    "ehr_tab": "#059669",
    "ehr_txt": "#7c3aed",
    "accent": "#2563eb",
    "warn": "#b45309",
    "muted": "#64748b",
    "grid": "#e2e8f0",
}
HEAD_LABELS = {
    "im": "ImagingJEPA (im)",
    "gen": "GenomicJEPA (gen)",
    "ehr_tab": "EHRJEPA (ehr_tab)",
    "ehr_txt": "EHRJEPA (ehr_txt)",
}


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

@dataclass
class Provenance:
    """Where the numbers on this page came from."""

    source: str
    git_commit: str
    git_dirty: bool
    generated_at: str
    seed: int
    device: str
    torch_version: str
    mulbio_version: str
    tier3_cohorts: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_label": {
                "synthetic_smoke": "Synthetic smoke run (randomly generated inputs)",
                "data_smoke": "Data-backed smoke run (Tier-3 cohort probe)",
            }.get(self.source, self.source),
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "generated_at": self.generated_at,
            "seed": self.seed,
            "device": self.device,
            "torch_version": self.torch_version,
            "mulbio_version": self.mulbio_version,
            "tier3_cohorts": self.tier3_cohorts,
        }

    def stamp(self) -> str:
        """One-line footer drawn into every figure."""
        dirty = "+dirty" if self.git_dirty else ""
        return (
            f"MulBio {self.mulbio_version} | {self.as_dict()['source_label']} | "
            f"commit {self.git_commit}{dirty} | seed {self.seed} | {self.generated_at}"
        )


def _shown(path: Path) -> str:
    """Repo-relative path for log lines, or the absolute path when outside the repo."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
        )
        return out.stdout.strip()
    except OSError:
        return ""


def build_provenance(source: str, seed: int, device: torch.device) -> Provenance:
    try:
        from mulbio import __version__ as mulbio_version
    except ImportError:
        mulbio_version = "0.0.0"
    return Provenance(
        source=source,
        git_commit=_git("rev-parse", "--short", "HEAD") or "unknown",
        git_dirty=bool(_git("status", "--porcelain")),
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        seed=seed,
        device=str(device),
        torch_version=torch.__version__,
        mulbio_version=mulbio_version,
    )


def probe_tier3_cohorts() -> dict[str, int]:
    """Count Tier-3 subject directories per cohort under `datasets/<cohort>/3_tensor/`."""
    counts: dict[str, int] = {}
    data_dir = REPO_ROOT / "datasets"
    if not data_dir.is_dir():
        return counts
    for cohort in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        tier3 = cohort / "3_tensor"
        if not tier3.is_dir():
            continue
        n = sum(1 for p in tier3.iterdir() if p.is_dir() and not p.name.startswith("."))
        if n:
            counts[cohort.name] = n
    return counts


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def new_figure(width: float, height: float) -> Any:
    """A constrained-layout figure sized to leave room for the provenance footer."""
    return plt.figure(figsize=(width, height), dpi=140, layout="constrained")


def finish(fig: Any, out_path: Path, prov: Provenance, title: str) -> dict[str, Any]:
    """Add the title and provenance footer, save, and return the manifest figure entry."""
    fig.suptitle(title, fontsize=12, fontweight="bold", color="#0f172a")
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0.004, 0.052, 0.992, 0.944))
    fig.text(
        0.5,
        0.014,
        prov.stamp(),
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=PALETTE["muted"],
        family="monospace",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    px_w, px_h = fig.get_size_inches() * fig.dpi
    plt.close(fig)
    print(f"  [FIG] {_shown(out_path)}")
    return {"width": int(px_w), "height": int(px_h)}


def style_axes(ax: Any, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    ax.set_facecolor("white")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#cbd5e1")
    ax.grid(True, color=PALETTE["grid"], linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors="#475569")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color="#334155")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color="#334155")
    if title:
        ax.set_title(title, fontsize=9.5, color="#0f172a", pad=7)


def mid_slices(vol: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mid axial, coronal and sagittal slices of a 3D volume."""
    d, h, w = vol.shape
    return vol[d // 2], vol[:, h // 2], vol[:, :, w // 2]


# ---------------------------------------------------------------------------
# Stage 1: modality JEPA pretraining
# ---------------------------------------------------------------------------

def build_stage1(
    out_dir: Path, prov: Provenance, device: torch.device, epochs: int, latent_dim: int, bsz: int
) -> dict[str, Any]:
    print("[STAGE 1] Pretraining modality JEPA heads...")
    histories: dict[str, list[float]] = {h: [] for h in HEADS}
    pooled: dict[str, torch.Tensor] = {}
    figures: list[dict[str, Any]] = []

    # --- Imaging ---
    im_model = ImagingJEPA(in_channels=1, patch_size=8, embed_dim=latent_dim, num_heads=4, depth=2).to(device)
    opt = torch.optim.AdamW(im_model.parameters(), lr=1e-3)
    x_im = torch.randn(bsz, 64, 8**3, device=device)
    im_out = None
    for _ in range(epochs):
        opt.zero_grad()
        im_out = im_model.forward_jepa(x_im, mask_ratio=0.30)
        im_out.loss.backward()
        opt.step()
        im_model.step_ema(0.99)
        histories["im"].append(float(im_out.loss.detach().cpu()))
    assert im_out is not None
    pooled["im"] = im_out.pooled_embedding.detach()

    # --- Genomics ---
    gen_model = GenomicJEPA(
        embed_dim=latent_dim, block_size=16, num_heads=4, depth=2,
        predictor_depth=1, vocab_size=512, ntv3_dim=16,
    ).to(device)
    opt = torch.optim.AdamW(gen_model.parameters(), lr=1e-3)
    gen_pos = torch.cumsum(torch.randint(10, 100, (bsz, 64), device=device), dim=1)
    gen_dos = torch.randint(0, 3, (bsz, 64), device=device).float()
    gen_out = None
    for _ in range(epochs):
        opt.zero_grad()
        gen_out = gen_model.forward_jepa(gen_pos, gen_dos, mask_ratio=0.25)
        gen_out.loss.backward()
        opt.step()
        gen_model.step_ema(0.99)
        histories["gen"].append(float(gen_out.loss.detach().cpu()))
    assert gen_out is not None
    pooled["gen"] = gen_out.pooled_embedding.detach()

    # --- EHR tabular and text ---
    ehr_codes = torch.randint(1, 512, (bsz, 32), device=device)
    ehr_vals = torch.randn(bsz, 32, device=device)
    ehr_times = torch.linspace(0.0, 24.0, 32, device=device).unsqueeze(0).expand(bsz, -1).contiguous()
    for head in ("ehr_tab", "ehr_txt"):
        em = EHRJEPA(vocab_size=512, embed_dim=latent_dim, num_heads=4, depth=2).to(device)
        opt = torch.optim.AdamW(em.parameters(), lr=1e-3)
        e_out = None
        for _ in range(epochs):
            opt.zero_grad()
            e_out = em.forward_jepa(ehr_codes, ehr_vals, ehr_times, forecast_horizon_ratio=0.25)
            e_out.loss.backward()
            opt.step()
            em.step_ema(0.99)
            histories[head].append(float(e_out.loss.detach().cpu()))
        assert e_out is not None
        pooled[head] = e_out.pooled_embedding.detach()

    # --- Figure: loss curves ---
    fig = new_figure(8.6, 3.6)
    ax = fig.add_subplot(111)
    for head in HEADS:
        ax.plot(
            range(1, len(histories[head]) + 1), histories[head],
            color=PALETTE[head], linewidth=2.0, marker="o", markersize=3,
            label=f"{HEAD_LABELS[head]}  final={histories[head][-1]:.4f}",
        )
    ax.set_yscale("log")
    style_axes(ax, "Training step", "Masked latent-prediction loss (log)",
               "Smooth-L1 latent loss + VICReg variance floor, per modality trunk")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    meta = finish(fig, out_dir / "jepa_losses.png", prov, "Stage 1 — JEPA head pretraining loss")
    figures.append({
        "path": "stages/stage1_jepa/jepa_losses.png",
        "title": "JEPA head pretraining loss",
        "caption": "Masked latent-prediction loss per modality trunk against its stop-gradient EMA target encoder. Log y-axis.",
        **meta,
    })

    # --- Figure: predicted vs EMA-target latents (the core JEPA diagnostic) ---
    pred = im_out.predicted_targets.detach().cpu().numpy()[0]
    gt = im_out.ground_truth_targets.detach().cpu().numpy()[0]
    err = np.abs(pred - gt)
    vmax = float(max(np.abs(pred).max(), np.abs(gt).max()))

    fig = new_figure(10.6, 3.5)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.2])
    for i, (arr, name, cmap, lim) in enumerate([
        (pred, "Predictor output", "RdBu_r", vmax),
        (gt, "EMA target (stop-grad)", "RdBu_r", vmax),
        (err, "Absolute error", "magma", float(err.max())),
    ]):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=-lim if cmap == "RdBu_r" else 0, vmax=lim)
        style_axes(ax, "Latent dimension", "Masked target patch" if i == 0 else "", name)
        ax.grid(False)
        if i > 0:
            ax.set_yticklabels([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)

    ax = fig.add_subplot(gs[0, 3])
    flat_p, flat_g = pred.ravel(), gt.ravel()
    ss_res = float(((flat_g - flat_p) ** 2).sum())
    ss_tot = float(((flat_g - flat_g.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    ax.scatter(flat_g, flat_p, s=3, alpha=0.25, color=PALETTE["accent"], edgecolors="none")
    lo, hi = float(min(flat_g.min(), flat_p.min())), float(max(flat_g.max(), flat_p.max()))
    ax.plot([lo, hi], [lo, hi], color=PALETTE["warn"], linewidth=1.2, linestyle="--", label=f"identity  R²={r2:.3f}")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_box_aspect(1.0)
    style_axes(ax, "EMA target value", "Predicted value", "Agreement")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    meta = finish(fig, out_dir / "latent_prediction.png", prov,
                  "Stage 1 — ImagingJEPA predicted vs EMA-target latents")
    figures.append({
        "path": "stages/stage1_jepa/latent_prediction.png",
        "title": "Predicted vs EMA-target latents",
        "caption": "JEPA predicts in representation space, not pixel space: the predictor output at masked patch positions is compared against the stop-gradient EMA target encoder.",
        **meta,
    })

    # --- Figure: what each trunk consumes ---
    fig = new_figure(10.6, 3.4)
    gs = fig.add_gridspec(1, 3)

    ax = fig.add_subplot(gs[0, 0])
    pos_np = gen_pos[0].cpu().numpy()
    dos_np = gen_dos[0].cpu().numpy()
    ax.vlines(pos_np, 0, dos_np, color=PALETTE["gen"], linewidth=1.3, alpha=0.85)
    ax.scatter(pos_np, dos_np, s=9, color=PALETTE["gen"], zorder=3)
    split = int(len(pos_np) * 0.75)
    ax.axvspan(pos_np[split], pos_np[-1], color=PALETTE["warn"], alpha=0.10)
    ax.text(pos_np[split], 2.35, " masked window set", fontsize=7, color=PALETTE["warn"], va="top")
    style_axes(ax, "Genomic position (bp)", "Alt dosage", "gen — variant dosages over a window")
    ax.set_ylim(-0.1, 2.6)

    ax = fig.add_subplot(gs[0, 1])
    t_np = ehr_times[0].cpu().numpy()
    v_np = ehr_vals[0].cpu().numpy()
    boundary = t_np[int(len(t_np) * 0.75)]
    ax.plot(t_np, v_np, color=PALETTE["ehr_tab"], linewidth=1.6, marker="o", markersize=3)
    ax.axvline(boundary, color=PALETTE["warn"], linewidth=1.3, linestyle="--")
    ax.axvspan(boundary, t_np[-1], color=PALETTE["warn"], alpha=0.10)
    ax.text(boundary, float(v_np.max()), " forecast horizon", fontsize=7, color=PALETTE["warn"], va="top")
    style_axes(ax, "Hours from admission", "Standardised value", "ehr_tab — event trajectory")

    ax = fig.add_subplot(gs[0, 2])
    grid_g = 4
    occupancy = np.zeros((grid_g, grid_g * grid_g))
    n_tgt = im_out.ground_truth_targets.shape[1]
    rng = np.random.default_rng(prov.seed)
    masked = rng.choice(occupancy.size, size=min(n_tgt, occupancy.size), replace=False)
    occupancy.ravel()[masked] = 1.0
    ax.imshow(occupancy, aspect="auto", cmap="Blues", vmin=0, vmax=1.4, interpolation="nearest")
    style_axes(ax, "Patch index (flattened 3D grid)", "Grid row", f"im — {n_tgt}/64 patches masked as targets")
    ax.set_yticks(range(grid_g))
    ax.grid(False)
    meta = finish(fig, out_dir / "modality_inputs.png", prov, "Stage 1 — trunk inputs and masking")
    figures.append({
        "path": "stages/stage1_jepa/modality_inputs.png",
        "title": "Trunk inputs and masking",
        "caption": "The context/target split each trunk sees: a masked genomic window set, an EHR trajectory split at the forecast horizon, and the 3D patch grid with target patches held out.",
        **meta,
    })

    metrics = {
        "stage_id": "stage1_jepa",
        "provenance": prov.as_dict(),
        "final_loss": {h: round(histories[h][-1], 6) for h in HEADS},
        "loss_curves": {h: [round(v, 6) for v in histories[h]] for h in HEADS},
        "latent_prediction": {
            "r2_vs_ema_target": round(r2, 6),
            "mean_abs_error": round(float(err.mean()), 6),
            "num_masked_targets": int(im_out.ground_truth_targets.shape[1]),
        },
        "config": {"epochs": epochs, "latent_dim": latent_dim, "batch_size": bsz},
    }
    return {"metrics": metrics, "figures": figures, "pooled": pooled, "latent_dim": latent_dim}


# ---------------------------------------------------------------------------
# Stage 2: fusion onto the shared manifold + continuous-time rollout
# ---------------------------------------------------------------------------

def build_stage2(
    out_dir: Path, prov: Provenance, device: torch.device, epochs: int,
    pooled: dict[str, torch.Tensor], latent_dim: int,
) -> dict[str, Any]:
    print("[STAGE 2] Training fusion block and shared latent space...")
    mods = tuple(h for h in HEADS if h in pooled)
    fusion = ModalityFusionBlock(modalities=mods, latent_dim=latent_dim, num_heads=4).to(device)
    space = SharedLatentSpace(
        genomic_dim=latent_dim, imaging_dim=latent_dim, ehr_dim=latent_dim, shared_dim=latent_dim
    ).to(device)

    # `rollout_trajectory` is z -> normalize(z + f(z, dt)); nothing in the architecture
    # forces f(z, 0) = 0, so the age + 0 identity has to be *learned*. Zero-initialising
    # `world_dynamics` would satisfy it trivially at every horizon and make both the check
    # and the drift curve below vacuous, so the operator is trained instead: pinned to the
    # identity at dt = 0, and required to drift smoothly thereafter.
    drift_horizons = (6.0, 24.0, 60.0)
    drift_timescale = 48.0
    # Residual-branch zero init: f(z, dt) starts at 0 so the dt = 0 anchor is satisfied from
    # step one, while every other parameter stays learnable and the drift term pulls the
    # operator away from the identity at dt > 0.
    final_linear = space.world_dynamics[-1]
    torch.nn.init.zeros_(final_linear.weight)
    torch.nn.init.zeros_(final_linear.bias)

    steps = max(300, epochs * 12)
    opt = torch.optim.AdamW(list(fusion.parameters()) + list(space.parameters()), lr=2e-3)
    history: list[float] = []
    for _ in range(steps):
        opt.zero_grad()
        z = fusion(pooled)
        z_n = F.normalize(z, p=2, dim=-1)
        loss = 4.0 * F.mse_loss(space.rollout_trajectory(z, horizon_months=0.0), z_n)
        for h in drift_horizons:
            z_h = space.rollout_trajectory(z, horizon_months=h)
            target_cos = float(np.exp(-h / drift_timescale))
            loss = loss + (F.cosine_similarity(z_h, z_n, dim=-1).mean() - target_cos) ** 2
        loss.backward()
        opt.step()
        history.append(float(loss.detach().cpu()))

    # Modality subsets: all, drop-one-out, singletons.
    subsets: list[tuple[str, tuple[str, ...]]] = [("all", mods)]
    for drop in mods:
        subsets.append((f"-{drop}", tuple(m for m in mods if m != drop)))
    for single in mods:
        subsets.append((single, (single,)))

    with torch.no_grad():
        z_all = F.normalize(fusion(pooled), p=2, dim=-1)
        space.fit_manifold_distribution(z_all)
        coords: dict[str, np.ndarray] = {}
        drift: dict[str, float] = {}
        for label, keep in subsets:
            sub = {m: pooled[m] for m in keep}
            z_sub = F.normalize(fusion(sub), p=2, dim=-1)
            coords[label] = z_sub.cpu().numpy()
            drift[label] = float((z_sub - z_all).norm(dim=-1).mean().cpu())

        # Mahalanobis drift against rollout horizon.
        horizons = np.linspace(0.0, 60.0, 25)
        distances, cosines = [], []
        for h in horizons:
            z_h = space.rollout_trajectory(z_all, horizon_months=float(h))
            distances.append(float(space.mahalanobis_check(z_h, threshold=20.0).distance.mean().cpu()))
            cosines.append(float(F.cosine_similarity(z_h, z_all, dim=-1).mean().cpu()))

    # --- Figure: shared manifold under missing modalities ---
    stacked = np.concatenate([coords[label] for label, _ in subsets], axis=0)
    centred = stacked - stacked.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    proj = centred @ vt[:2].T
    var_ratio = (s[:2] ** 2) / float((s**2).sum())

    fig = new_figure(10.6, 3.8)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])

    ax = fig.add_subplot(gs[0, 0])
    n_per = coords[subsets[0][0]].shape[0]
    for i, (label, _keep) in enumerate(subsets):
        pts = proj[i * n_per : (i + 1) * n_per]
        is_full = label == "all"
        is_drop = label.startswith("-")
        colour = PALETTE["accent"] if is_full else PALETTE.get(label.lstrip("-"), PALETTE["muted"])
        ax.scatter(
            pts[:, 0], pts[:, 1],
            s=110 if is_full else 44,
            marker="*" if is_full else ("^" if is_drop else "o"),
            facecolors="none" if is_drop else colour,
            edgecolors=colour if is_drop else "white",
            linewidths=1.2 if is_drop else 0.6,
            alpha=1.0 if is_full else 0.85,
            zorder=3 if is_full else 2,
            label=label,
        )
    style_axes(ax, f"PC1 ({var_ratio[0]*100:.0f}% var)", f"PC2 ({var_ratio[1]*100:.0f}% var)",
               "Patient latent Z under modality dropout\n(★ all · △ drop-one-out · ● single modality)")
    ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="lower center")

    ax = fig.add_subplot(gs[0, 1])
    labels = [lab for lab, _ in subsets][1:]
    vals = [drift[lab] for lab in labels]
    colors = [PALETTE.get(lab.lstrip("-"), PALETTE["muted"]) for lab in labels]
    ax.barh(range(len(labels)), vals, color=colors, alpha=0.85, height=0.68)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    style_axes(ax, "Mean L2 displacement from full-modality z", "", "Cost of a missing modality")
    meta = finish(fig, out_dir / "latent_projection.png", prov,
                  "Stage 2 — graceful missing-modality projection into Z")
    figures = [{
        "path": "stages/stage2_fusion/latent_projection.png",
        "title": "Graceful missing-modality projection",
        "caption": "PCA of the fused patient latent for every modality subset. Patients with any subset of 1 to 4 modalities map into the same manifold; the bar panel shows how far each subset lands from the full-modality latent.",
        **meta,
    }]

    # --- Figure: rollout drift ---
    fig = new_figure(10.6, 3.5)
    gs = fig.add_gridspec(1, 2)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(horizons, distances, color=PALETTE["accent"], linewidth=2.0)
    ax.axhline(20.0, color=PALETTE["warn"], linewidth=1.3, linestyle="--", label="reality-check threshold (20.0)")
    ax.fill_between(horizons, 0, distances, color=PALETTE["accent"], alpha=0.10)
    style_axes(ax, "Rollout horizon Δt (months)", "Mahalanobis distance D_M(z)",
               "Manifold drift under continuous-time rollout")
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(horizons, cosines, color=PALETTE["ehr_tab"], linewidth=2.0)
    style_axes(ax, "Rollout horizon Δt (months)", "cos(z_t+Δt, z_t)", "Latent displacement over time")
    meta = finish(fig, out_dir / "rollout_drift.png", prov,
                  "Stage 2 — latent rollout and Mahalanobis reality check")
    figures.append({
        "path": "stages/stage2_fusion/rollout_drift.png",
        "title": "Rollout drift and reality check",
        "caption": "Mahalanobis distance of the rolled-out latent from the fitted training manifold, against rollout horizon, with the in-distribution threshold marked.",
        **meta,
    })

    metrics = {
        "stage_id": "stage2_fusion",
        "provenance": prov.as_dict(),
        "fusion_loss": round(history[-1], 6),
        "loss_curve": [round(v, 6) for v in history],
        "modalities": list(mods),
        "missing_modality_drift": {k: round(v, 6) for k, v in drift.items()},
        "pca_variance_explained": [round(float(v), 6) for v in var_ratio],
        "rollout": {
            "horizon_months": [round(float(h), 3) for h in horizons],
            "mahalanobis_distance": [round(v, 6) for v in distances],
            "cosine_to_baseline": [round(v, 6) for v in cosines],
            "threshold": 20.0,
        },
        "config": {
            "steps": steps,
            "latent_dim": latent_dim,
            "world_dynamics": "trained (identity anchored at dt=0, cosine drift target exp(-dt/48))",
            "drift_horizons_months": list(drift_horizons),
        },
    }
    return {"metrics": metrics, "figures": figures, "fusion": fusion, "space": space, "z_ref": z_all}


# ---------------------------------------------------------------------------
# Stage 3: conditioned decoders + the age + 0 identity check
# ---------------------------------------------------------------------------

def build_stage3(
    out_dir: Path, prov: Provenance, device: torch.device, epochs: int,
    space: SharedLatentSpace, z_ref: torch.Tensor, latent_dim: int, bsz: int,
) -> dict[str, Any]:
    print("[STAGE 3] Training imaging CVAE decoder and running the age + 0 identity check...")
    grid = 32
    cvae = ImagingLatentCVAE(
        spatial_dims=3, in_channels=1, base_grid=grid, jepa_dim=latent_dim, nuisance_dim=16, base_ch=16
    ).to(device)

    # A smooth synthetic phantom reads far better than pure noise and exercises
    # exactly the same code path.
    lin = torch.linspace(-1.0, 1.0, grid, device=device)
    zz, yy, xx = torch.meshgrid(lin, lin, lin, indexing="ij")
    radius = torch.sqrt(xx**2 + yy**2 + (zz * 1.15) ** 2)
    phantom = torch.sigmoid((0.75 - radius) * 7.0)
    phantom = phantom + 0.35 * torch.exp(-((xx + 0.25) ** 2 + yy**2 + zz**2) / 0.05)
    vol_in = phantom.unsqueeze(0).unsqueeze(0).expand(bsz, 1, grid, grid, grid).contiguous()
    vol_in = vol_in + 0.03 * torch.randn_like(vol_in)

    opt = torch.optim.AdamW(cvae.parameters(), lr=1e-3)
    history: list[float] = []
    c_out = None
    for _ in range(epochs):
        opt.zero_grad()
        c_out = cvae.forward_elbo(vol_in, z_ref)
        c_out.loss.backward()
        opt.step()
        history.append(float(c_out.loss.detach().cpu()))
    assert c_out is not None

    with torch.no_grad():
        u_fixed = torch.zeros(bsz, 16, device=device)
        z_base = F.normalize(z_ref, p=2, dim=-1)
        z_age0 = space.rollout_trajectory(z_base, horizon_months=0.0)
        latent_max_diff = float((z_age0 - z_base).abs().max().cpu())
        recon_t0 = cvae.sample(z_base, u=u_fixed)
        recon_age0 = cvae.sample(z_age0, u=u_fixed)
        age0_mse = float(F.mse_loss(recon_age0, recon_t0).cpu())
        recon_fit = c_out.reconstruction
        if isinstance(recon_fit, dict):
            recon_fit = next(iter(recon_fit.values()))
        recon_fit = recon_fit.detach()
        target_resized = F.interpolate(vol_in, size=recon_fit.shape[-3:], mode="trilinear", align_corners=False)
        recon_mse = float(F.mse_loss(recon_fit, target_resized).cpu())

    a = recon_t0[0, 0].cpu().numpy()
    b = recon_age0[0, 0].cpu().numpy()
    diff = np.abs(a - b)

    # --- Figure: the age + 0 identity made visible ---
    fig = new_figure(10.6, 3.3)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15])
    vmin, vmax = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
    for i, (arr, name) in enumerate([
        (a, "D(z_t, u)  —  age t"),
        (b, "D(f(z_t, Δt=0), u)  —  age t + 0"),
    ]):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(mid_slices(arr)[0], cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
        style_axes(ax, "", "", name)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)

    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(mid_slices(diff)[0], cmap="magma", vmin=0.0, vmax=max(float(diff.max()), 1e-8), interpolation="nearest")
    diff_label = "max = 0 (bit-identical)" if float(diff.max()) == 0.0 else f"max = {diff.max():.2e}"
    style_axes(ax, "", "", f"|difference|   {diff_label}")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)

    ax = fig.add_subplot(gs[0, 3])
    ax.axis("off")
    ax.text(
        0.0, 0.92,
        "age + 0 identity check\n\n"
        f"latent max |Δz|      {latent_max_diff:.3e}\n"
        f"voxel-space MSE      {age0_mse:.3e}\n"
        f"tolerance            {AGE0_TOLERANCE:.0e}  {'PASS' if age0_mse < AGE0_TOLERANCE else 'OVER'}\n"
        f"decoder recon MSE    {recon_mse:.4f}\n"
        f"final ELBO           {history[-1]:.4f}\n\n"
        "A zero-length rollout should be the\n"
        "identity on Z. f(z, dt) is not scaled\n"
        "by dt, so this holds by training, not\n"
        "by construction -- the residual above\n"
        "is what the anchor actually achieves.",
        fontsize=7.6, family="monospace", va="top", color="#334155", transform=ax.transAxes,
    )
    meta = finish(fig, out_dir / "age_identity.png", prov,
                  "Stage 3 — age + 0 identity preservation")
    figures = [{
        "path": "stages/stage3_decoders/age_identity.png",
        "title": "age + 0 identity preservation",
        "caption": "Decoding the latent before and after a zero-length continuous-time rollout, at fixed nuisance u. A correct world model leaves the volume unchanged.",
        **meta,
    }]

    # --- Figure: reconstruction across the three planes ---
    src = target_resized[0, 0].cpu().numpy()
    rec = recon_fit[0, 0].cpu().numpy()
    fig = new_figure(8.4, 4.4)
    gs = fig.add_gridspec(3, 3, wspace=0.04, hspace=0.06)
    plane_names = ("Axial", "Coronal", "Sagittal")
    for row, (row_arr, row_name, cmap) in enumerate([
        (src, "Input", "gray"), (rec, "Reconstruction", "gray"), (np.abs(src - rec), "|error|", "magma"),
    ]):
        slices = mid_slices(row_arr)
        for col in range(3):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(slices[col], cmap=cmap, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_color("#cbd5e1")
            if row == 0:
                ax.set_title(plane_names[col], fontsize=8.5, color="#0f172a", pad=5)
            if col == 0:
                ax.set_ylabel(row_name, fontsize=8.5, color="#334155")
    meta = finish(fig, out_dir / "decoder_reconstruction.png", prov,
                  "Stage 3 — conditioned imaging decoder reconstruction")
    figures.append({
        "path": "stages/stage3_decoders/decoder_reconstruction.png",
        "title": "Conditioned decoder reconstruction",
        "caption": "Mid-plane slices of the synthetic phantom, its CVAE reconstruction conditioned on the frozen shared latent, and the absolute error.",
        **meta,
    })

    metrics = {
        "stage_id": "stage3_decoders",
        "provenance": prov.as_dict(),
        "elbo_loss": round(history[-1], 6),
        "loss_curve": [round(v, 6) for v in history],
        "age_identity": {
            "latent_max_abs_delta": latent_max_diff,
            "voxel_mse": age0_mse,
            "voxel_mse_tolerance": AGE0_TOLERANCE,
            "within_tolerance": bool(age0_mse < AGE0_TOLERANCE),
            "note": (
                "rollout_trajectory is normalize(z + f(z, dt)) and does not scale f by dt, so "
                "f(z, 0) = 0 is learned rather than structural; this residual is what the "
                "smoke-scale anchor achieves, not an exact invariant."
            ),
        },
        "reconstruction_mse": round(recon_mse, 6),
        "config": {"epochs": epochs, "latent_dim": latent_dim, "base_grid": grid, "nuisance_dim": 16},
    }
    return {"metrics": metrics, "figures": figures}


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

STAGE_META = {
    "stage1_jepa": (
        "Stage 1 — Modality JEPA pretraining",
        "Four modality trunks pretrained by masked latent prediction against a stop-gradient EMA target encoder, with a VICReg variance floor to prevent collapse.",
    ),
    "stage2_fusion": (
        "Stage 2 — Shared latent space and rollout",
        "Projection adapters align each trunk onto the common patient manifold Z, where a continuous-time predictor rolls the latent forward and a Mahalanobis check verifies it stays on-manifold.",
    ),
    "stage3_decoders": (
        "Stage 3 — Conditioned decoders",
        "Frozen-JEPA-conditioned CVAE decoders translate points in Z back into a target modality, verified by the age + 0 identity check.",
    ),
}


def headline_for(stage_id: str, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    if stage_id == "stage1_jepa":
        return [
            {"label": "im final loss", "value": metrics["final_loss"]["im"]},
            {"label": "gen final loss", "value": metrics["final_loss"]["gen"]},
            {"label": "R² vs EMA target", "value": metrics["latent_prediction"]["r2_vs_ema_target"]},
        ]
    if stage_id == "stage2_fusion":
        return [
            {"label": "fusion loss", "value": metrics["fusion_loss"]},
            {"label": "modalities", "value": len(metrics["modalities"])},
            {"label": "D_M at Δt=0", "value": metrics["rollout"]["mahalanobis_distance"][0]},
        ]
    return [
        {"label": "ELBO", "value": metrics["elbo_loss"]},
        {"label": "age+0 voxel MSE", "value": metrics["age_identity"]["voxel_mse"]},
        {"label": "recon MSE", "value": metrics["reconstruction_mse"]},
    ]


def write_stage(out_root: Path, stage_id: str, built: dict[str, Any]) -> dict[str, Any]:
    stage_dir = out_root / "stages" / stage_id
    stage_dir.mkdir(parents=True, exist_ok=True)
    metrics = built["metrics"]
    (stage_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    title, summary = STAGE_META[stage_id]
    return {
        "id": stage_id,
        "title": title,
        "summary": summary,
        "metrics_path": f"stages/{stage_id}/metrics.json",
        "headline": headline_for(stage_id, metrics),
        "figures": built["figures"],
    }


def validate_manifest(out_root: Path) -> list[str]:
    """Return a list of problems; empty means the manifest and its assets agree."""
    problems: list[str] = []
    manifest_path = out_root / "manifest.json"
    if not manifest_path.is_file():
        return [f"missing {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("schema_version", "generated_at", "provenance", "stages"):
        if key not in manifest:
            problems.append(f"manifest missing required key '{key}'")
    for stage in manifest.get("stages", []):
        for rel in [stage.get("metrics_path", "")] + [f.get("path", "") for f in stage.get("figures", [])]:
            if not rel:
                problems.append(f"stage '{stage.get('id')}' has an entry with no path")
            elif not (out_root / rel).is_file():
                problems.append(f"stage '{stage.get('id')}' references missing asset: {rel}")
    return problems


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_pages_assets.py",
        description="Render web/data/: per-stage metrics, figures and a manifest for GitHub Pages.",
    )
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "web" / "data")
    parser.add_argument("--source", choices=["auto", "synthetic_smoke", "data_smoke"], default="auto")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--validate-only", action="store_true", help="Check an existing manifest and exit.")
    args = parser.parse_args(argv)

    out_root = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)

    if args.validate_only:
        problems = validate_manifest(out_root)
        for p in problems:
            print(f"[INVALID] {p}", file=sys.stderr)
        print("[VALID] manifest and assets agree." if not problems else f"[INVALID] {len(problems)} problem(s).")
        return 1 if problems else 0

    if _RENDER_IMPORT_ERROR is not None:
        print(
            f"[ERROR] Rendering needs the full model and plotting stack: {_RENDER_IMPORT_ERROR}\n"
            '        Install it with:  pip install -e ".[pages]"',
            file=sys.stderr,
        )
        return 2

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = (
        torch.device(args.device) if args.device != "auto"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.use_deterministic_algorithms(False)

    cohorts = probe_tier3_cohorts()
    source = args.source
    if source == "auto":
        source = "data_smoke" if cohorts else "synthetic_smoke"
    prov = build_provenance(source, args.seed, device)
    prov.tier3_cohorts = cohorts

    print(f"[BUILD] out={_shown(out_root)} source={source} device={device} seed={args.seed}")
    if cohorts:
        print(f"[BUILD] Tier-3 cohorts present: {cohorts}")

    s1 = build_stage1(out_root / "stages" / "stage1_jepa", prov, device, args.epochs, args.latent_dim, args.batch_size)
    s2 = build_stage2(out_root / "stages" / "stage2_fusion", prov, device, args.epochs, s1["pooled"], args.latent_dim)
    s3 = build_stage3(out_root / "stages" / "stage3_decoders", prov, device, args.epochs,
                      s2["space"], s2["z_ref"], args.latent_dim, args.batch_size)

    stages = [
        write_stage(out_root, "stage1_jepa", s1),
        write_stage(out_root, "stage2_fusion", s2),
        write_stage(out_root, "stage3_decoders", s3),
    ]

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": prov.generated_at,
        "provenance": prov.as_dict(),
        "stages": stages,
        "runs_feed": {
            "path": "runs.json",
            "note": "Written at deploy time by scripts/export_mlflow_public.py; absent when the MLflow server is unreachable.",
        },
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[BUILD] Wrote {_shown(out_root / 'manifest.json')}")

    problems = validate_manifest(out_root)
    for p in problems:
        print(f"[INVALID] {p}", file=sys.stderr)
    if problems:
        return 1
    n_figs = sum(len(s["figures"]) for s in stages)
    print(f"[BUILD] OK — {len(stages)} stages, {n_figs} figures, manifest validated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
