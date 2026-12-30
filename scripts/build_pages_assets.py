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
import copy
import json
import math
import re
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

# Needed on the failure path below, so it must not live inside the try: stdlib only.
from mulbio._env import install_hint  # noqa: E402

# stdlib-only, like `_env` above, so `--validate-only` keeps working in the Pages
# deploy job without the render stack installed.
from mulbio.stage_config import StageConfigError, apply_stage_config  # noqa: E402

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

    from mulbio.data.survival import (  # noqa: E402
        DEFAULT_HORIZON_DAYS,
        build_survival_labels,
    )
    from mulbio.eval.benchmarks import (  # noqa: E402
        BenchmarkResult,
        brain_age_probe,
        identity_at_zero,
        leave_one_cohort_out,
        multistep_additivity,
        persistence_skill,
        random_encoder_control,
        sex_probe,
        site_probe,
        time_reversal_consistency,
        unimodal_ablation,
    )
    from mulbio.eval.clinical import (  # noqa: E402
        brier_score,
        calibration_curve,
        concordance_index,
        crossmodal_probe_matrix,
        expected_calibration_error,
        linear_probe,
        psnr,
        ssim,
    )
    from mulbio.models.cvae_decoders import ImagingLatentCVAE  # noqa: E402
    from mulbio.models.ehr_jepa import EHRJEPA  # noqa: E402
    from mulbio.models.fusion import ModalityFusionBlock
    from mulbio.models.fusion_objective import FusionObjective  # noqa: E402
    from mulbio.models.genomic_jepa import GenomicJEPA  # noqa: E402
    from mulbio.models.heads import CensoredSurvivalHead  # noqa: E402
    from mulbio.models.imaging_jepa import ImagingJEPA  # noqa: E402
    from mulbio.models.latent_space import SharedLatentSpace  # noqa: E402
except ImportError as _exc:  # pragma: no cover - exercised by the stdlib-only CI gate
    _RENDER_IMPORT_ERROR = _exc

SCHEMA_VERSION = "1.0"
AGE0_TOLERANCE = 1e-4
HEADS = ("im", "gen", "ehr_tab", "ehr_txt")

# Display format first: the page shows FIGURE_FORMATS[0] and offers the rest as
# downloads. PDF is included because that is what belongs in a paper.
FIGURE_FORMATS: tuple[str, ...] = ("svg", "png", "pdf")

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
                "synthetic_smoke": "Simulated cohort, known ground-truth factors",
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
# Synthetic cohort with known ground truth
# ---------------------------------------------------------------------------

# Latent factors the simulated population is built from, and which modality carries each.
# Making this explicit is what lets the cross-modal matrix in Stage 4 be read as a result:
# genomics should recover the polygenic factor and nothing else, imaging should recover
# the age/atrophy factors, and the EHR trunks should recover the physiological ones.
COHORT_LABELS = ("adni_like", "oasis_like", "mimic_like", "eicu_like")

TARGET_VARIABLES: dict[str, str] = {
    "polygenic_risk_score": "Standardised additive genetic risk",
    "apoe4_carrier": "Binary high-genetic-risk carrier status",
    "brain_age_gap": "Predicted minus chronological age (years)",
    "cognitive_score": "Cognitive battery total (MMSE-like, 0-30)",
    "creatinine": "Serum creatinine (mg/dL)",
    "haemoglobin": "Haemoglobin (g/dL)",
}


@dataclass
class SyntheticCohort:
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


def build_synthetic_cohort(
    n_subjects: int, device: torch.device, seed: int, grid: int = 32, n_patches: int = 64
) -> SyntheticCohort:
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
    severity = 0.45 * genetic + 0.86 * rnd(n)       # partly genetic, mostly not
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
        torch.full((n, n_variants), 2.0), torch.sigmoid(logit).clamp(0.02, 0.98), generator=g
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
        times = torch.linspace(0.0, 24.0, n_events).unsqueeze(0).expand(n, -1).contiguous()
        ehr[key] = (codes, vals, times)

    # --- clinical readout variables ---
    targets = {
        "polygenic_risk_score": genetic + 0.1 * rnd(n),
        "apoe4_carrier": (genetic > 0.6).float(),
        "brain_age_gap": 4.0 * chrono_age + 1.2 * severity + 0.8 * rnd(n),
        "cognitive_score": (26.0 - 3.2 * severity - 0.9 * chrono_age + 0.7 * rnd(n)).clamp(0, 30),
        "creatinine": (1.0 + 0.35 * inflammation + 0.12 * severity + 0.08 * rnd(n)).clamp_min(0.2),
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
    return SyntheticCohort(
        subject_ids=[f"SYN{i:05d}" for i in range(n)],
        cohort_of=[COHORT_LABELS[int(c)] for c in cohort_idx],
        factors={"genetic": genetic, "chrono_age": chrono_age,
                 "severity": severity, "inflammation": inflammation,
                 "sex_male": sex_male, "cohort_idx": cohort_idx.float()},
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

    # Three renderings of the same figure, from one draw:
    #   .svg  what the page shows - vector, so it stays sharp at any zoom and on
    #         any display, where a raster is fixed at whatever dpi produced it
    #   .png  the download most people want, and what older tooling accepts
    #   .pdf  vector for LaTeX; this is the one a paper should cite
    # They are byte-identical in content by construction, so the figure a reader
    # downloads is the figure they were looking at.
    written = []
    for suffix in FIGURE_FORMATS:
        path = out_path.with_suffix(f".{suffix}")
        # transparent=False keeps the white plot background in SVG too, so the
        # figure does not become unreadable on the page's dark theme.
        fig.savefig(path, facecolor="white", transparent=False)
        written.append(suffix)

    px_w, px_h = fig.get_size_inches() * fig.dpi
    plt.close(fig)
    sizes = ", ".join(
        f"{s}:{out_path.with_suffix('.' + s).stat().st_size // 1024}K" for s in written
    )
    print(f"  [FIG] {_shown(out_path.with_suffix(''))}.{{{','.join(written)}}}  ({sizes})")
    return {"width": int(px_w), "height": int(px_h), "formats": written}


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
    out_dir: Path, prov: Provenance, device: torch.device, epochs: int, latent_dim: int, bsz: int,
    cohort: SyntheticCohort | None = None,
) -> dict[str, Any]:
    print("[STAGE 1] Pretraining modality JEPA heads...")
    tr = cohort.train_idx if cohort is not None else None
    histories: dict[str, list[float]] = {h: [] for h in HEADS}
    pooled: dict[str, torch.Tensor] = {}
    figures: list[dict[str, Any]] = []

    # --- Imaging ---
    im_model = ImagingJEPA(in_channels=1, patch_size=8, embed_dim=latent_dim, num_heads=4, depth=2).to(device)
    opt = torch.optim.AdamW(im_model.parameters(), lr=1e-3)
    x_im = cohort.im_patches[tr] if cohort is not None else torch.randn(bsz, 64, 8**3, device=device)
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
    if cohort is not None:
        gen_pos, gen_dos = cohort.gen_pos[tr], cohort.gen_dos[tr]
    else:
        # Shared loci across the batch, for the same reason as the cohort builder above.
        gen_pos = torch.cumsum(
            torch.randint(10, 100, (1, 64), device=device), dim=1
        ).repeat(bsz, 1)
        gen_dos = torch.randint(0, 3, (bsz, 64), device=device).float()
    gen_out = None
    gen_steps = epochs * 4
    for _ in range(gen_steps):
        opt.zero_grad()
        gen_out = gen_model.forward_jepa(gen_pos, gen_dos, mask_ratio=0.25)
        gen_out.loss.backward()
        opt.step()
        gen_model.step_ema(0.99)
        histories["gen"].append(float(gen_out.loss.detach().cpu()))
    assert gen_out is not None
    pooled["gen"] = gen_out.pooled_embedding.detach()

    # --- EHR tabular and text ---
    ehr_models: dict[str, EHRJEPA] = {}
    for head in ("ehr_tab", "ehr_txt"):
        if cohort is not None:
            ehr_codes, ehr_vals, ehr_times = (x[tr] for x in cohort.ehr[head])
        else:
            ehr_codes = torch.randint(1, 512, (bsz, 32), device=device)
            ehr_vals = torch.randn(bsz, 32, device=device)
            ehr_times = torch.linspace(0.0, 24.0, 32, device=device).unsqueeze(0).expand(bsz, -1).contiguous()
        em = EHRJEPA(vocab_size=512, embed_dim=latent_dim, num_heads=4, depth=2).to(device)
        ehr_models[head] = em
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
    encoders = {"im": im_model, "gen": gen_model, **ehr_models}
    return {"metrics": metrics, "figures": figures, "pooled": pooled,
            "latent_dim": latent_dim, "encoders": encoders}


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

    # The temporal terms above constrain only the OPERATOR: with `z` on both sides,
    # nothing in them references the modality inputs, so they are satisfied by any
    # representation at all (a constant included) and gave the fusion block no reason
    # to carry information. `objective` supplies the missing half: reconstruct each
    # modality latent back out of `z_fused` through that modality's own head, with a
    # VICReg floor so the solution cannot collapse.
    objective = FusionObjective(mods, latent_dim=latent_dim).to(device)

    steps = max(300, epochs * 12)
    opt = torch.optim.AdamW(
        list(fusion.parameters()) + list(space.parameters()) + list(objective.parameters()),
        lr=2e-3,
    )
    history: list[float] = []
    obj_history: list[dict[str, float]] = []
    for _ in range(steps):
        opt.zero_grad()
        z = fusion(pooled)
        z_n = F.normalize(z, p=2, dim=-1)
        loss = 4.0 * F.mse_loss(space.rollout_trajectory(z, horizon_months=0.0), z_n)
        for h in drift_horizons:
            z_h = space.rollout_trajectory(z, horizon_months=h)
            target_cos = float(np.exp(-h / drift_timescale))
            loss = loss + (F.cosine_similarity(z_h, z_n, dim=-1).mean() - target_cos) ** 2
        obj_out = objective(z, pooled)
        loss = loss + obj_out.loss
        loss.backward()
        opt.step()
        history.append(float(loss.detach().cpu()))
        obj_history.append(obj_out.as_metrics())
    print(
        f"  [STAGE 2] recon={obj_history[-1]['fusion_recon']:.4f} "
        f"var={obj_history[-1]['fusion_var']:.4f} cov={obj_history[-1]['fusion_cov']:.4f}"
    )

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
    cohort: SyntheticCohort | None = None,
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
    if cohort is not None:
        # Cap the decoder's training set: 32^3 volumes are the most expensive thing here,
        # and the readout in Stage 4 is scored on the held-out split regardless.
        n_dec = min(96, int(cohort.train_idx.numel()), int(z_ref.shape[0]))
        vol_in = cohort.volumes[cohort.train_idx[:n_dec]].to(device)
        z_ref = z_ref[:n_dec]
    else:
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
        u_fixed = torch.zeros(z_ref.shape[0], 16, device=device)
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
    return {"metrics": metrics, "figures": figures, "cvae": cvae}


# ---------------------------------------------------------------------------
# Stage 4: held-out clinical readout
# ---------------------------------------------------------------------------

def _encode_all(encoders: dict[str, Any], cohort: SyntheticCohort, idx: torch.Tensor,
                device: torch.device) -> dict[str, torch.Tensor]:
    """Encode one split with each frozen trunk.

    `torch.no_grad()` is entered inside the body rather than used as a decorator: a
    decorator is evaluated at import time, which would break `--validate-only` on a
    machine without the render stack installed -- exactly the case the Pages deploy job
    runs in.
    """
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, model in encoders.items():
            model.eval()
            if name == "im":
                out[name] = model.encode(cohort.im_patches[idx].to(device)).cpu()
            elif name == "gen":
                out[name] = model.encode(
                    cohort.gen_pos[idx].to(device), cohort.gen_dos[idx].to(device)
                ).cpu()
            else:
                c, v, t = (x[idx].to(device) for x in cohort.ehr[name])
                out[name] = model.encode(c, v, t).cpu()
    return out


def build_stage4(
    out_dir: Path, prov: Provenance, device: torch.device, epochs: int,
    cohort: SyntheticCohort, encoders: dict[str, Any], fusion: Any, space: SharedLatentSpace,
    cvae: Any, latent_dim: int,
) -> dict[str, Any]:
    """Score the frozen representations on held-out subjects the way a clinician would ask."""
    print("[STAGE 4] Scoring held-out clinical readouts...")
    tr, te = cohort.train_idx, cohort.test_idx
    z_tr = _encode_all(encoders, cohort, tr, device)
    z_te = _encode_all(encoders, cohort, te, device)
    with torch.no_grad():
        z_tr["fused"] = fusion({k: v.to(device) for k, v in z_tr.items()}).cpu()
        z_te["fused"] = fusion({k: v.to(device) for k, v in z_te.items()}).cpu()

    y_tr = {k: v[tr] for k, v in cohort.targets.items()}
    y_te = {k: v[te] for k, v in cohort.targets.items()}
    matrix = crossmodal_probe_matrix(z_tr, z_te, y_tr, y_te, ridge=1.0)

    # A linear probe on the raw inputs bounds what any representation of that modality
    # could carry. Showing it next to the learned latents turns each cell into "how much of
    # the available signal did the trunk actually keep".
    raw_tr: dict[str, torch.Tensor] = {
        "gen": cohort.gen_dos[tr].float().cpu(),
        "im": cohort.im_patches[tr].reshape(int(tr.numel()), -1)[:, :256].float().cpu(),
        "ehr_tab": cohort.ehr["ehr_tab"][1][tr].float().cpu(),
        "ehr_txt": cohort.ehr["ehr_txt"][1][tr].float().cpu(),
    }
    raw_te: dict[str, torch.Tensor] = {
        "gen": cohort.gen_dos[te].float().cpu(),
        "im": cohort.im_patches[te].reshape(int(te.numel()), -1)[:, :256].float().cpu(),
        "ehr_tab": cohort.ehr["ehr_tab"][1][te].float().cpu(),
        "ehr_txt": cohort.ehr["ehr_txt"][1][te].float().cpu(),
    }
    raw_matrix = crossmodal_probe_matrix(raw_tr, raw_te, y_tr, y_te, ridge=1.0)
    ceiling = {v: max(raw_matrix[m][v].r2 for m in raw_matrix) for v in TARGET_VARIABLES}

    mods = [m for m in ("gen", "im", "ehr_tab", "ehr_txt", "fused") if m in matrix]
    variables = list(TARGET_VARIABLES)
    r2 = np.array([[matrix[m][v].r2 for v in variables] for m in mods])

    # --- Figure: cross-modal predictiveness matrix ---
    fig = new_figure(10.6, 4.2)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1])
    ax = fig.add_subplot(gs[0, 0])
    im_h = ax.imshow(np.clip(r2, 0.0, 1.0), cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(variables)))
    ax.set_xticklabels([v.replace("_", "\n") for v in variables], fontsize=7)
    ax.set_yticks(range(len(mods)))
    ax.set_yticklabels(mods, fontsize=8)
    for i in range(len(mods)):
        for j in range(len(variables)):
            val = r2[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if val < 0.55 else "#0f172a")
    style_axes(ax, "", "Source modality latent", "Held-out R² — which modality predicts which variable")
    ax.grid(False)
    fig.colorbar(im_h, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=6)

    ax = fig.add_subplot(gs[0, 1])
    best = sorted(((matrix["fused"][v].r2, v) for v in variables), reverse=True)
    ypos = range(len(best))
    ax.barh(ypos, [max(ceiling[b[1]], 0.0) for b in best], color=PALETTE["muted"], alpha=0.30,
            height=0.62, label="raw-input ceiling")
    ax.barh(ypos, [max(b[0], 0.0) for b in best], color=PALETTE["accent"], alpha=0.9,
            height=0.38, label="fused latent")
    ax.set_yticks(list(ypos))
    ax.set_yticklabels([b[1] for b in best], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    style_axes(ax, "Held-out R²", "", "Captured vs available signal")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    meta = finish(fig, out_dir / "crossmodal_readout.png", prov,
                  "Stage 4 — cross-modal clinical readout on held-out subjects")
    figures = [{
        "path": "stages/stage4_evaluation/crossmodal_readout.png",
        "title": "Cross-modal clinical readout",
        "caption": ("Ridge probes fitted on train latents and scored on held-out subjects. Each cell is "
                    "the R² for predicting that clinical variable from that modality alone, so the row "
                    "for gen shows exactly which tabular variables genomics carries."),
        **meta,
    }]

    # --- Figure: per-variable accuracy and per-cohort breakdown ---
    cohort_names = sorted(set(cohort.cohort_of))
    te_cohorts = [cohort.cohort_of[int(i)] for i in te]
    per_cohort = np.full((len(cohort_names), len(variables)), np.nan)
    cohort_counts: dict[str, int] = {}
    for ci, cname in enumerate(cohort_names):
        mask = torch.tensor([c == cname for c in te_cohorts])
        cohort_counts[cname] = int(mask.sum())
        if int(mask.sum()) < 12:
            continue
        for vj, var in enumerate(variables):
            pr = linear_probe(z_tr["fused"], y_tr[var], z_te["fused"][mask], y_te[var][mask], ridge=1.0)
            per_cohort[ci, vj] = pr.r2

    fig = new_figure(10.6, 4.0)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3])
    ax = fig.add_subplot(gs[0, 0])
    maes = [matrix["fused"][v].mae for v in variables]
    ax.barh(range(len(variables)), maes, color=PALETTE["ehr_tab"], alpha=0.85, height=0.62)
    ax.set_yticks(range(len(variables)))
    ax.set_yticklabels(variables, fontsize=7.5)
    ax.invert_yaxis()
    style_axes(ax, "Held-out MAE (target units)", "", "Error in the variable's own units")

    ax = fig.add_subplot(gs[0, 1])
    masked = np.ma.masked_invalid(np.clip(per_cohort, -0.2, 1.0))
    im_h = ax.imshow(masked, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(variables)))
    ax.set_xticklabels([v.replace("_", "\n") for v in variables], fontsize=6.5)
    ax.set_yticks(range(len(cohort_names)))
    ax.set_yticklabels([f"{c}  (n={cohort_counts[c]})" for c in cohort_names], fontsize=7.5)
    for i in range(len(cohort_names)):
        for j in range(len(variables)):
            if not np.isnan(per_cohort[i, j]):
                ax.text(j, i, f"{per_cohort[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if per_cohort[i, j] < 0.55 else "#0f172a")
    style_axes(ax, "", "Test cohort", "Held-out R² by cohort — site generalisation")
    ax.grid(False)
    fig.colorbar(im_h, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=6)
    meta = finish(fig, out_dir / "cohort_breakdown.png", prov,
                  "Stage 4 — readout error and per-cohort generalisation")
    figures.append({
        "path": "stages/stage4_evaluation/cohort_breakdown.png",
        "title": "Error and per-cohort generalisation",
        "caption": ("Left: held-out mean absolute error in each variable's own units. Right: the same "
                    "fused-latent probe scored separately within each simulated cohort, which is where "
                    "site effects and acquisition differences show up."),
        **meta,
    })

    # --- Image reconstruction fidelity on held-out volumes ---
    with torch.no_grad():
        vols_te = cohort.volumes[te].to(device)
        z_fused_te = z_te["fused"].to(device)
        rec = cvae.forward_elbo(vols_te, z_fused_te).reconstruction
        if isinstance(rec, dict):
            rec = next(iter(rec.values()))
        rec = rec.detach()
        ref = F.interpolate(vols_te, size=rec.shape[-3:], mode="trilinear", align_corners=False)
    psnrs = [psnr(ref[i], rec[i], data_range=1.0) for i in range(ref.shape[0])]
    ssims = [ssim(ref[i : i + 1], rec[i : i + 1], data_range=1.0) for i in range(ref.shape[0])]
    finite_psnr = [p for p in psnrs if math.isfinite(p)]

    fig = new_figure(10.6, 3.6)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.4])
    for col, (vals, name, unit, colour) in enumerate([
        (finite_psnr, "PSNR", "dB", PALETTE["accent"]),
        (ssims, "SSIM", "", PALETTE["gen"]),
    ]):
        ax = fig.add_subplot(gs[0, col])
        ax.hist(vals, bins=18, color=colour, alpha=0.85, edgecolor="white", linewidth=0.5)
        med = float(np.median(vals))
        ax.axvline(med, color=PALETTE["warn"], linewidth=1.4, linestyle="--",
                   label=f"median {med:.3g}{unit and ' ' + unit}")
        style_axes(ax, f"{name}{unit and ' (' + unit + ')'}", "Held-out volumes" if col == 0 else "",
                   f"{name} on held-out reconstructions")
        ax.legend(fontsize=7, frameon=False)

    ax = fig.add_subplot(gs[0, 2])
    worst = int(np.argmin(ssims))
    panels = [(ref[worst, 0].cpu().numpy(), "reference"),
              (rec[worst, 0].cpu().numpy(), "reconstruction"),
              (np.abs(ref[worst, 0].cpu().numpy() - rec[worst, 0].cpu().numpy()), "|error|")]
    ax.axis("off")
    sub_gs = gs[0, 2].subgridspec(1, 3, wspace=0.05)
    for j, (arr, nm) in enumerate(panels):
        sax = fig.add_subplot(sub_gs[0, j])
        sax.imshow(mid_slices(arr)[0], cmap="magma" if j == 2 else "gray", interpolation="nearest")
        sax.set_xticks([])
        sax.set_yticks([])
        sax.set_title(nm, fontsize=7.5, color="#0f172a", pad=4)
    meta = finish(fig, out_dir / "reconstruction_fidelity.png", prov,
                  "Stage 4 — generated image fidelity on held-out volumes")
    figures.append({
        "path": "stages/stage4_evaluation/reconstruction_fidelity.png",
        "title": "Generated image fidelity",
        "caption": ("PSNR and SSIM between held-out volumes and their decoder reconstructions, with the "
                    "worst-SSIM case shown so the failure mode is visible rather than averaged away."),
        **meta,
    })

    # --- Survival discrimination and calibration ---
    head = CensoredSurvivalHead(latent_dim=latent_dim, num_bins=12).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    z_fit = z_tr["fused"].to(device)
    t_fit = cohort.event_time[tr].to(device)
    e_fit = cohort.event_observed[tr].to(device)
    bins_fit = t_fit.clamp(0, 11.99).long()
    for _ in range(max(120, epochs * 8)):
        opt.zero_grad()
        loss = head.negative_log_likelihood(z_fit, time_bins=bins_fit, events=e_fit.long())
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = head(z_fused_te)
    risk = pred["risk_score"].cpu()
    surv = pred["survival"].cpu()
    t_te = cohort.event_time[te]
    e_te = cohort.event_observed[te]

    c_idx = concordance_index(risk, t_te, e_te)
    horizons = [2, 5, 8, 11]
    briers = {f"t={h + 1}": brier_score(surv, t_te, e_te, h) for h in horizons}
    k_cal = 5
    usable = ((t_te <= k_cal + 1) & (e_te > 0.5)) | (t_te > k_cal + 1)
    cal_pred = 1.0 - surv[usable, k_cal]
    cal_obs = ((t_te[usable] <= k_cal + 1) & (e_te[usable] > 0.5)).float()
    mp, orate, counts = calibration_curve(cal_pred, cal_obs, n_bins=8)
    ece = expected_calibration_error(cal_pred, cal_obs, n_bins=8)

    fig = new_figure(10.6, 3.6)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1])
    ax = fig.add_subplot(gs[0, 0])
    med_risk = float(risk.median())
    for label, mask, colour in (("high risk", risk >= med_risk, PALETTE["warn"]),
                                ("low risk", risk < med_risk, PALETTE["accent"])):
        if int(mask.sum()) == 0:
            continue
        ax.step(range(1, surv.shape[1] + 1), surv[mask].mean(0).numpy(), where="post",
                color=colour, linewidth=2.0, label=f"{label} (n={int(mask.sum())})")
    style_axes(ax, "Follow-up bin", "S(t | z)", f"Risk stratification — C-index {c_idx:.3f}")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, frameon=False)

    ax = fig.add_subplot(gs[0, 1])
    ks = list(briers)
    vals = [briers[k] for k in ks]
    ax.bar(range(len(ks)), vals, color=PALETTE["ehr_txt"], alpha=0.85, width=0.6)
    ax.axhline(0.25, color=PALETTE["muted"], linewidth=1.1, linestyle=":", label="uninformative (0.25)")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks, fontsize=7.5)
    style_axes(ax, "Horizon", "Brier score (lower is better)", "Calibration error by horizon")
    ax.legend(fontsize=7, frameon=False)

    ax = fig.add_subplot(gs[0, 2])
    ax.plot([0, 1], [0, 1], color=PALETTE["muted"], linestyle="--", linewidth=1.1, label="perfect")
    ax.plot(mp, orate, color=PALETTE["accent"], marker="o", markersize=4, linewidth=1.8,
            label=f"observed (ECE {ece:.3f})")
    style_axes(ax, "Predicted event probability", "Observed rate", f"Reliability at t={k_cal + 1}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False)
    meta = finish(fig, out_dir / "survival_performance.png", prov,
                  "Stage 4 — survival discrimination and calibration")
    figures.append({
        "path": "stages/stage4_evaluation/survival_performance.png",
        "title": "Survival discrimination and calibration",
        "caption": ("Held-out C-index with mean survival curves above and below the median predicted "
                    "risk, Brier score at four horizons against the uninformative 0.25 line, and a "
                    "reliability curve with its expected calibration error."),
        **meta,
    })

    def probe_dict(p: Any) -> dict[str, Any]:
        return {"r2": round(p.r2, 6), "mae": round(p.mae, 6), "rmse": round(p.rmse, 6),
                "auroc": None if p.auroc is None else round(p.auroc, 6),
                "n_train": p.n_train, "n_test": p.n_test}

    metrics = {
        "stage_id": "stage4_evaluation",
        "provenance": prov.as_dict(),
        "split": {"n_train": int(tr.numel()), "n_test": int(te.numel()),
                  "note": "probes are fitted on train latents only and scored on held-out subjects"},
        "target_variables": TARGET_VARIABLES,
        "crossmodal_r2": {m: {v: probe_dict(matrix[m][v]) for v in variables} for m in mods},
        "raw_input_ceiling_r2": {
            m: {v: round(raw_matrix[m][v].r2, 6) for v in variables} for m in sorted(raw_matrix)
        },
        # Each trunk against its OWN raw-input ceiling: < 1 means the trunk discarded signal
        # its inputs demonstrably contain. The fused latent is excluded because combining
        # modalities can legitimately exceed any single-modality ceiling.
        "signal_captured_fraction": {
            m: {
                v: (
                    None
                    if raw_matrix[m][v].r2 <= 0.05
                    else round(max(matrix[m][v].r2, 0.0) / raw_matrix[m][v].r2, 4)
                )
                for v in variables
            }
            for m in sorted(raw_matrix)
        },
        "best_single_modality_ceiling_r2": {v: round(ceiling[v], 6) for v in variables},
        "per_cohort_r2": {
            cohort_names[i]: {variables[j]: (None if np.isnan(per_cohort[i, j]) else round(float(per_cohort[i, j]), 6))
                              for j in range(len(variables))}
            for i in range(len(cohort_names))
        },
        "cohort_test_counts": cohort_counts,
        "image_reconstruction": {
            "psnr_db_median": round(float(np.median(finite_psnr)), 4),
            "psnr_db_p05": round(float(np.percentile(finite_psnr, 5)), 4),
            "ssim_median": round(float(np.median(ssims)), 6),
            "ssim_p05": round(float(np.percentile(ssims, 5)), 6),
            "n_volumes": len(ssims),
        },
        "survival": {
            "c_index": round(c_idx, 6),
            "brier": {k: (None if math.isnan(v) else round(v, 6)) for k, v in briers.items()},
            "expected_calibration_error": round(ece, 6),
            "n_events": int(e_te.sum()),
            "n_censored": int((1 - e_te).sum()),
        },
    }
    return {"metrics": metrics, "figures": figures}


# ---------------------------------------------------------------------------
# Stage 5: clinical and structural benchmarks
# ---------------------------------------------------------------------------

def _chart(chart_id: str, kind: str, title: str, caption: str, **payload: Any) -> dict[str, Any]:
    """A chart the page renders from data.

    Emitted instead of a PNG so the figure stays queryable: the viewer can hover a
    value, read it off a table, and re-theme it, none of which survives a raster.
    """
    return {"id": chart_id, "kind": kind, "title": title, "caption": caption, **payload}


def _reinitialized(module: Any, seed: int) -> tuple[Any, dict[str, int]]:
    """An architecturally identical copy of `module` with freshly initialised weights.

    Deep-copied rather than reconstructed so the random control cannot accidentally
    differ in width, depth or head count from the trained model it is compared
    against -- if it did, the control would be measuring architecture, not training.

    `reset_parameters()` covers standard layers; bare `nn.Parameter`s (positional and
    class embeddings) have no such hook and are redrawn transformer-style. Counts are
    returned so a low-coverage reinit cannot pass unnoticed.
    """
    clone = copy.deepcopy(module)
    torch.manual_seed(seed)
    covered: set[int] = set()
    for m in clone.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
            covered.update(id(q) for q in m.parameters(recurse=False))
    stats = {"reset_parameters": 0, "redrawn": 0}
    with torch.no_grad():
        for q in clone.parameters():
            if id(q) in covered:
                stats["reset_parameters"] += 1
            else:
                q.normal_(0.0, 0.02)
                stats["redrawn"] += 1
    clone.eval()
    return clone, stats


def build_stage5(
    out_dir: Path, prov: Provenance, device: torch.device,
    cohort: SyntheticCohort, encoders: dict[str, Any], fusion: Any,
    space: SharedLatentSpace, latent_dim: int,
) -> dict[str, Any]:
    """
    Run the benchmark suite over the fused latent.

    The cohort's generative factors are known, so each number here has a correct
    answer: sex and age were planted into the imaging signal and should be
    recoverable, site was planted as a per-cohort shift and should be visible to the
    adversarial probe, and the world model is scored against persistence rather than
    against zero.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = torch.arange(cohort.n)

    with torch.no_grad():
        per_mod = _encode_all(encoders, cohort, idx, device)
        z = F.normalize(fusion({k: v.to(device) for k, v in per_mod.items()}), p=2, dim=-1).cpu()

    sex = cohort.factors["sex_male"]
    # chrono_age is a standardized factor; present it on a human scale so MAE reads in years.
    age_years = cohort.factors["chrono_age"] * 12.0 + 62.0
    sites = [f"{c}" for c in cohort.cohort_of]

    results: list[BenchmarkResult] = []
    results.append(sex_probe(z, sex))
    results.append(site_probe(z, sites))
    results.append(brain_age_probe(z, age_years))
    loco = leave_one_cohort_out(z, age_years, cohort.cohort_of, task="regression")
    results.extend(loco)

    # --- controls ---------------------------------------------------------------
    # Two comparisons that can invalidate everything above, both on this same split.
    # They are run here rather than offered as an option because a control nobody
    # runs is not a control.
    untrained = {k: _reinitialized(m, prov.seed + 1)[0] for k, m in encoders.items()}
    fusion_untrained, fuse_stats = _reinitialized(fusion, prov.seed + 1)
    with torch.no_grad():
        per_mod_rand = _encode_all(untrained, cohort, idx, device)
        z_rand = F.normalize(
            fusion_untrained({k: v.to(device) for k, v in per_mod_rand.items()}), p=2, dim=-1
        ).cpu()
    print(f"  [CONTROL] untrained stack rebuilt (fusion: {fuse_stats})")

    results.append(random_encoder_control(z, z_rand, age_years, name="random_encoder_age"))
    results.append(random_encoder_control(z, z_rand, sex, name="random_encoder_sex"))
    # Ablated on `inflammation`, chosen from how the cohort is CONSTRUCTED rather than
    # from which target fusion happens to win on:
    #   * age and sex are written into the imaging basis alone,
    #   * severity is written into the imaging basis AND the ventricle geometry,
    # so on all three imaging necessarily dominates and fusion can at best tie -- the
    # control would read red for a structural reason rather than a real one, and a
    # permanently red control gets ignored.
    #   * `inflammation` is an independent factor (`inflammation = rnd(n)`) written
    #     into `ehr_tab` (weight 0.8) and `ehr_txt` (0.2) and into NO imaging channel.
    # It is the one planted factor that cannot be read off a single modality, which is
    # exactly what a fusion block has to be good for.
    # Per-modality latents are L2-normalised to match `z`, which is. Comparing a
    # normalised fused latent against un-normalised unimodal ones would charge
    # fusion for the normalisation rather than for the fusion.
    per_mod_n = {k: F.normalize(v.cpu(), p=2, dim=-1) for k, v in per_mod.items()}
    results.append(unimodal_ablation(z, per_mod_n, cohort.factors["inflammation"],
                                     name="unimodal_ablation_inflammation"))

    # --- world-model invariants ------------------------------------------------
    def rollout(zz: torch.Tensor, months: float) -> torch.Tensor:
        with torch.no_grad():
            return space.rollout_trajectory(zz.to(device), horizon_months=months).cpu()

    identity = identity_at_zero(rollout, z[:128])
    additivity = multistep_additivity(rollout, z[:128])
    reversal = time_reversal_consistency(rollout, z[:128])
    results.extend([identity, additivity, reversal])

    # Persistence: roll a held-out context forward and compare against not moving.
    ctx = z[: cohort.n // 2]
    truth = rollout(ctx, 12.0)
    noisy_ctx = F.normalize(ctx + torch.randn_like(ctx) * 0.05, p=2, dim=-1)
    results.append(persistence_skill(rollout(noisy_ctx, 12.0), truth, noisy_ctx))

    # --- survival through the real bridge --------------------------------------
    # Deliberately routed through build_survival_labels rather than using the
    # cohort's raw arrays: this is the path real cohorts take, and it is the path
    # that used to default every subject to censored.
    censoring = [
        {"deceased": bool(e), "death_days_from_t0": float(t) * 30.0,
         "censor_days_from_t0": float(t) * 30.0}
        for e, t in zip(cohort.event_observed.tolist(), cohort.event_time.tolist(), strict=True)
    ]
    labels = build_survival_labels(censoring, horizon_days=list(DEFAULT_HORIZON_DAYS))
    risk = -(z @ z.mean(dim=0))
    c_index = concordance_index(risk, labels.time_bins.float(), labels.events)
    results.append(BenchmarkResult(
        "survival_c_index", c_index, "C-index", baseline=0.5, baseline_label="chance",
        higher_is_better=True, n=int(labels.time_bins.numel()),
        interpretation=("ranks risk better than chance" if c_index > 0.5
                        else "no better than chance at ranking risk"),
        detail=labels.summary(),
    ))

    # --- chart payloads --------------------------------------------------------
    diagnostics = [r for r in results if r.name in
                   {"sex_auroc", "site_accuracy", "brain_age_mae", "survival_c_index"}]
    invariants = [r for r in results if r.name in
                  {"identity_at_zero", "multistep_additivity", "time_reversal_error",
                   "persistence_skill"}]
    controls = [r for r in results
                if r.name.startswith(("random_encoder_", "unimodal_ablation_"))]

    charts = [
        _chart(
            "diagnostics", "verdict_bars",
            "Cheap diagnostics",
            "Each bar is scored against its own baseline, not against zero. For the "
            "site probe a HIGH bar is the bad outcome: it means the latent encodes "
            "scanner rather than anatomy.",
            series=[r.to_dict() for r in diagnostics],
        ),
        _chart(
            "loco", "grouped_bars",
            "Leave-one-cohort-out brain age",
            "Trained on every cohort but one, tested zero-shot on the held-out cohort. "
            "Site effects are left in, which is the only version worth believing.",
            groups=[{"label": r.detail["held_out"], "value": r.value,
                     "baseline": r.baseline, "n": r.n} for r in loco],
            value_label="MAE (years)", baseline_label="predict train mean",
            lower_is_better=True,
        ),
        _chart(
            "controls", "verdict_bars",
            "Controls",
            "The two comparisons that can invalidate everything above, both on this "
            "same split. A trained encoder must beat its own untrained weights, and a "
            "fused latent must beat its own best single modality -- otherwise the "
            "probe, not the representation, is doing the work.",
            series=[r.to_dict() for r in controls],
        ),
        _chart(
            "invariants", "verdict_bars",
            "World-model invariants",
            "Identity, composability and reversibility of the latent dynamics. "
            "A zero identity residual is only meaningful alongside real movement at a "
            "non-zero horizon, which is reported with it.",
            series=[r.to_dict() for r in invariants],
        ),
        _chart(
            "survival_horizons", "step_line",
            "Survival label coverage by horizon",
            "How many subjects remain at risk and how many events have occurred at each "
            "clinical horizon, straight out of the survival bridge.",
            x=[f"{int(h)}d" for h in labels.horizon_days],
            at_risk=[int((labels.time_bins >= i).sum()) for i in range(labels.num_bins)],
            events=[int(((labels.time_bins == i) & (labels.events == 1)).sum())
                    for i in range(labels.num_bins)],
        ),
    ]

    metrics = {
        "provenance": prov.as_dict(),
        "benchmarks": [r.to_dict() for r in results],
        "survival": labels.summary(),
        "cohort": {"n_subjects": cohort.n, "cohorts": sorted(set(cohort.cohort_of))},
        "charts": charts,
    }
    (out_dir / "benchmarks.json").write_text(
        json.dumps({"charts": charts}, indent=2) + "\n", encoding="utf-8"
    )
    return {"metrics": metrics, "figures": [], "charts": charts}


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
    "stage5_benchmarks": (
        "Stage 5 — Clinical and structural benchmarks",
        "Diagnostics that decide whether the rest is worth reading: whether the latent carries basic anatomy (sex), whether it carries scanner instead (the adversarial site probe), whether it generalises across cohorts, and whether the world model's dynamics are composable rather than an identity map.",
    ),
    "stage4_evaluation": (
        "Stage 4 — Held-out clinical readout",
        "What the frozen representations are worth on subjects the model never saw: which clinical variables each modality can predict, how faithful generated images are, how well risk discriminates and whether it is calibrated, broken down by cohort.",
    ),
}


def headline_for(stage_id: str, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    if metrics.get("source") == "tier3_real" and stage_id == "stage1_jepa":
        head: list[dict[str, Any]] = []
        for mod, entry in sorted(metrics["per_modality"].items()):
            if entry.get("available") and entry.get("r2_vs_ema_target") is not None:
                head.append({"label": f"{mod} R2 vs EMA target", "value": entry["r2_vs_ema_target"]})
        scored = [e for e in metrics["per_modality"].values() if e.get("available")]
        head.append({"label": "trunks scored on real data", "value": len(scored)})
        return head[:4]
    if metrics.get("source") == "tier3_real" and stage_id == "stage2_fusion":
        head = [
            {"label": "modalities", "value": len(metrics["modalities"])},
            {"label": "latent dim", "value": metrics["latent_dim"]},
        ]
        rollout = metrics.get("rollout", {})
        if rollout.get("available"):
            head.append({
                "label": "identity at dt=0",
                "value": rollout["identity_at_zero"].get("value"),
            })
        if metrics["checkpoint"].get("final_loss") is not None:
            head.append({"label": "stage-2 final loss", "value": metrics["checkpoint"]["final_loss"]})
        return head[:4]
    if metrics.get("source") == "tier3_real" and stage_id == "stage3_decoders":
        recon = metrics.get("reconstruction", {})
        if not recon.get("available"):
            return [{"label": "reconstruction", "value": None}]
        return [
            {"label": "voxel MSE (mean)", "value": recon["voxel_mse_mean"]},
            {"label": "voxel MSE (median)", "value": recon["voxel_mse_median"]},
            {"label": "real volumes", "value": recon["n_volumes"]},
        ]
    if stage_id == "stage4_evaluation" and metrics.get("source") == "tier3_real":
        # The real cohort scores whatever its ETL recorded, so there is no fixed set of
        # readouts to name here the way the simulated cohort has.
        probes = metrics.get("probes", {}).get(metrics.get("probe_space"), {})
        scored = {k: v for k, v in probes.items() if v.get("available")}
        head = [
            {"label": "held-out subjects", "value": metrics["availability"]["n_test"]},
            {"label": "readouts scored", "value": len(scored)},
        ]
        if scored:
            best = max(scored.items(), key=lambda kv: kv[1]["r2"])
            head.append({"label": f"best readout R2 ({best[0]})", "value": best[1]["r2"]})
        head.append({"label": "unavailable", "value": len(metrics.get("unavailable", {}))})
        return head
    if stage_id == "stage5_benchmarks":
        by_name = {b["name"]: b for b in metrics["benchmarks"]}
        picks = ("sex_auroc", "site_accuracy", "brain_age_mae")
        return [
            {"label": by_name[k]["name"].replace("_", " "), "value": by_name[k]["value"]}
            for k in picks if k in by_name and by_name[k]["value"] is not None
        ]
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
    if stage_id == "stage3_decoders":
        return [
            {"label": "ELBO", "value": metrics["elbo_loss"]},
            {"label": "age+0 voxel MSE", "value": metrics["age_identity"]["voxel_mse"]},
            {"label": "recon MSE", "value": metrics["reconstruction_mse"]},
        ]
    best_var = max(metrics["crossmodal_r2"]["fused"].items(), key=lambda kv: kv[1]["r2"])
    return [
        {"label": "C-index", "value": metrics["survival"]["c_index"]},
        {"label": "SSIM (median)", "value": metrics["image_reconstruction"]["ssim_median"]},
        {"label": f"best readout R² ({best_var[0]})", "value": best_var[1]["r2"]},
        {"label": "held-out subjects", "value": metrics["split"]["n_test"]},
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
        "charts": built.get("charts", []),
    }


# ---------------------------------------------------------------------------
# Cohort composition
# ---------------------------------------------------------------------------

def _tabular_inventory() -> dict[str, Any]:
    """
    What the tabular (`ehr_tab`) feature set actually contains, read out of the ETL.

    Parsed from the cohort preprocessors rather than written by hand, so the page
    cannot drift from the code. The two cohorts build their feature sets in
    different ways and that difference matters when reading any ehr_tab result:

      eicu      a fixed, curated spec - named vitals and labs with explicit
                physiological plausibility ranges, the same columns for every
                subject and every run.
      mimic_iv  resolved from the data: the most frequently charted itemids are
                selected per build and written to `ehr_tab_feature_spec.json`,
                so the column set depends on the extract.
    """
    import ast

    out: dict[str, Any] = {}
    for cohort in ("eicu", "mimic_iv"):
        src_path = REPO_ROOT / "datasets" / cohort / "2_preprocess.py"
        if not src_path.is_file():
            continue
        groups: dict[str, Any] = {}
        try:
            tree = ast.parse(src_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if not isinstance(target, ast.Name) or not target.id.isupper():
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if not isinstance(value, (tuple, list)) or len(value) < 3:
                continue
            # Tuples carry (name, source_column, lo, hi); plain strings are names.
            names = [v[0] if isinstance(v, (tuple, list)) and v else v for v in value]
            names = [str(n) for n in names if isinstance(n, (str, int, float))]
            if not names:
                continue
            groups[target.id] = {"count": len(names), "examples": names[:8]}

        spec_path = REPO_ROOT / "datasets" / cohort / "2_preprocessed" / "ehr_tab_feature_spec.json"
        resolved = None
        if spec_path.is_file():
            try:
                resolved = int(json.loads(spec_path.read_text(encoding="utf-8")).get("num_features", 0))
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                resolved = None

        out[cohort] = {
            "selection": "curated" if cohort == "eicu" else "data-resolved",
            "groups": groups,
            "declared_total": sum(g["count"] for g in groups.values()),
            "resolved_features": resolved,
        }
    return out


def build_split_provenance(cohorts: dict[str, int], seed: int) -> dict[str, Any]:
    """Which split each detected Tier-3 cohort is partitioned by.

    The comparability claim lives or dies on this: a number computed on a locally
    derived split cannot be set beside a published baseline, however well it scores.
    Reporting it next to the numbers keeps the claim checkable instead of implied.
    """
    from mulbio.data.official_splits import has_official_split, official_split_source

    per_cohort: dict[str, Any] = {}
    for cohort in sorted(cohorts):
        entry: dict[str, Any] = {
            "publishes_a_split": has_official_split(cohort),
            "published_source": official_split_source(cohort),
            "split_source": None,
            "comparable": False,
            "note": "",
        }
        split_file = REPO_ROOT / "datasets" / cohort / "3_tensor" / f"splits_seed{seed}.json"
        if not split_file.is_file():
            entry["note"] = "no split file yet; written on the first training run"
        else:
            try:
                raw = json.loads(split_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                entry["note"] = f"split file unreadable ({type(exc).__name__})"
            else:
                source = str(raw.get("split_source", "hash"))
                prov = raw.get("split_provenance", {}) or {}
                entry["split_source"] = source
                entry["counts"] = raw.get("counts", {})
                entry["comparable"] = source != "hash"
                if entry["comparable"]:
                    entry["published_subjects"] = prov.get("external_subjects")
                    entry["local_subjects"] = prov.get("local_subjects")
                    entry["note"] = (
                        f"{prov.get('external_subjects', '?')} subject(s) placed by the "
                        f"published split; {prov.get('local_subjects', '?')} assigned locally"
                    )
                elif entry["publishes_a_split"]:
                    entry["note"] = (
                        "this cohort publishes a split but the local one is in use; "
                        "results are NOT comparable to published baselines"
                    )
                else:
                    entry["note"] = "cohort publishes no split; a local split is the only option"
        per_cohort[cohort] = entry

    comparable = sorted(c for c, e in per_cohort.items() if e["comparable"])
    return {
        "seed": seed,
        "cohorts": per_cohort,
        "any_comparable": bool(comparable),
        "comparable_cohorts": comparable,
    }


def build_cohort_composition(cohort: SyntheticCohort, prov: Provenance) -> dict[str, Any]:
    """
    Who is in each split, broken down by dataset and modality.

    Reported per split rather than as a cohort total because that is the number
    a reader needs to judge a held-out result: a test AUROC computed on 40
    subjects from one site is a different claim from one computed on 400 across
    four, and a single total hides both.
    """
    splits: dict[str, torch.Tensor] = {"train": cohort.train_idx, "test": cohort.test_idx}

    modality_presence = {
        "im": cohort.volumes.shape[0] > 0,
        "gen": cohort.gen_dos.shape[0] > 0,
        "ehr_tab": "ehr_tab" in cohort.ehr,
        "ehr_txt": "ehr_txt" in cohort.ehr,
    }

    per_split: dict[str, Any] = {}
    for name, idx in splits.items():
        ids = [cohort.cohort_of[int(i)] for i in idx]
        by_dataset: dict[str, int] = {}
        for d in ids:
            by_dataset[d] = by_dataset.get(d, 0) + 1
        events = int(cohort.event_observed[idx].sum())
        per_split[name] = {
            "n_subjects": int(idx.numel()),
            "by_dataset": dict(sorted(by_dataset.items())),
            # Every synthetic subject carries every modality; a real cohort will not,
            # which is why this is counted per split rather than assumed.
            "by_modality": {m: int(idx.numel()) for m, present in modality_presence.items() if present},
            "events_observed": events,
            "censored": int(idx.numel()) - events,
        }

    total = sum(s["n_subjects"] for s in per_split.values())
    return {
        "source": prov.source,
        "split_provenance": build_split_provenance(prov.tier3_cohorts, prov.seed),
        "n_subjects_total": total,
        "split_ratios": {k: round(v["n_subjects"] / total, 4) for k, v in per_split.items()} if total else {},
        "splits": per_split,
        "datasets": sorted({c for c in cohort.cohort_of}),
        "modalities": [m for m, present in modality_presence.items() if present],
        "split_unit": "subject",
        "split_note": (
            "Splits are assigned per subject, never per scan or per visit, so no subject "
            "contributes rows to more than one split."
        ),
        "tabular": _tabular_inventory(),
    }


# ---------------------------------------------------------------------------
# Multi-model index
# ---------------------------------------------------------------------------
MODELS_INDEX_NAME = "models.json"
MODELS_DIR_NAME = "models"
MODELS_SCHEMA_VERSION = 1

_SLUG_OK = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def validate_model_id(model_id: str) -> str:
    """A model id becomes a directory name and a URL segment, so keep it boring."""
    slug = model_id.strip().lower()
    if not _SLUG_OK.match(slug):
        raise ValueError(
            f"--model-id {model_id!r} is not usable as a directory and URL segment. "
            "Use lowercase letters, digits, dot, underscore or hyphen; 1-64 characters; "
            "starting with a letter or digit (e.g. 'baseline', 'clinicalbert-trunk')."
        )
    return slug


def _compare_rows(stages: list[dict[str, Any]], out_root: Path) -> list[dict[str, Any]]:
    """
    A compact copy of the benchmark numbers, for the compare view.

    Denormalised into the index on purpose: comparing N models otherwise means N
    manifest fetches before anything can be drawn, and these are a few dozen numbers.
    """
    for stage in stages:
        if stage.get("id") != "stage5_benchmarks":
            continue
        try:
            metrics = json.loads((out_root / stage["metrics_path"]).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, KeyError):
            return []
        return [
            {
                "name": b["name"],
                "value": b["value"],
                "unit": b.get("unit", ""),
                "baseline": b.get("baseline"),
                "higher_is_better": b.get("higher_is_better", True),
                "skill": b.get("skill"),
            }
            for b in metrics.get("benchmarks", [])
        ]
    return []


def update_models_index(
    data_root: Path,
    model_id: str,
    label: str,
    manifest: dict[str, Any],
    stages: list[dict[str, Any]],
    model_root: Path,
    make_default: bool = False,
) -> Path:
    """
    Upsert one model into `models.json`, preserving every other entry.

    Read-modify-write rather than overwrite: building one model must not drop the
    others, since they are built by separate invocations (often on separate machines)
    and nothing else holds the list.
    """
    index_path = data_root / MODELS_INDEX_NAME
    index: dict[str, Any] = {
        "schema_version": MODELS_SCHEMA_VERSION,
        "models": [],
        "default": model_id,
    }
    if index_path.is_file():
        try:
            existing = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("models"), list):
                index = existing
                index.setdefault("schema_version", MODELS_SCHEMA_VERSION)
        except json.JSONDecodeError:
            print(
                f"[WARN] {_shown(index_path)} is not valid JSON; rewriting it with this "
                "model only. Other models will need rebuilding to reappear.",
                file=sys.stderr,
            )

    entry = {
        "id": model_id,
        "label": label or model_id,
        "path": f"{MODELS_DIR_NAME}/{model_id}",
        "generated_at": manifest.get("generated_at"),
        "provenance": manifest.get("provenance", {}),
        "n_stages": len(stages),
        "headline": next(
            (s.get("headline", []) for s in stages if s.get("id") == "stage5_benchmarks"), []
        ),
        "benchmarks": _compare_rows(stages, model_root),
    }

    models = [m for m in index["models"] if isinstance(m, dict) and m.get("id") != model_id]
    models.append(entry)
    models.sort(key=lambda m: str(m.get("label") or m.get("id") or ""))
    index["models"] = models
    index["updated_at"] = manifest.get("generated_at")
    if make_default or index.get("default") not in {m.get("id") for m in models}:
        index["default"] = model_id

    data_root.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index_path


def read_models_index(data_root: Path) -> dict[str, Any] | None:
    path = data_root / MODELS_INDEX_NAME
    if not path.is_file():
        return None
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return index if isinstance(index, dict) and isinstance(index.get("models"), list) else None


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
        sid = stage.get("id")
        rel = stage.get("metrics_path", "")
        if not rel:
            problems.append(f"stage '{sid}' has no metrics_path")
        elif not (out_root / rel).is_file():
            problems.append(f"stage '{sid}' references missing asset: {rel}")

        for fig in stage.get("figures", []):
            rel = fig.get("path", "")
            if not rel:
                problems.append(f"stage '{sid}' has a figure with no path")
                continue
            # Every declared rendering must be on disk. The page displays the vector
            # and offers the rest as downloads, so a missing sibling is a broken
            # image or a dead download link rather than a visible build failure.
            base = Path(rel)
            for suffix in fig.get("formats") or [base.suffix.lstrip(".")]:
                sibling = base.with_suffix(f".{suffix}")
                if not (out_root / sibling).is_file():
                    problems.append(f"stage '{sid}' references missing asset: {sibling}")
    return problems


# ---------------------------------------------------------------------------

PAGES_EXTRA = '-e ".[pages]"'


def _real_stages(args: Any, device: Any) -> tuple[list[dict[str, Any]], Any]:
    """All five stages over real Tier-3 subjects encoded by the supplied checkpoints.

    Imported here rather than at module scope because these pull in the model stack, and
    `--validate-only` must keep running in the Pages deploy job, which installs no render
    stack at all.
    """
    from mulbio.eval.real_cohort import load_evaluation_cohort
    from mulbio.eval.real_data import index_tier3_subjects, load_stage2, load_trunks
    from mulbio.eval.real_stages import (
        build_real_stage1,
        build_real_stage2,
        build_real_stage3,
        build_real_stage4,
        build_real_stage5,
    )

    specs_in: dict[str, Path] = {}
    for entry in args.head_ckpts:
        if "=" not in entry:
            raise SystemExit(f"--head-ckpts entry {entry!r} is not <head>=<path>.")
        head, raw = entry.split("=", 1)
        specs_in[head.strip()] = Path(raw.strip())

    tier_root = Path(args.tier_root) if args.tier_root else (REPO_ROOT / "datasets")
    records = index_tier3_subjects(
        tier_root,
        cohorts=args.cohorts,
        max_subjects_per_cohort=int(args.max_subjects_per_cohort),
    )
    print(f"[REAL] Indexed {len(records)} Tier-3 subjects under {_shown(tier_root)}")

    encoders, specs = load_trunks(specs_in, device=device, fallback_dim=int(args.latent_dim))
    cohort = load_evaluation_cohort(
        records, encoders, specs, device=device,
        im_grid=int(args.im_grid), gen_seq_len=int(args.gen_seq_len),
        ehr_seq_len=int(args.ehr_seq_len), seed=int(args.seed), split_file=args.split_file,
    )
    print(
        f"[REAL] Encoded {cohort.n} subjects "
        f"({int(cohort.train_idx.numel())} train / {int(cohort.test_idx.numel())} held out); "
        f"targets={sorted(cohort.targets)}"
    )

    stage2: dict[str, Any] = {}
    fusion = adapters = None
    if args.fusion_ckpt is not None:
        stage2 = load_stage2(Path(args.fusion_ckpt), device=device)
        fusion, adapters = stage2["fusion"], stage2["adapters"]
        print(f"[REAL] Fusion over {stage2['modalities']} at latent_dim={stage2['latent_dim']}")

    stages = [
        build_real_stage1(
            records, encoders, specs, device=device, im_grid=int(args.im_grid),
            gen_seq_len=int(args.gen_seq_len), ehr_seq_len=int(args.ehr_seq_len),
        ),
        build_real_stage2(cohort, stage2, device=device),
        build_real_stage3(cohort, records, args.decoder_ckpt, device=device),
        build_real_stage4(cohort, fusion, adapters, device=device),
        build_real_stage5(cohort, fusion, adapters, device=device),
    ]
    return stages, cohort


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
    parser.add_argument("--cohort-size", type=int, default=480,
                        help="Simulated subjects; the held-out quarter backs every Stage 4 metric.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--validate-only", action="store_true", help="Check an existing manifest and exit.")
    parser.add_argument(
        "--head-ckpts",
        nargs="+",
        default=None,
        help=(
            "Stage-1 checkpoints as <head>=<path> (e.g. im=checkpoints/stage1_im/jepa_im.pt). "
            "Supplying these switches stages 4 and 5 onto real Tier-3 subjects encoded by "
            "these trunks, instead of a simulated cohort and a model trained in-process."
        ),
    )
    parser.add_argument(
        "--fusion-ckpt",
        type=Path,
        default=None,
        help="Stage-2 fusion_predictor.pt, used to fuse the real latents before probing.",
    )
    parser.add_argument("--cohorts", nargs="*", default=None, help="Restrict real evaluation to these cohorts.")
    parser.add_argument("--max-subjects-per-cohort", type=int, default=0, help="0 = every subject on disk.")
    parser.add_argument("--im-grid", type=int, default=64, help="Grid the real imaging volumes are resampled to.")
    parser.add_argument("--gen-seq-len", type=int, default=1024)
    parser.add_argument("--ehr-seq-len", type=int, default=64)
    parser.add_argument("--decoder-ckpt", type=Path, default=None,
                        help="Stage-3 cvae_im.pt, so stage 3 reconstructs real volumes through it.")
    parser.add_argument("--tier-root", type=Path, default=None,
                        help="Where datasets/<cohort>/3_tensor lives. Defaults to datasets/ in the repo.")
    parser.add_argument("--split-file", type=Path, default=None,
                        help="Frozen stage-1 split, so evaluation holds out the subjects training did.")
    parser.add_argument(
        "--model-id",
        help=(
            "Publish under web/data/models/<id>/ and register it in models.json, so the "
            "page shows a tab per model. Omit to write the single-model layout as before."
        ),
    )
    parser.add_argument(
        "--model-label",
        help="Human-readable name for the tab. Defaults to --model-id.",
    )
    parser.add_argument(
        "--make-default",
        action="store_true",
        help="Open the page on this model when no other selection is remembered.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON file setting any of the arguments above. Explicit flags win over it.",
    )
    try:
        argv = apply_stage_config(parser, list(sys.argv[1:] if argv is None else argv), stage="4/5")
    except StageConfigError as exc:
        raise SystemExit(str(exc)) from None
    args = parser.parse_args(argv)

    data_root = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    model_id = None
    if args.model_id:
        try:
            model_id = validate_model_id(args.model_id)
        except ValueError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        if model_id != args.model_id:
            # It becomes a directory name, a URL segment and the remembered tab key,
            # so say so rather than letting the typed name and the published one differ.
            print(
                f"[BUILD] --model-id {args.model_id!r} normalised to {model_id!r} "
                "(lowercase); that is the id used in the URL and in models.json."
            )
    # Single-model mode keeps writing straight into web/data/, so an existing
    # deployment and the Pages gate are unaffected until a --model-id is used.
    out_root = data_root / MODELS_DIR_NAME / model_id if model_id else data_root

    # Once models.json exists the page reads models/<id>/manifest.json and IGNORES
    # the root manifest, so building without --model-id writes a file nothing will
    # ever display. That is a silent no-op: the build succeeds, the gate passes, the
    # site does not change, and the root manifest looks freshly updated while the
    # page is still showing whatever the per-model builds last produced.
    if not model_id and not args.validate_only:
        existing = read_models_index(data_root)
        registered = [str(m.get("id")) for m in (existing or {}).get("models", [])]
        if registered:
            listed = "\n".join(
                f"    python3 scripts/build_pages_assets.py --model-id {mid}" for mid in registered
            )
            print(
                f"[ERROR] {_shown(data_root / MODELS_INDEX_NAME)} registers "
                f"{len(registered)} model(s): {', '.join(registered)}.\n"
                "        While it exists the page reads models/<id>/manifest.json and ignores\n"
                "        the root manifest, so this build would not change anything on the site.\n"
                "        Rebuild the model(s) instead:\n"
                f"{listed}\n"
                "        (add the original --model-label and any training flags), or delete\n"
                f"        {_shown(data_root / MODELS_INDEX_NAME)} to return to single-model mode.",
                file=sys.stderr,
            )
            return 2

    if args.validate_only:
        problems = []
        index = read_models_index(data_root)
        roots: list[tuple[str, Path]] = []
        if (data_root / "manifest.json").is_file():
            roots.append(("<root>", data_root))
        for entry in (index or {}).get("models", []):
            rel = entry.get("path")
            if rel:
                roots.append((str(entry.get("id") or rel), data_root / rel))
        if not roots:
            roots = [("<root>", out_root)]
        for name, root in roots:
            problems += [f"[{name}] {p}" for p in validate_manifest(root)]
        if index is not None:
            known = {m.get("id") for m in index.get("models", [])}
            if index.get("default") not in known:
                problems.append(
                    f"models.json default {index.get('default')!r} is not one of {sorted(known)}"
                )

            # Not a failure: comparing models built at different times is a real use
            # case. But a model left behind after the others were rebuilt looks
            # identical to one that is up to date, so say which commit each came from.
            by_commit: dict[str, list[str]] = {}
            for entry in index.get("models", []):
                commit = str((entry.get("provenance") or {}).get("git_commit") or "unknown")
                by_commit.setdefault(commit, []).append(str(entry.get("id")))
            if len(by_commit) > 1:
                detail = "; ".join(
                    f"{commit}: {', '.join(sorted(ids))}" for commit, ids in sorted(by_commit.items())
                )
                print(
                    f"[NOTE] models were built from {len(by_commit)} different commits "
                    f"({detail}). Rebuild any that should match the others.",
                    file=sys.stderr,
                )
        for p in problems:
            print(f"[INVALID] {p}", file=sys.stderr)
        print("[VALID] manifest and assets agree." if not problems else f"[INVALID] {len(problems)} problem(s).")
        return 1 if problems else 0

    if _RENDER_IMPORT_ERROR is not None:
        print(
            f"[ERROR] Rendering needs the full model and plotting stack: {_RENDER_IMPORT_ERROR}\n"
            f"{install_hint(PAGES_EXTRA)}",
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

    # The simulated cohort backs stages 1-5 only when no checkpoints were supplied;
    # building it in the real path would cost a full simulation nothing then reads.
    cohort = None
    if not args.head_ckpts:
        cohort = build_synthetic_cohort(args.cohort_size, device, seed=args.seed)
        print(f"[BUILD] Synthetic cohort: {cohort.n} subjects across {len(set(cohort.cohort_of))} cohorts "
              f"({int(cohort.train_idx.numel())} train / {int(cohort.test_idx.numel())} held out)")

    if not args.head_ckpts:
        s1 = build_stage1(out_root / "stages" / "stage1_jepa", prov, device, args.epochs,
                          args.latent_dim, args.batch_size, cohort=cohort)
        s2 = build_stage2(out_root / "stages" / "stage2_fusion", prov, device, args.epochs, s1["pooled"], args.latent_dim)
        s3 = build_stage3(out_root / "stages" / "stage3_decoders", prov, device, args.epochs,
                          s2["space"], s2["z_ref"], args.latent_dim, args.batch_size, cohort=cohort)
    if args.head_ckpts:
        (s1, s2, s3, s4, s5), real_cohort = _real_stages(args, device)
        source = "tier3_real"
        prov.source = source
    else:
        s4 = build_stage4(out_root / "stages" / "stage4_evaluation", prov, device, args.epochs,
                          cohort, s1["encoders"], s2["fusion"], s2["space"], s3["cvae"], args.latent_dim)

        s5 = build_stage5(out_root / "stages" / "stage5_benchmarks", prov, device,
                          cohort, s1["encoders"], s2["fusion"], s2["space"], args.latent_dim)

    stages = [
        write_stage(out_root, "stage1_jepa", s1),
        write_stage(out_root, "stage2_fusion", s2),
        write_stage(out_root, "stage3_decoders", s3),
        write_stage(out_root, "stage4_evaluation", s4),
        write_stage(out_root, "stage5_benchmarks", s5),
    ]

    if args.head_ckpts:
        # The simulated cohort's composition would describe a population this page is
        # not reporting on, so the real cohort's own provenance is published instead.
        composition = {
            "source": "tier3_real",
            "availability": real_cohort.availability(),
            "provenance": real_cohort.provenance,
        }
    else:
        composition = build_cohort_composition(cohort, prov)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "cohort_composition": composition,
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

    if model_id:
        index_path = update_models_index(
            data_root, model_id, args.model_label or model_id,
            manifest, stages, out_root, make_default=args.make_default,
        )
        index = read_models_index(data_root) or {}
        names = ", ".join(str(m.get("id")) for m in index.get("models", []))
        print(f"[BUILD] Registered '{model_id}' in {_shown(index_path)} (models: {names})")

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
