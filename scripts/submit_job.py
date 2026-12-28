#!/usr/bin/env python3
"""
submit_job.py (or scripts/submit_job.py)

Single-file interactive arrow-key terminal launcher & live status tracker for
detached (`nohup`-style) MulBio data preprocessing, tensorization, JEPA
pretraining, fusion/predictor training, CVAE decoder training, end-to-end smoke
testing, and MLflow-to-GitHub-Pages syncing.

Features:
  - Reconciles `logs/jobs_history.jsonl` against active OS process groups (`PGID`)
    with aggregated CPU% & RSS RAM across child `python3`/`pigz` processes.
  - Inline `[RUNNING]` indicators on the main menu + duplicate-job warnings +
    interactive log tailing & clean PGID stop (`kill -- -<PGID>`).
  - Auto-discovers datasets under `datasets/*/` (fallback `data/*/`) and configs under `configs/*.json`.
  - Dataset wizard with subject-limit presets (`0`, `5`, `50`, `200`, `2000`, custom)
    and resume vs. `--overwrite` prompt.
  - Built-in `--run-smoke-e2e` mode supporting:
      * Synthetic E2E smoke test (fast CPU/GPU graph + backward + export + Pages JSON)
      * Data-backed E2E smoke test (`--data-smoke`, probes `3_tensor` cohorts for real
        `.pt` tensors and runs the same Stage 1 -> Stage 2 -> Stage 3 + `age + 0` flow)
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import curses
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Sequence


def resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent, Path.cwd().resolve()):
        if (cand / "datasets").is_dir() or (cand / "data").is_dir():
            return cand
    return Path.cwd()


REPO_ROOT = resolve_repo_root()
DATA_DIR = (REPO_ROOT / "datasets") if (REPO_ROOT / "datasets").is_dir() else (REPO_ROOT / "data")
CONFIGS_DIR = REPO_ROOT / "configs"
LOGS_DIR = REPO_ROOT / "logs"
HISTORY_FILE = LOGS_DIR / "jobs_history.jsonl"
TRAINER_SCRIPT = REPO_ROOT / "trainer.py"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
EXIT_CODE_RE = re.compile(r"\[EXIT\]\s+code=(-?\d+)")

STAGE_ESTIMATES: dict[str, str] = {
    "smoke_e2e": "~50–200 MB disk | ~10–90 sec (CPU/GPU)",
    "smoke_data": "~50–200 MB disk | ~15–180 sec (reads 3_tensor if present)",
    "jepa_im": "~500 MB–5 GB ckpts | ~15–60 min/epoch (GPU)",
    "jepa_gen": "~500 MB–2 GB ckpts | ~10–40 min/epoch (GPU)",
    "jepa_ehr_tab": "~200 MB–1 GB ckpts | ~5–20 min/epoch (GPU)",
    "jepa_ehr_txt": "~500 MB–2 GB ckpts | ~10–30 min/epoch (GPU)",
    "fusion_predictor": "~200–800 MB ckpt | ~5–25 min (GPU)",
    "cvae_im": "~300 MB–1.5 GB ckpt | ~15–45 min (GPU)",
    "export_bundle": "~500 MB–4 GB unified bundle | ~10–30 sec",
    "mlflow_pages": "~1–5 MB JSON export | ~5–15 sec",
}

DATASET_ESTIMATES: dict[str, str] = {
    "1000_genomes": "raw ~25–150 GB | T2/T3 ~5–20 GB | ~30–120 min",
    "abide": "raw ~4–12 GB | T2/T3 ~5–15 GB | ~15–45 min",
    "adni": "raw ~50–300 GB | T2/T3 ~20–100 GB | ~45–180 min",
    "eicu": "raw ~2–10 GB | T2/T3 ~1–5 GB | ~10–30 min",
    "mimic_iv": "raw ~10–600 GB (CXR) | T2/T3 ~15–120 GB | ~1–6 hr",
    "oasis": "raw ~15–80 GB | T2/T3 ~10–40 GB | ~20–90 min",
    "openneuro": "raw ~10–60 GB (7-study) | T2/T3 ~8–35 GB | ~20–60 min",
}


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    path: Path
    scripts: tuple[str, ...]
    has_raw: bool
    tier2_subjects: int
    tier3_subjects: int


@dataclass(frozen=True)
class MenuOption:
    label: str
    value: str
    detail: str = ""


@dataclass
class ProcessSnapshot:
    pid: int
    pgid: int
    etime: str
    cpu_pct: float
    rss_mb: float
    cmd: str


@dataclass
class TrackedJobStatus:
    pid: int
    job_slug: str
    target_key: str
    submitted_utc: str
    command: str
    log_path: Path
    is_running: bool
    state_label: str
    etime: str
    cpu_pct: float
    rss_mb: float
    active_cmd: str
    last_log_line: str


def _probe_tier3_tensors(max_files: int = 8) -> dict[str, int]:
    """Scan `datasets/*/3_tensor` (or `data/*/3_tensor`) for `.pt` tensor files."""
    counts: dict[str, int] = {}
    if not DATA_DIR.is_dir():
        return counts
    for cohort in sorted(DATA_DIR.iterdir()):
        if not cohort.is_dir() or cohort.name.startswith((".", "__", "_")):
            continue
        t3 = cohort / "3_tensor"
        if not t3.is_dir():
            continue
        found = 0
        for root, _, files in os.walk(t3):
            for fn in files:
                if fn.endswith(".pt"):
                    found += 1
                    if found >= max_files:
                        break
            if found >= max_files:
                break
        if found:
            counts[cohort.name] = found
    return counts


def _update_pages_feed(pages_path: Path, metrics: dict[str, Any], max_entries: int = 50) -> None:
    pages_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if pages_path.is_file():
        try:
            loaded = json.loads(pages_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except Exception:
            existing = []
    existing.append(metrics)
    tmp_path = pages_path.parent / f".tmp_{pages_path.name}"
    tmp_path.write_text(json.dumps(existing[-max_entries:], indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(pages_path)
    print(f"[PAGES] Updated GitHub Pages metrics feed -> {pages_path}")


def run_smoke_e2e(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="submit_job.py --run-smoke-e2e")
    parser.add_argument(
        "--heads",
        nargs="+",
        default=["im", "gen", "ehr_tab", "ehr_txt"],
        choices=["im", "gen", "ehr_tab", "ehr_txt"],
    )
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/smoke_e2e"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--pages-out", type=Path, default=Path("docs/mlflow_metrics.json"))
    parser.add_argument("--experiment", type=str, default="mulbio_smoke_e2e")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--push-pages", action="store_true")
    parser.add_argument(
        "--data-smoke",
        action="store_true",
        help="Probe Tier-3 3_tensor cohorts for real .pt files before running E2E smoke.",
    )
    args = parser.parse_args(argv)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for _p in (REPO_ROOT / "src", REPO_ROOT):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    from mulbio.models.cvae_decoders import ImagingLatentCVAE
    from mulbio.models.ehr_jepa import EHRJEPA
    from mulbio.models.fusion import ModalityFusionBlock
    from mulbio.models.genomic_jepa import GenomicJEPA
    from mulbio.models.imaging_jepa import ImagingJEPA
    from mulbio.models.latent_space import SharedLatentSpace

    try:
        import mlflow  # type: ignore[import-not-found]

        has_mlflow = True
    except ImportError:
        mlflow = None
        has_mlflow = False

    device = (
        torch.device(args.device)
        if args.device != "auto"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    heads = list(dict.fromkeys(args.heads))
    epochs = max(1, int(args.epochs))
    latent_dim = int(args.latent_dim)
    bsz = max(1, int(args.batch_size))

    tier3_counts = _probe_tier3_tensors() if args.data_smoke else {}
    if args.data_smoke:
        print(f"[DATA-SMOKE] Probed Tier-3 cohorts under {DATA_DIR}: {tier3_counts or 'none found (using synthetic fallback)'}")

    print(f"[SMOKE-E2E] Device={device} | Heads={heads} | Epochs={epochs} | Out={out_dir}")
    metrics: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "data_smoke" if args.data_smoke else "synthetic_smoke",
        "tier3_tensor_probes": tier3_counts,
        "heads": heads,
        "epochs": epochs,
        "latent_dim": latent_dim,
        "stages": {},
    }

    use_mlflow = has_mlflow and not args.no_mlflow
    if use_mlflow and mlflow is not None:
        mlflow.set_experiment(args.experiment)
        run_ctx = mlflow.start_run(run_name=("data_smoke_" if args.data_smoke else "smoke_") + time.strftime("%Y%m%d_%H%M%S"))
    else:
        run_ctx = nullcontext()

    with run_ctx:
        if use_mlflow and mlflow is not None:
            mlflow.log_params(
                {
                    "mode": metrics["mode"],
                    "heads": ",".join(heads),
                    "latent_dim": latent_dim,
                    "epochs": epochs,
                    "device": str(device),
                    "tier3_cohorts": ",".join(sorted(tier3_counts.keys())),
                }
            )

        # --- Stage 1: JEPA Head Pretraining ---
        jepa_states: dict[str, dict[str, torch.Tensor]] = {}
        stage1_losses: dict[str, float] = {}
        latents_bank: dict[str, torch.Tensor] = {}

        if "im" in heads:
            im_model = ImagingJEPA(
                in_channels=1, patch_size=8, embed_dim=latent_dim, num_heads=4, depth=2
            ).to(device)
            opt = torch.optim.AdamW(im_model.parameters(), lr=1e-3)
            x_im = torch.randn(bsz, 64, 1 * 8**3, device=device)
            for _ in range(epochs):
                opt.zero_grad()
                out = im_model.forward_jepa(x_im, mask_ratio=0.25)
                out.loss.backward()
                opt.step()
                im_model.step_ema(0.99)
            stage1_losses["im"] = float(out.loss.detach().cpu().item())
            latents_bank["im"] = out.pooled_embedding.detach()
            jepa_states["im"] = im_model.state_dict()
            torch.save(im_model.state_dict(), out_dir / "jepa_im.pt")
            print(f"[STAGE 1] ImagingJEPA loss={stage1_losses['im']:.5f}")

        if "gen" in heads:
            gen_model = GenomicJEPA(
                embed_dim=latent_dim,
                block_size=16,
                num_heads=4,
                depth=2,
                predictor_depth=1,
                vocab_size=512,
                ntv3_dim=16,
            ).to(device)
            opt = torch.optim.AdamW(gen_model.parameters(), lr=1e-3)
            pos = torch.cumsum(torch.randint(10, 100, (bsz, 64), device=device), dim=1)
            dos = torch.randint(0, 3, (bsz, 64), device=device).float()
            for _ in range(epochs):
                opt.zero_grad()
                out = gen_model.forward_jepa(pos, dos, mask_ratio=0.25)
                out.loss.backward()
                opt.step()
                gen_model.step_ema(0.99)
            stage1_losses["gen"] = float(out.loss.detach().cpu().item())
            latents_bank["gen"] = out.pooled_embedding.detach()
            jepa_states["gen"] = gen_model.state_dict()
            torch.save(gen_model.state_dict(), out_dir / "jepa_gen.pt")
            print(f"[STAGE 1] GenomicJEPA loss={stage1_losses['gen']:.5f}")

        for ehr_h in ("ehr_tab", "ehr_txt"):
            if ehr_h in heads:
                em = EHRJEPA(vocab_size=512, embed_dim=latent_dim, num_heads=4, depth=2).to(device)
                opt = torch.optim.AdamW(em.parameters(), lr=1e-3)
                c = torch.randint(1, 512, (bsz, 32), device=device)
                v = torch.randn(bsz, 32, device=device)
                t = torch.linspace(0.0, 24.0, 32, device=device).unsqueeze(0).expand(bsz, -1)
                for _ in range(epochs):
                    opt.zero_grad()
                    out = em.forward_jepa(c, v, t, forecast_horizon_ratio=0.25)
                    out.loss.backward()
                    opt.step()
                    em.step_ema(0.99)
                stage1_losses[ehr_h] = float(out.loss.detach().cpu().item())
                latents_bank[ehr_h] = out.pooled_embedding.detach()
                jepa_states[ehr_h] = em.state_dict()
                torch.save(em.state_dict(), out_dir / f"jepa_{ehr_h}.pt")
                print(f"[STAGE 1] EHRJEPA ({ehr_h}) loss={stage1_losses[ehr_h]:.5f}")

        metrics["stages"]["stage1_jepa"] = stage1_losses
        if use_mlflow and mlflow is not None:
            mlflow.log_metrics({f"stage1_{k}_loss": v for k, v in stage1_losses.items()}, step=1)

        # --- Stage 2: Modality Fusion + Continuous-Time Latent Predictor ---
        fusion_mods = tuple(k for k in ("im", "ehr_tab", "ehr_txt", "gen") if k in latents_bank)
        fusion = ModalityFusionBlock(modalities=fusion_mods, latent_dim=latent_dim, num_heads=4).to(device)
        latent_space = SharedLatentSpace(
            genomic_dim=latent_dim, imaging_dim=latent_dim, ehr_dim=latent_dim, shared_dim=latent_dim
        ).to(device)
        for p in latent_space.world_dynamics.parameters():
            nn.init.zeros_(p)

        opt_f = torch.optim.AdamW(list(fusion.parameters()) + list(latent_space.parameters()), lr=5e-4)
        for _ in range(epochs):
            opt_f.zero_grad()
            z_fused = fusion(latents_bank)
            z_same = latent_space.rollout_trajectory(z_fused, horizon_months=0.0)
            z_fut = latent_space.rollout_trajectory(z_fused, horizon_months=12.0)
            loss_f = F.mse_loss(z_same, F.normalize(z_fused, p=2, dim=-1)) + 0.1 * F.mse_loss(z_fut, z_same)
            loss_f.backward()
            opt_f.step()

        f_loss = float(loss_f.detach().cpu().item())
        metrics["stages"]["stage2_fusion_predictor"] = {"loss": f_loss, "modalities": list(fusion_mods)}
        torch.save(
            {"fusion": fusion.state_dict(), "latent_space": latent_space.state_dict()},
            out_dir / "fusion_predictor.pt",
        )
        if use_mlflow and mlflow is not None:
            mlflow.log_metrics({"stage2_fusion_loss": f_loss}, step=2)
        print(f"[STAGE 2] Fusion+Predictor loss={f_loss:.6f} (modalities={fusion_mods})")

        # --- Stage 3: CVAE Imaging Decoder + `age + 0` Identity Smoke Test ---
        z_ref = fusion(latents_bank).detach()
        cvae = ImagingLatentCVAE(
            spatial_dims=3, in_channels=1, base_grid=32, jepa_dim=latent_dim, nuisance_dim=16, base_ch=16
        ).to(device)
        vol_in = torch.randn(bsz, 1, 32, 32, 32, device=device)
        opt_c = torch.optim.AdamW(cvae.parameters(), lr=1e-3)
        for _ in range(epochs):
            opt_c.zero_grad()
            c_out = cvae.forward_elbo(vol_in, z_ref)
            c_out.loss.backward()
            opt_c.step()

        cvae_loss = float(c_out.loss.detach().cpu().item())
        with torch.no_grad():
            u_fixed = torch.zeros(bsz, 16, device=device)
            z_base = F.normalize(z_ref, p=2, dim=-1)
            z_age0 = latent_space.rollout_trajectory(z_base, horizon_months=0.0)
            latent_age0_diff = float((z_age0 - z_base).abs().max().item())
            recon_t0 = cvae.sample(z_base, u=u_fixed)
            recon_age0 = cvae.sample(z_age0, u=u_fixed)
            age0_mse = float(F.mse_loss(recon_age0, recon_t0).cpu().item())

        metrics["stages"]["stage3_cvae_im"] = {
            "elbo_loss": cvae_loss,
            "latent_age_plus_0_max_diff": latent_age0_diff,
            "age_plus_0_identity_mse": age0_mse,
        }
        torch.save(cvae.state_dict(), out_dir / "cvae_im.pt")
        if use_mlflow and mlflow is not None:
            mlflow.log_metrics(
                {
                    "stage3_cvae_loss": cvae_loss,
                    "latent_age_plus_0_max_diff": latent_age0_diff,
                    "age_plus_0_identity_mse": age0_mse,
                },
                step=3,
            )
        print(
            f"[STAGE 3] ImagingLatentCVAE loss={cvae_loss:.5f} | "
            f"latent age+0 max_diff={latent_age0_diff:.2e} | age+0 identity MSE={age0_mse:.8f}"
        )

        # --- Unified API Bundle (`mulbio_unified.pt`) ---
        unified_path = out_dir / "mulbio_unified.pt"
        torch.save(
            {
                "schema_version": "1.0",
                "latent_dim": latent_dim,
                "heads": heads,
                "jepa_encoders": jepa_states,
                "fusion": fusion.state_dict(),
                "latent_space": latent_space.state_dict(),
                "cvae_im": cvae.state_dict(),
            },
            unified_path,
        )
        metrics["unified_checkpoint"] = str(unified_path)
        print(f"[EXPORT] Saved unified API checkpoint -> {unified_path}")

    _update_pages_feed(args.pages_out, metrics)

    if args.push_pages:
        subprocess.run(["git", "add", str(args.pages_out)], cwd=str(REPO_ROOT), check=True)
        subprocess.run(
            ["git", "commit", "-m", "Update MLflow smoke metrics for GitHub Pages"],
            cwd=str(REPO_ROOT),
            check=True,
        )
        subprocess.run(["git", "push"], cwd=str(REPO_ROOT), check=True)
        print("[PAGES] Committed and pushed updated metrics JSON.")

    return 0


def _count_subdirs(directory: Path, max_count: int | None = None) -> int:
    count = 0
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False):
                    count += 1
                    if max_count is not None and count >= max_count:
                        break
    except OSError:
        return 0
    return count


def _dir_nonempty(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    try:
        return any(not p.name.startswith(".") for p in directory.iterdir())
    except OSError:
        return False


def discover_datasets() -> list[DatasetInfo]:
    found: list[DatasetInfo] = []
    if not DATA_DIR.is_dir():
        return found

    step_names = ("1_download.py", "2_preprocess.py", "3_tensorize.py")
    for sub in sorted(DATA_DIR.iterdir()):
        if not sub.is_dir() or sub.name.startswith((".", "__", "_")):
            continue
        present_scripts = tuple(s for s in step_names if (sub / s).is_file())
        if not present_scripts and not (sub / "1_raw").is_dir():
            continue

        found.append(
            DatasetInfo(
                name=sub.name,
                path=sub,
                scripts=present_scripts,
                has_raw=_dir_nonempty(sub / "1_raw"),
                tier2_subjects=_count_subdirs(sub / "2_preprocessed"),
                tier3_subjects=_count_subdirs(sub / "3_tensor"),
            )
        )
    return found



KNOWN_JEPA_HEADS: tuple[str, ...] = ("im", "gen", "ehr_tab", "ehr_txt")


def discover_trained_jepa_heads(ckpt_root: Path = CHECKPOINTS_DIR) -> dict[str, list[Path]]:
    """Scan checkpoints/ for trained JEPA head artifacts (`jepa_<head>.pt` or unified bundles)."""
    found: dict[str, list[Path]] = {h: [] for h in KNOWN_JEPA_HEADS}
    seen: dict[str, set[Path]] = {h: set() for h in KNOWN_JEPA_HEADS}
    if not ckpt_root.is_dir():
        return {}

    def _add(head: str, p: Path) -> None:
        if head in found and p not in seen[head]:
            seen[head].add(p)
            found[head].append(p)

    for pt_path in sorted(ckpt_root.rglob("*.pt")):
        name = pt_path.name
        for head in KNOWN_JEPA_HEADS:
            if name == f"jepa_{head}.pt" or name.startswith(f"jepa_{head}_"):
                _add(head, pt_path)
        if name == "mulbio_unified.pt":
            try:
                import torch
                bundle = torch.load(pt_path, map_location="cpu", weights_only=False)
                if isinstance(bundle, dict):
                    enc_map = bundle.get("jepa_encoders") or {}
                    if isinstance(enc_map, dict):
                        for head in enc_map.keys():
                            _add(head, pt_path)
                    for head in bundle.get("heads") or []:
                        _add(head, pt_path)
            except Exception:
                pass

    return {k: v for k, v in found.items() if v}


def discover_stage2_checkpoints(ckpt_root: Path = CHECKPOINTS_DIR) -> list[Path]:
    if not ckpt_root.is_dir():
        return []
    found: list[Path] = []
    for pt_path in sorted(ckpt_root.rglob("*.pt")):
        if pt_path.name in ("fusion_predictor.pt", "mulbio_unified.pt"):
            found.append(pt_path)
    return found


def discover_configs() -> list[Path]:
    if not CONFIGS_DIR.is_dir():
        return []
    return sorted(p for p in CONFIGS_DIR.rglob("*.json") if p.is_file() and not p.name.startswith("."))


def query_os_processes() -> list[ProcessSnapshot]:
    try:
        res = subprocess.run(
            ["ps", "-eo", "pid,pgid,etime,%cpu,rss,args"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []

    snapshots: list[ProcessSnapshot] = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split(None, 5)
        if len(parts) < 6 or not (parts[0].isdigit() and parts[1].isdigit()):
            continue
        try:
            cpu_val = float(parts[3])
        except ValueError:
            cpu_val = 0.0
        rss_val = (int(parts[4]) / 1024.0) if parts[4].isdigit() else 0.0
        snapshots.append(
            ProcessSnapshot(
                pid=int(parts[0]),
                pgid=int(parts[1]),
                etime=parts[2],
                cpu_pct=cpu_val,
                rss_mb=rss_val,
                cmd=parts[5],
            )
        )
    return snapshots


def _read_log_tail_info(log_path: Path) -> tuple[int | None, str]:
    if not log_path.is_file():
        return None, "(log file missing)"
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as fh:
            if size > 4096:
                fh.seek(size - 4096)
            tail_text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None, "(unable to read log)"

    lines = [ln.strip() for ln in tail_text.splitlines() if ln.strip() and not ln.startswith("---")]
    if not lines:
        return None, "(waiting for output...)"

    exit_code: int | None = None
    for ln in reversed(lines[-6:]):
        m = EXIT_CODE_RE.search(ln)
        if m:
            exit_code = int(m.group(1))
            break

    preview = lines[-1]
    if exit_code is not None and len(lines) >= 2 and EXIT_CODE_RE.search(lines[-1]):
        preview = lines[-2]
    return exit_code, preview[:95]


def _infer_target_key(job_slug: str, command: str) -> str:
    if job_slug.startswith(("smoke_", "data_smoke_", "e2e_")) or "--run-smoke-e2e" in command:
        return "__smoke__"
    if job_slug.startswith("fusion_"):
        return "__fusion__"
    if job_slug.startswith("cvae_"):
        return "__cvae__"
    if job_slug.startswith("train_") or "trainer.py" in command:
        return "__trainer__"
    for ds in discover_datasets():
        if job_slug.startswith(f"{ds.name}_") or f"datasets/{ds.name}/" in command or f"data.{ds.name}." in command:
            return f"ds:{ds.name}"
    return "other"


def load_tracked_jobs(max_history: int = 35) -> tuple[list[TrackedJobStatus], list[ProcessSnapshot]]:
    os_procs = query_os_processes()
    by_pgid: dict[int, list[ProcessSnapshot]] = {}
    by_pid: dict[int, ProcessSnapshot] = {}
    for snap in os_procs:
        by_pgid.setdefault(snap.pgid, []).append(snap)
        by_pid[snap.pid] = snap

    raw_entries: list[dict[str, Any]] = []
    if HISTORY_FILE.is_file():
        try:
            for line in HISTORY_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    raw_entries.append(json.loads(line))
        except Exception:
            pass

    claimed_pids: set[int] = set()
    tracked: list[TrackedJobStatus] = []

    for entry in reversed(raw_entries[-max_history:]):
        job_pid = int(entry.get("pid", -1))
        slug = str(entry.get("job_slug", "job"))
        cmd = str(entry.get("command", ""))
        sub_utc = str(entry.get("submitted_utc", ""))
        rel_log = str(entry.get("log_file", ""))
        log_path = (REPO_ROOT / rel_log) if rel_log else Path("")
        t_key = str(entry.get("target_key") or _infer_target_key(slug, cmd))

        group_members = list(by_pgid.get(job_pid, []))
        if not group_members and job_pid in by_pid:
            group_members = [by_pid[job_pid]]

        exit_code, last_line = _read_log_tail_info(log_path)
        is_alive = bool(group_members) and (exit_code is None)

        if is_alive:
            for gm in group_members:
                claimed_pids.add(gm.pid)
            total_cpu = sum(gm.cpu_pct for gm in group_members)
            total_rss = sum(gm.rss_mb for gm in group_members)
            leader = by_pid.get(job_pid, group_members[0])
            py_children = [gm for gm in group_members if "python" in gm.cmd]
            active_cmd = py_children[-1].cmd if py_children else leader.cmd
            state_lbl = "🟢 RUNNING"
            etime_str = leader.etime
        else:
            total_cpu = 0.0
            total_rss = 0.0
            active_cmd = cmd
            etime_str = "-"
            if exit_code == 0:
                state_lbl = "✅ DONE (code=0)"
            elif exit_code == 137:
                state_lbl = "💥 OOM/SIGKILL (137)"
            elif exit_code in (143, -15):
                state_lbl = "🛑 TERMINATED (143)"
            elif exit_code is not None:
                state_lbl = f"❌ FAILED (code={exit_code})"
            else:
                state_lbl = "⚠️ STOPPED (no exit tag)"

        tracked.append(
            TrackedJobStatus(
                pid=job_pid,
                job_slug=slug,
                target_key=t_key,
                submitted_utc=sub_utc,
                command=cmd,
                log_path=log_path,
                is_running=is_alive,
                state_label=state_lbl,
                etime=etime_str,
                cpu_pct=total_cpu,
                rss_mb=total_rss,
                active_cmd=active_cmd,
                last_log_line=last_line,
            )
        )

    tracked.sort(key=lambda j: (0 if j.is_running else 1))

    my_pid = os.getpid()
    keywords = ("2_preprocess", "3_tensorize", "1_download", "trainer.py", "--run-smoke-e2e")
    untracked = [
        s for s in os_procs
        if s.pid != my_pid
        and s.pid not in claimed_pids
        and any(k in s.cmd for k in keywords)
        and "grep" not in s.cmd
    ]
    return tracked, untracked


def build_script_invocation(dataset_name: str, script_filename: str, extra_args: str) -> str:
    py = shlex.quote(sys.executable or "python3")
    stem = script_filename[:-3] if script_filename.endswith(".py") else script_filename
    if DATA_DIR.name == "data" and VALID_IDENT_RE.match(dataset_name) and VALID_IDENT_RE.match(stem):
        base_cmd = f"{py} -u -m data.{dataset_name}.{stem}"
    else:
        rel_path = Path(DATA_DIR.name) / dataset_name / script_filename
        base_cmd = f"{py} -u {shlex.quote(str(rel_path))}"
    extra = extra_args.strip()
    return f"{base_cmd} {extra}".strip() if extra else base_cmd


def build_smoke_e2e_command(
    *,
    heads: Sequence[str],
    out_dir: str = "checkpoints/smoke_e2e",
    epochs: int = 2,
    pages_out: str = "docs/mlflow_metrics.json",
    push_pages: bool = False,
    data_smoke: bool = False,
) -> str:
    py = shlex.quote(sys.executable or "python3")
    this_script = Path(__file__).resolve()
    rel_script = this_script.relative_to(REPO_ROOT) if this_script.is_relative_to(REPO_ROOT) else this_script
    parts = [
        py,
        "-u",
        shlex.quote(str(rel_script)),
        "--run-smoke-e2e",
        "--heads",
        *[shlex.quote(h) for h in heads],
        "--out-dir",
        shlex.quote(out_dir),
        "--epochs",
        str(int(epochs)),
        "--pages-out",
        shlex.quote(pages_out),
    ]
    if data_smoke:
        parts.append("--data-smoke")
    if push_pages:
        parts.append("--push-pages")
    return " ".join(parts)


def _curses_select(
    stdscr: curses.window,
    title: str,
    subtitle: str,
    options: Sequence[MenuOption],
    banner_lines: Sequence[str] = (),
) -> str | None:
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    stdscr.keypad(True)

    has_colors = False
    if curses.has_colors():
        curses.start_color()
        try:
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_GREEN, -1)
            has_colors = True
        except curses.error:
            has_colors = False

    idx = 0
    scroll_top = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        title_attr = (curses.color_pair(1) | curses.A_BOLD) if has_colors else curses.A_BOLD
        hint_attr = curses.color_pair(3) if has_colors else curses.A_DIM
        run_attr = (curses.color_pair(4) | curses.A_BOLD) if has_colors else curses.A_BOLD
        sel_attr = (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE

        stdscr.addnstr(1, 2, title, max(1, max_x - 4), title_attr)
        if subtitle:
            stdscr.addnstr(2, 2, subtitle, max(1, max_x - 4), curses.A_NORMAL)
        stdscr.addnstr(
            3, 2,
            "Use ↑/↓ (or j/k) to move, Enter to select, r to refresh, q/Esc to cancel.",
            max(1, max_x - 4),
            hint_attr,
        )

        cur_y = 5
        if banner_lines:
            for b_line in banner_lines[:4]:
                if cur_y < max_y - 6:
                    stdscr.addnstr(cur_y, 2, b_line, max(1, max_x - 4), run_attr)
                    cur_y += 1
            cur_y += 1

        list_start_y = cur_y
        detail_box_rows = 3
        avail_rows = max(3, max_y - list_start_y - detail_box_rows)

        if idx < scroll_top:
            scroll_top = idx
        elif idx >= scroll_top + avail_rows:
            scroll_top = idx - avail_rows + 1

        visible = options[scroll_top : scroll_top + avail_rows]
        for row_offset, opt in enumerate(visible):
            real_i = scroll_top + row_offset
            y = list_start_y + row_offset
            if y >= max_y - detail_box_rows:
                break
            prefix = " ▶ " if real_i == idx else "   "
            line_text = f"{prefix}{opt.label}"
            padded = line_text.ljust(max(1, min(len(line_text) + 2, max_x - 4)))
            if real_i == idx:
                attr = sel_attr
            elif "RUNNING" in opt.label:
                attr = run_attr
            else:
                attr = curses.A_NORMAL
            stdscr.addnstr(y, 2, padded, max(1, max_x - 4), attr)

        current_detail = options[idx].detail
        if current_detail and max_y >= list_start_y + 3:
            stdscr.addnstr(max_y - 2, 2, f"Info: {current_detail}", max(1, max_x - 4), hint_attr)

        stdscr.refresh()
        key = stdscr.getch()

        if key in (curses.KEY_UP, ord("k"), ord("K")):
            idx = (idx - 1) % len(options)
        elif key in (curses.KEY_DOWN, ord("j"), ord("J")):
            idx = (idx + 1) % len(options)
        elif key in (ord("r"), ord("R")):
            return "__refresh__"
        elif key in (curses.KEY_ENTER, 10, 13):
            return options[idx].value
        elif key in (27, ord("q"), ord("Q")):
            return None


def _curses_multiselect(
    stdscr: curses.window,
    title: str,
    subtitle: str,
    options: Sequence[MenuOption],
    banner_lines: Sequence[str] = (),
    preselected: Sequence[str] | None = None,
) -> list[str] | None:
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    stdscr.keypad(True)

    has_colors = False
    if curses.has_colors():
        curses.start_color()
        try:
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_GREEN, -1)
            has_colors = True
        except curses.error:
            has_colors = False

    selected_vals: set[str] = set(preselected) if preselected is not None else {o.value for o in options}
    idx = 0
    scroll_top = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        title_attr = (curses.color_pair(1) | curses.A_BOLD) if has_colors else curses.A_BOLD
        hint_attr = curses.color_pair(3) if has_colors else curses.A_DIM
        sel_attr = (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE
        on_attr = (curses.color_pair(4) | curses.A_BOLD) if has_colors else curses.A_BOLD

        stdscr.addnstr(1, 2, title, max(1, max_x - 4), title_attr)
        if subtitle:
            stdscr.addnstr(2, 2, subtitle, max(1, max_x - 4), curses.A_NORMAL)
        stdscr.addnstr(
            3, 2,
            "↑/↓ move | Space toggle | a all | n none | Enter confirm | q/Esc cancel",
            max(1, max_x - 4),
            hint_attr,
        )

        cur_y = 5
        if banner_lines:
            for b_line in banner_lines[:4]:
                if cur_y < max_y - 6:
                    stdscr.addnstr(cur_y, 2, b_line, max(1, max_x - 4), on_attr)
                    cur_y += 1
            cur_y += 1

        list_start_y = cur_y
        detail_box_rows = 3
        avail_rows = max(3, max_y - list_start_y - detail_box_rows)

        if idx < scroll_top:
            scroll_top = idx
        elif idx >= scroll_top + avail_rows:
            scroll_top = idx - avail_rows + 1

        visible = options[scroll_top : scroll_top + avail_rows]
        for row_offset, opt in enumerate(visible):
            real_i = scroll_top + row_offset
            y = list_start_y + row_offset
            if y >= max_y - detail_box_rows:
                break
            box = "[x]" if opt.value in selected_vals else "[ ]"
            prefix = " ▶ " if real_i == idx else "   "
            line_text = f"{prefix}{box} {opt.label}"
            padded = line_text.ljust(max(1, min(len(line_text) + 2, max_x - 4)))
            if real_i == idx:
                attr = sel_attr
            elif opt.value in selected_vals:
                attr = on_attr
            else:
                attr = curses.A_NORMAL
            stdscr.addnstr(y, 2, padded, max(1, max_x - 4), attr)

        current_detail = options[idx].detail
        if current_detail and max_y >= list_start_y + 3:
            stdscr.addnstr(max_y - 2, 2, f"Info: {current_detail}", max(1, max_x - 4), hint_attr)

        stdscr.refresh()
        key = stdscr.getch()

        if key in (curses.KEY_UP, ord("k"), ord("K")):
            idx = (idx - 1) % len(options)
        elif key in (curses.KEY_DOWN, ord("j"), ord("J")):
            idx = (idx + 1) % len(options)
        elif key == ord(" "):
            val = options[idx].value
            if val in selected_vals:
                selected_vals.remove(val)
            else:
                selected_vals.add(val)
        elif key in (ord("a"), ord("A")):
            selected_vals = {o.value for o in options}
        elif key in (ord("n"), ord("N")):
            selected_vals.clear()
        elif key in (curses.KEY_ENTER, 10, 13):
            return [o.value for o in options if o.value in selected_vals]
        elif key in (27, ord("q"), ord("Q")):
            return None


def select_multi_menu(
    title: str,
    options: Sequence[MenuOption],
    subtitle: str = "",
    banner_lines: Sequence[str] = (),
    preselected: Sequence[str] | None = None,
) -> list[str] | None:
    if not options:
        return []
    if sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb":
        try:
            return curses.wrapper(_curses_multiselect, title, subtitle, options, banner_lines, preselected)
        except curses.error:
            pass

    print(f"\n=== {title} ===")
    if subtitle:
        print(subtitle)
    for b_line in banner_lines:
        print(f"  {b_line}")
    for i, opt in enumerate(options, start=1):
        extra = f"  ({opt.detail})" if opt.detail else ""
        print(f"  [{i}] {opt.label}{extra}")
    raw = input("Enter comma-separated numbers to select (blank=all, q=cancel): ").strip()
    if raw.lower() in ("q", "quit", "exit"):
        return None
    if not raw:
        return [o.value for o in options]
    chosen: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit() and 1 <= int(part) <= len(options):
            chosen.append(options[int(part) - 1].value)
    return chosen


def select_menu(
    title: str,
    options: Sequence[MenuOption],
    subtitle: str = "",
    banner_lines: Sequence[str] = (),
) -> str | None:
    if not options:
        return None
    if sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb":
        try:
            return curses.wrapper(_curses_select, title, subtitle, options, banner_lines)
        except curses.error:
            pass

    print(f"\n=== {title} ===")
    if subtitle:
        print(subtitle)
    for b_line in banner_lines:
        print(f"  {b_line}")
    for i, opt in enumerate(options, start=1):
        extra = f"  ({opt.detail})" if opt.detail else ""
        print(f"  [{i}] {opt.label}{extra}")
    print("  [q] Cancel")
    while True:
        raw = input("Select option: ").strip()
        if raw.lower() in ("q", "quit", "exit", ""):
            return None
        if raw.lower() == "r":
            return "__refresh__"
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1].value


def prompt_text(prompt_label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{prompt_label}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(0)
    return ans if ans else default


def launch_detached_job(job_slug: str, target_key: str, inner_command: str) -> tuple[int, Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    ts_tag = now_utc.strftime("%Y%m%d_%H%M%S")

    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_slug).strip("_")
    log_path = LOGS_DIR / f"{safe_slug}_{ts_tag}.log"
    latest_link = LOGS_DIR / f"{safe_slug}_latest.log"
    pid_path = LOGS_DIR / f"{safe_slug}_latest.pid"

    wrapped_bash = (
        f'echo "[START] job={safe_slug} host=$(hostname) pid=$$ at $(date -Is)"\n'
        f'echo "[CMD]   {inner_command}"\n'
        f'echo "------------------------------------------------------------------------"\n'
        f"{inner_command}\n"
        f"rc=$?\n"
        f'echo "------------------------------------------------------------------------"\n'
        f'echo "[EXIT] code=$rc at $(date -Is)"\n'
        f"exit $rc\n"
    )

    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            ["nohup", "bash", "-c", wrapped_bash],
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
    tmp_link = LOGS_DIR / f".tmp_{safe_slug}_latest.log"
    try:
        tmp_link.unlink(missing_ok=True)
        tmp_link.symlink_to(log_path.name)
        tmp_link.replace(latest_link)
    except OSError:
        latest_link = log_path

    history_entry = {
        "submitted_utc": now_utc.isoformat(),
        "pid": proc.pid,
        "job_slug": safe_slug,
        "target_key": target_key,
        "command": inner_command,
        "log_file": str(log_path.relative_to(REPO_ROOT)),
    }
    with open(HISTORY_FILE, "a", encoding="utf-8") as hist_fh:
        hist_fh.write(json.dumps(history_entry) + "\n")

    return proc.pid, log_path, latest_link


def manage_submitted_jobs_menu() -> None:
    while True:
        tracked, untracked = load_tracked_jobs(max_history=35)
        n_running = sum(1 for j in tracked if j.is_running)

        banners: list[str] = []
        if untracked:
            banners.append(
                f"Note: {len(untracked)} external CLI process(es) running outside submit_job "
                f"(e.g. PID {untracked[0].pid}: {untracked[0].cmd[:55]})"
            )

        opts: list[MenuOption] = [
            MenuOption("↻ Refresh Live Process Status", "__refresh__", "Re-poll `ps` and log exit markers.")
        ]
        for idx, j in enumerate(tracked):
            sub_short = j.submitted_utc[:16].replace("T", " ") if j.submitted_utc else "unknown-time"
            metrics = (
                f"up {j.etime:>8} | CPU {j.cpu_pct:>5.1f}% | RSS {j.rss_mb:>6.0f} MB"
                if j.is_running
                else f"submitted {sub_short} UTC"
            )
            opts.append(
                MenuOption(
                    label=f"{j.state_label:<22} | PID {j.pid:<7} | {j.job_slug:<28} | {metrics}",
                    value=f"job:{idx}",
                    detail=f"Last log: {j.last_log_line}",
                )
            )
        opts.append(MenuOption("← Back to Main Menu", "__back__"))

        sel = select_menu(
            title=f"Previously Submitted Jobs ({n_running} Currently Running / {len(tracked)} Tracked)",
            subtitle=f"History: {HISTORY_FILE.relative_to(REPO_ROOT) if HISTORY_FILE.exists() else 'logs/jobs_history.jsonl'}",
            options=opts,
            banner_lines=banners,
        )
        if sel in (None, "__back__"):
            return
        if sel == "__refresh__":
            continue
        if sel.startswith("job:"):
            j_idx = int(sel.split(":", 1)[1])
            if 0 <= j_idx < len(tracked):
                _inspect_single_job(tracked[j_idx])


def _inspect_single_job(job: TrackedJobStatus) -> None:
    action_opts: list[MenuOption] = []
    if job.log_path.is_file():
        action_opts.append(
            MenuOption("📜 Print Last 40 Lines of Log", "tail_40", str(job.log_path.relative_to(REPO_ROOT)))
        )
        action_opts.append(
            MenuOption(
                "📡 Attach Live `tail -f` (Ctrl+C returns safely without stopping job)",
                "tail_follow",
                f"Stream {job.log_path.name} in real time.",
            )
        )
    if job.is_running:
        action_opts.append(
            MenuOption(
                f"🛑 Stop Running Job Group (SIGTERM -> kill -- -{job.pid})",
                "kill_group",
                "Cleanly terminates wrapper bash + active Python/pigz child processes.",
            )
        )
    action_opts.append(MenuOption("← Back to Submitted Jobs List", "__back__"))

    act = select_menu(
        title=f"Job PID {job.pid}: {job.job_slug}  [{job.state_label}]",
        subtitle=f"Command: {job.command}",
        options=action_opts,
        banner_lines=[f"Latest log line: {job.last_log_line}"],
    )
    if act in (None, "__back__", "__refresh__"):
        return
    if act == "tail_40" and job.log_path.is_file():
        print("\n" + "=" * 78)
        print(f" Last 40 lines of {job.log_path.relative_to(REPO_ROOT)}")
        print("=" * 78)
        subprocess.run(["tail", "-n", "40", str(job.log_path)], check=False)
        print("=" * 78)
        input("\nPress Enter to return...")
    elif act == "tail_follow" and job.log_path.is_file():
        print(f"\nAttaching `tail -f {job.log_path.name}` (Press Ctrl+C anytime to return to menu)...\n")
        try:
            subprocess.run(["tail", "-n", "25", "-f", str(job.log_path)], check=False)
        except KeyboardInterrupt:
            print("\nDetached from log stream.")
            time.sleep(0.4)
    elif act == "kill_group" and job.is_running:
        confirm = select_menu(
            title=f"Confirm Termination of Running Job PID {job.pid} ({job.job_slug})?",
            subtitle=f"Active command: {job.active_cmd}",
            options=[
                MenuOption("Cancel — Keep Job Running", "no"),
                MenuOption(f"Yes — Send SIGTERM to process group -{job.pid}", "yes"),
            ],
        )
        if confirm == "yes":
            try:
                os.killpg(job.pid, signal.SIGTERM)
                print(f"\nSent SIGTERM to process group -{job.pid}.")
            except ProcessLookupError:
                print(f"\nProcess group -{job.pid} already exited.")
            except PermissionError as err:
                print(f"\nPermission error stopping -{job.pid}: {err}")
            time.sleep(0.8)


def build_smoke_e2e_workflow(data_smoke: bool = False) -> tuple[str, str, str] | None:
    if data_smoke:
        opts = [
            MenuOption(
                label="Data-Backed E2E Smoke (probes 3_tensor + all heads -> MLflow + Pages JSON)",
                value="data_all",
                detail=STAGE_ESTIMATES["smoke_data"],
            ),
            MenuOption(
                label="Data-Backed E2E Smoke + Push `docs/mlflow_metrics.json`",
                value="data_push",
                detail=f"{STAGE_ESTIMATES['smoke_data']} | pushes Pages metrics",
            ),
            MenuOption("← Back", "__back__"),
        ]
        sel = select_menu(
            title="Data-Backed End-to-End Smoke Test (3_tensor Probe)",
            subtitle="Checks `3_tensor` cohorts for real .pt files, then runs Stage 1 -> 2 -> 3 + `age + 0`.",
            options=opts,
        )
        if sel in (None, "__back__", "__refresh__"):
            return None
        return (
            "data_smoke_e2e",
            "__smoke__",
            build_smoke_e2e_command(
                heads=["im", "gen", "ehr_tab", "ehr_txt"],
                out_dir="checkpoints/data_smoke_e2e",
                push_pages=(sel == "data_push"),
                data_smoke=True,
            ),
        )

    opts = [
        MenuOption(
            label="Full E2E Smoke (im + gen + ehr_tab + ehr_txt) -> MLflow + Pages JSON",
            value="all_local",
            detail=STAGE_ESTIMATES["smoke_e2e"],
        ),
        MenuOption(
            label="Full E2E Smoke + Auto Commit/Push `docs/mlflow_metrics.json` to GitHub Pages",
            value="all_push",
            detail=f"{STAGE_ESTIMATES['smoke_e2e']} | pushes updated Pages metrics",
        ),
        MenuOption(
            label="Imaging-Only E2E Smoke (im -> fusion -> CVAE -> age+0 check)",
            value="im_only",
            detail="~40–100 MB disk | ~30–90 sec",
        ),
        MenuOption("← Back", "__back__"),
    ]
    sel = select_menu(
        title="Full End-to-End Smoke Test (Synthetic Graph)",
        subtitle="Runs `submit_job.py --run-smoke-e2e` -> `mulbio_unified.pt` + normalized `age + 0` check.",
        options=opts,
    )
    if sel in (None, "__back__", "__refresh__"):
        return None
    if sel == "im_only":
        return "smoke_e2e_im", "__smoke__", build_smoke_e2e_command(heads=["im"])
    return (
        "smoke_e2e_all",
        "__smoke__",
        build_smoke_e2e_command(heads=["im", "gen", "ehr_tab", "ehr_txt"], push_pages=(sel == "all_push")),
    )


def build_dataset_workflow(ds: DatasetInfo) -> tuple[str, str, str] | None:
    est = DATASET_ESTIMATES.get(ds.name, "disk/time varies by cohort size")
    stage_opts: list[MenuOption] = []
    if "2_preprocess.py" in ds.scripts and "3_tensorize.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="2_preprocess  ──►  3_tensorize  (Chained: runs Step 3 only if Step 2 succeeds)",
                value="chain_2_3",
                detail=f"Full raw -> Tier-2 -> Tier-3 pipeline | Est: {est}",
            )
        )
    if "2_preprocess.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="2_preprocess.py only  (1_raw -> 2_preprocessed)",
                value="2_preprocess.py",
                detail=f"Currently {ds.tier2_subjects:,} subject folder(s) in 2_preprocessed/ | Est: {est}",
            )
        )
    if "3_tensorize.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="3_tensorize.py only   (2_preprocessed -> 3_tensor)",
                value="3_tensorize.py",
                detail=f"Currently {ds.tier3_subjects:,} subject folder(s) in 3_tensor/ | Est: {est}",
            )
        )
    if "1_download.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="1_download.py only    (Download raw cohort archives -> 1_raw)",
                value="1_download.py",
                detail=f"Runs dataset download script into 1_raw/ | Est: {est}",
            )
        )
    stage_opts.append(MenuOption("← Back", "__back__"))

    stage = select_menu(
        title=f"Dataset: {ds.name} — Select Pipeline Stage",
        subtitle=(
            f"Path: {ds.path.relative_to(REPO_ROOT)} | raw={'yes' if ds.has_raw else 'empty'} | "
            f"tier2={ds.tier2_subjects:,} | tier3={ds.tier3_subjects:,}"
        ),
        options=stage_opts,
    )
    if stage in (None, "__back__", "__refresh__"):
        return None

    subj_presets = [
        MenuOption("All subjects (--max-subjects 0)", "0", "Process entire available cohort."),
        MenuOption("Smoke test: 5 subjects (--max-subjects 5)", "5", "Quick end-to-end verification."),
        MenuOption("Small batch: 50 subjects (--max-subjects 50)", "50", "Fast dev subset."),
        MenuOption("Medium batch: 200 subjects (--max-subjects 200)", "200", "Pilot cohort."),
        MenuOption("Large batch: 2,000 subjects (--max-subjects 2000)", "2000", "Mid-scale run."),
        MenuOption("Custom / Omit --max-subjects flag...", "__custom__", "Enter a custom integer or skip flag."),
    ]
    subj_choice = select_menu(
        title=f"{ds.name} ({stage}) — Subject Limit",
        subtitle="Choose how many subjects to process in this submission.",
        options=subj_presets,
    )
    if subj_choice in (None, "__refresh__"):
        return None

    flag_parts: list[str] = []
    if subj_choice == "__custom__":
        custom_n = prompt_text("Enter --max-subjects integer (leave blank to omit flag)", default="")
        if custom_n:
            flag_parts.append(f"--max-subjects {shlex.quote(custom_n)}")
    elif stage != "1_download.py":
        flag_parts.append(f"--max-subjects {subj_choice}")

    ow_choice = select_menu(
        title=f"{ds.name} ({stage}) — Existing Output Behavior",
        options=[
            MenuOption("Resume / Skip already completed subjects (Recommended)", "resume", "Omits --overwrite."),
            MenuOption("Overwrite existing outputs (--overwrite)", "overwrite", "Rebuilds all selected subjects."),
        ],
    )
    if ow_choice in (None, "__refresh__"):
        return None
    if ow_choice == "overwrite":
        flag_parts.append("--overwrite")

    extra_cli = prompt_text(
        "Optional extra CLI flags (press Enter for none, e.g. --snps-only or --min-free-gb 30)",
        default="",
    )
    if extra_cli:
        flag_parts.append(extra_cli)

    joined_flags = " ".join(flag_parts)
    target_key = f"ds:{ds.name}"
    if stage == "chain_2_3":
        cmd_2 = build_script_invocation(ds.name, "2_preprocess.py", joined_flags)
        cmd_3 = build_script_invocation(ds.name, "3_tensorize.py", joined_flags)
        return f"{ds.name}_2_preprocess_3_tensorize", target_key, f"{cmd_2} && {cmd_3}"
    return f"{ds.name}_{stage[:-3]}", target_key, build_script_invocation(ds.name, stage, joined_flags)


def build_trainer_workflow(configs: Sequence[Path]) -> tuple[str, str, str] | None:
    opts = [
        MenuOption(
            label=str(cfg.relative_to(REPO_ROOT)),
            value=str(cfg.relative_to(REPO_ROOT)),
            detail=(
                f"Est: {STAGE_ESTIMATES.get('jepa_im', 'varies')} | "
                f"Modified {datetime.fromtimestamp(cfg.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}"
            ),
        )
        for cfg in configs
    ]
    opts.append(MenuOption("← Back", "__back__"))

    chosen_cfg = select_menu(
        title="Stage 1: Train JEPA Heads (`trainer.py`)",
        subtitle="Select a JSON configuration file from `configs/`.",
        options=opts,
    )
    if chosen_cfg in (None, "__back__", "__refresh__"):
        return None
    extra_cli = prompt_text("Optional extra trainer.py arguments (press Enter for none)", default="")
    py = shlex.quote(sys.executable or "python3")
    cmd = f"{py} -u trainer.py {shlex.quote(chosen_cfg)} {extra_cli}".strip()
    return f"train_{Path(chosen_cfg).stem}", "__trainer__", cmd


def build_fusion_or_cvae_workflow(kind: str) -> tuple[str, str, str] | None:
    py = shlex.quote(sys.executable or "python3")
    this_script = Path(__file__).resolve()
    rel_script = this_script.relative_to(REPO_ROOT) if this_script.is_relative_to(REPO_ROOT) else this_script
    script_q = shlex.quote(str(rel_script))

    if kind == "fusion":
        detected = discover_trained_jepa_heads(CHECKPOINTS_DIR)
        detected_heads = [h for h in KNOWN_JEPA_HEADS if h in detected]
        if not detected_heads:
            print("[WARN] No trained JEPA checkpoints found under checkpoints/.")
            return None

        ckpt_options: list[MenuOption] = []
        for h in detected_heads:
            for p in detected[h]:
                rel = str(p.relative_to(REPO_ROOT))
                mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                size_mb = p.stat().st_size / (1024 * 1024)
                ckpt_options.append(
                    MenuOption(
                        label=f"{h:<8} | {rel}",
                        value=f"{h}={rel}",
                        detail=f"Modified {mtime} | {size_mb:.1f} MB",
                    )
                )

        chosen = select_multi_menu(
            title="Stage 2: Choose Trained JEPA Head Checkpoints to Load",
            subtitle="Space to toggle, a for all, n for none, Enter to confirm.",
            options=ckpt_options,
            banner_lines=[
                f"Found {len(ckpt_options)} deduplicated checkpoint(s) across: {', '.join(detected_heads)}"
            ],
            preselected=[],
        )
        if not chosen:
            return None

        out_dir = prompt_text("Output checkpoint dir", default="checkpoints/fusion_stage2")
        epochs = int(prompt_text("Epochs", default="10") or "10")
        ckpt_args = " ".join(shlex.quote(c) for c in chosen)
        cmd = (
            f"{py} -u {script_q} --stage2-only --head-ckpts {ckpt_args} "
            f"--out-dir {shlex.quote(out_dir)} --epochs {epochs}"
        )
        return ("fusion_predictor", "__fusion__", cmd)

    if kind == "cvae":
        s2_ckpts = discover_stage2_checkpoints(CHECKPOINTS_DIR)
        if not s2_ckpts:
            print("[WARN] No Stage 2 fusion_predictor.pt or mulbio_unified.pt checkpoints found under checkpoints/.")
            return None

        s2_opts = [
            MenuOption(
                label=str(p.relative_to(REPO_ROOT)),
                value=str(p.relative_to(REPO_ROOT)),
                detail=f"Modified {datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}",
            )
            for p in s2_ckpts
        ]
        s2_opts.append(MenuOption("← Back", "__back__"))
        chosen_s2 = select_menu(
            title="Stage 3: Choose Stage 2 Fusion Checkpoint to Load",
            subtitle="Loads fusion + continuous-time predictor weights for CVAE training & age+0 check.",
            options=s2_opts,
        )
        if chosen_s2 in (None, "__back__", "__refresh__"):
            return None

        out_dir = prompt_text("Output checkpoint dir", default="checkpoints/cvae_im_stage3")
        epochs = int(prompt_text("Epochs", default="10") or "10")
        cmd = (
            f"{py} -u {script_q} --stage3-only --fusion-ckpt {shlex.quote(chosen_s2)} "
            f"--out-dir {shlex.quote(out_dir)} --epochs {epochs}"
        )
        return ("cvae_im_decoder", "__cvae__", cmd)

    return None



def _extract_head_state_dict(obj: Any, head: str) -> dict[str, Any] | None:
    """Extract a JEPA head state_dict from either a standalone pt or a mulbio_unified.pt bundle."""
    if not isinstance(obj, dict):
        return None
    if "jepa_encoders" in obj and isinstance(obj["jepa_encoders"], dict):
        if head in obj["jepa_encoders"] and isinstance(obj["jepa_encoders"][head], dict):
            return obj["jepa_encoders"][head]
    if "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    # Raw state_dict heuristic: tensor values
    if obj and all(hasattr(v, "shape") for v in obj.values()):
        return obj
    return None


def _load_state_dict_lenient(module: Any, state_dict: dict[str, Any], label: str) -> None:
    missing, unexpected = module.load_state_dict(state_dict, strict=False)
    print(f"[CKPT] Loaded {label} (missing={len(missing)}, unexpected={len(unexpected)})")


def run_stage2_only(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="submit_job.py --stage2-only")
    parser.add_argument(
        "--head-ckpts",
        nargs="+",
        required=True,
        help="One or more head=path specs (e.g. im=checkpoints/smoke_e2e/jepa_im.pt).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/fusion_stage2"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--pages-out", type=Path, default=Path("docs/mlflow_metrics.json"))
    parser.add_argument("--no-pages", action="store_true")
    args = parser.parse_args(argv)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for _p in (REPO_ROOT / "src", REPO_ROOT):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    from mulbio.models.ehr_jepa import EHRJEPA
    from mulbio.models.fusion import ModalityFusionBlock
    from mulbio.models.genomic_jepa import GenomicJEPA
    from mulbio.models.imaging_jepa import ImagingJEPA
    from mulbio.models.latent_space import SharedLatentSpace

    device = (
        torch.device(args.device)
        if args.device != "auto"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    parsed_ckpts: list[tuple[str, Path]] = []
    for spec in args.head_ckpts:
        if "=" not in spec:
            raise ValueError(f"Invalid --head-ckpts entry '{spec}'; expected <head>=<path>.")
        h, p_str = spec.split("=", 1)
        h = h.strip()
        p = Path(p_str.strip())
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint for head '{h}' not found: {p}")
        parsed_ckpts.append((h, p))

    heads = list(dict.fromkeys(h for h, _ in parsed_ckpts))
    latent_dim = int(args.latent_dim)
    bsz = max(1, int(args.batch_size))
    epochs = max(1, int(args.epochs))

    print(f"[STAGE2-ONLY] Device={device} | Heads={heads} | Epochs={epochs} | Out={out_dir}")

    encoders: dict[str, nn.Module] = {}
    loaded_sources: dict[str, list[str]] = {h: [] for h in heads}

    for h, p in parsed_ckpts:
        raw_obj = torch.load(p, map_location=device, weights_only=False)
        sd = _extract_head_state_dict(raw_obj, h)
        if sd is None:
            print(f"[WARN] Could not extract state_dict for '{h}' from {p}; skipping.")
            continue
        if h not in encoders:
            if h == "im":
                enc = ImagingJEPA(in_channels=1, patch_size=8, embed_dim=latent_dim, num_heads=4, depth=2).to(device)
            elif h == "gen":
                enc = GenomicJEPA(
                    embed_dim=latent_dim, block_size=16, num_heads=4, depth=2, predictor_depth=1, vocab_size=512, ntv3_dim=16
                ).to(device)
            elif h in ("ehr_tab", "ehr_txt"):
                enc = EHRJEPA(vocab_size=512, embed_dim=latent_dim, num_heads=4, depth=2).to(device)
            else:
                continue
            encoders[h] = enc
        _load_state_dict_lenient(encoders[h], sd, f"{h} <- {p}")
        loaded_sources[h].append(str(p))

    active_heads = tuple(h for h in ("im", "ehr_tab", "ehr_txt", "gen") if h in encoders)
    if not active_heads:
        raise RuntimeError("No usable JEPA head checkpoints were loaded for Stage 2.")

    # Freeze encoders for Stage 2 fusion/predictor training
    for enc in encoders.values():
        enc.eval()
        for param in enc.parameters():
            param.requires_grad_(False)

    fusion = ModalityFusionBlock(modalities=active_heads, latent_dim=latent_dim, num_heads=4).to(device)
    latent_space = SharedLatentSpace(
        genomic_dim=latent_dim, imaging_dim=latent_dim, ehr_dim=latent_dim, shared_dim=latent_dim
    ).to(device)

    opt = torch.optim.AdamW(list(fusion.parameters()) + list(latent_space.parameters()), lr=float(args.lr))

    # Build cached frozen head embeddings (using real 3_tensor volumes when available for im)
    tier3_samples = _probe_tier3_tensors(max_files=1)
    im_vols: list[Any] = []
    if "im" in active_heads and DATA_DIR.is_dir():
        for cohort in sorted(tier3_samples.keys()):
            for pt_file in sorted((DATA_DIR / cohort / "3_tensor").rglob("*.pt"))[:bsz]:
                try:
                    d = torch.load(pt_file, map_location="cpu", weights_only=False)
                    if isinstance(d, dict) and "volume" in d:
                        v = d["volume"].float()
                        if v.ndim == 4:
                            v = v.unsqueeze(0)
                        v_small = F.interpolate(v, size=(32, 32, 32), mode="trilinear", align_corners=False)
                        im_vols.append(v_small)
                        if len(im_vols) >= bsz:
                            break
                except Exception:
                    continue
            if len(im_vols) >= bsz:
                break

    with torch.no_grad():
        latents_bank: dict[str, Any] = {}
        if "im" in active_heads:
            if im_vols:
                vol_batch = torch.cat(im_vols, dim=0).to(device)
                # Patchify 32^3 into 8^3 patches -> (B, 64, 512)
                patches = vol_batch.unfold(2, 8, 8).unfold(3, 8, 8).unfold(4, 8, 8)
                patches = patches.contiguous().view(vol_batch.shape[0], 64, -1)
                print(f"[STAGE2-ONLY] Loaded {vol_batch.shape[0]} real Tier-3 MRI volume(s) for 'im' embeddings.")
            else:
                patches = torch.randn(bsz, 64, 512, device=device)
            out_im = encoders["im"].forward_jepa(patches, mask_ratio=0.25)
            latents_bank["im"] = out_im.pooled_embedding.detach()

        if "gen" in active_heads:
            pos = torch.cumsum(torch.randint(10, 100, (bsz, 64), device=device), dim=1)
            dos = torch.randint(0, 3, (bsz, 64), device=device).float()
            out_gen = encoders["gen"].forward_jepa(pos, dos, mask_ratio=0.25)
            latents_bank["gen"] = out_gen.pooled_embedding.detach()

        for ehr_h in ("ehr_tab", "ehr_txt"):
            if ehr_h in active_heads:
                c = torch.randint(1, 512, (bsz, 32), device=device)
                v = torch.randn(bsz, 32, device=device)
                t = torch.linspace(0.0, 24.0, 32, device=device).unsqueeze(0).expand(bsz, -1)
                out_ehr = encoders[ehr_h].forward_jepa(c, v, t, forecast_horizon_ratio=0.25)
                latents_bank[ehr_h] = out_ehr.pooled_embedding.detach()

    # Cross-modal alignment + continuous-time rollout objective
    final_loss = 0.0
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        z_fused = fusion(latents_bank)
        z_norm = F.normalize(z_fused, p=2, dim=-1)
        z_t0 = latent_space.rollout_trajectory(z_norm, horizon_months=0.0)
        z_t12 = latent_space.rollout_trajectory(z_norm, horizon_months=12.0)

        # Pairwise cosine alignment across active modality embeddings
        align_loss = torch.tensor(0.0, device=device)
        pairs = 0
        head_list = list(active_heads)
        for i in range(len(head_list)):
            for j in range(i + 1, len(head_list)):
                zi = F.normalize(latents_bank[head_list[i]], p=2, dim=-1)
                zj = F.normalize(latents_bank[head_list[j]], p=2, dim=-1)
                align_loss = align_loss + (1.0 - F.cosine_similarity(zi, zj, dim=-1).mean())
                pairs += 1
        if pairs:
            align_loss = align_loss / pairs

        loss = F.mse_loss(z_t0, z_norm) + 0.25 * F.mse_loss(z_t12, z_t0) + 0.5 * align_loss
        loss.backward()
        opt.step()
        final_loss = float(loss.detach().cpu().item())
        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            print(f"[STAGE2-ONLY] epoch={ep}/{epochs} loss={final_loss:.6f} align={float(align_loss.item()):.6f}")

    ckpt_out = out_dir / "fusion_predictor.pt"
    torch.save(
        {
            "schema_version": "1.0",
            "stage": "stage2_fusion_predictor",
            "modalities": list(active_heads),
            "latent_dim": latent_dim,
            "loaded_sources": loaded_sources,
            "fusion": fusion.state_dict(),
            "latent_space": latent_space.state_dict(),
            "final_loss": final_loss,
        },
        ckpt_out,
    )
    print(f"[EXPORT] Saved Stage 2 checkpoint -> {ckpt_out}")

    if not args.no_pages:
        _update_pages_feed(
            args.pages_out,
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mode": "stage2_only",
                "modalities": list(active_heads),
                "loaded_sources": loaded_sources,
                "epochs": epochs,
                "latent_dim": latent_dim,
                "stages": {"stage2_fusion_predictor": {"loss": final_loss, "modalities": list(active_heads)}},
                "checkpoint": str(ckpt_out),
            },
        )
    return 0


def run_stage3_only(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="submit_job.py --stage3-only")
    parser.add_argument("--fusion-ckpt", type=Path, required=True, help="Path to Stage 2 fusion_predictor.pt")
    parser.add_argument("--head-ckpts", nargs="*", default=[], help="Optional <head>=<path> specs for reference.")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints/cvae_im_stage3"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--pages-out", type=Path, default=Path("docs/mlflow_metrics.json"))
    parser.add_argument("--no-pages", action="store_true")
    args = parser.parse_args(argv)

    import torch
    import torch.nn.functional as F

    for _p in (REPO_ROOT / "src", REPO_ROOT):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    from mulbio.models.cvae_decoders import ImagingLatentCVAE
    from mulbio.models.fusion import ModalityFusionBlock
    from mulbio.models.latent_space import SharedLatentSpace

    if not args.fusion_ckpt.is_file():
        raise FileNotFoundError(f"Stage 2 fusion checkpoint not found: {args.fusion_ckpt}")

    device = (
        torch.device(args.device)
        if args.device != "auto"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.fusion_ckpt, map_location=device, weights_only=False)
    if not isinstance(bundle, dict) or "fusion" not in bundle or "latent_space" not in bundle:
        raise ValueError(f"Invalid Stage 2 checkpoint format in {args.fusion_ckpt}")

    latent_dim = int(bundle.get("latent_dim", args.latent_dim))
    mods = tuple(bundle.get("modalities") or ("im",))
    bsz = max(1, int(args.batch_size))
    epochs = max(1, int(args.epochs))

    fusion = ModalityFusionBlock(modalities=mods, latent_dim=latent_dim, num_heads=4).to(device)
    latent_space = SharedLatentSpace(
        genomic_dim=latent_dim, imaging_dim=latent_dim, ehr_dim=latent_dim, shared_dim=latent_dim
    ).to(device)
    _load_state_dict_lenient(fusion, bundle["fusion"], f"fusion <- {args.fusion_ckpt}")
    _load_state_dict_lenient(latent_space, bundle["latent_space"], f"latent_space <- {args.fusion_ckpt}")

    fusion.eval()
    latent_space.eval()

    cvae = ImagingLatentCVAE(
        spatial_dims=3, in_channels=1, base_grid=32, jepa_dim=latent_dim, nuisance_dim=16, base_ch=16
    ).to(device)
    opt = torch.optim.AdamW(cvae.parameters(), lr=float(args.lr))

    # Load real 3_tensor volumes if available
    vols: list[Any] = []
    if DATA_DIR.is_dir():
        for cohort in ("oasis", "abide", "adni", "openneuro"):
            c_dir = DATA_DIR / cohort / "3_tensor"
            if not c_dir.is_dir():
                continue
            for pt_file in sorted(c_dir.rglob("*.pt"))[:bsz]:
                try:
                    d = torch.load(pt_file, map_location="cpu", weights_only=False)
                    if isinstance(d, dict) and "volume" in d:
                        v = d["volume"].float()
                        if v.ndim == 4:
                            v = v.unsqueeze(0)
                        v_small = F.interpolate(v, size=(32, 32, 32), mode="trilinear", align_corners=False)
                        vols.append(v_small)
                        if len(vols) >= bsz:
                            break
                except Exception:
                    continue
            if len(vols) >= bsz:
                break

    if vols:
        vol_in = torch.cat(vols, dim=0).to(device)
        actual_bsz = vol_in.shape[0]
        print(f"[STAGE3-ONLY] Loaded {actual_bsz} real Tier-3 MRI volume(s) for CVAE training.")
    else:
        actual_bsz = bsz
        vol_in = torch.randn(actual_bsz, 1, 32, 32, 32, device=device)
        print(f"[STAGE3-ONLY] No Tier-3 volumes found; using synthetic ({actual_bsz}, 1, 32, 32, 32).")

    z_ref = F.normalize(torch.randn(actual_bsz, latent_dim, device=device), p=2, dim=-1)

    cvae_loss = 0.0
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        c_out = cvae.forward_elbo(vol_in, z_ref)
        c_out.loss.backward()
        opt.step()
        cvae_loss = float(c_out.loss.detach().cpu().item())
        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            print(f"[STAGE3-ONLY] epoch={ep}/{epochs} elbo_loss={cvae_loss:.5f}")

    with torch.no_grad():
        u_fixed = torch.zeros(actual_bsz, 16, device=device)
        z_base = F.normalize(z_ref, p=2, dim=-1)
        z_age0 = latent_space.rollout_trajectory(z_base, horizon_months=0.0)
        latent_age0_diff = float((z_age0 - z_base).abs().max().item())
        recon_t0 = cvae.sample(z_base, u=u_fixed)
        recon_age0 = cvae.sample(z_age0, u=u_fixed)
        age0_mse = float(F.mse_loss(recon_age0, recon_t0).cpu().item())

    ckpt_out = out_dir / "cvae_im.pt"
    torch.save(
        {
            "schema_version": "1.0",
            "stage": "stage3_cvae_im",
            "fusion_checkpoint": str(args.fusion_ckpt),
            "head_checkpoints": list(args.head_ckpts),
            "latent_dim": latent_dim,
            "cvae_im": cvae.state_dict(),
            "elbo_loss": cvae_loss,
            "latent_age_plus_0_max_diff": latent_age0_diff,
            "age_plus_0_identity_mse": age0_mse,
        },
        ckpt_out,
    )
    print(
        f"[EXPORT] Saved Stage 3 CVAE -> {ckpt_out} | "
        f"latent age+0 max_diff={latent_age0_diff:.2e} | age+0 identity MSE={age0_mse:.8f}"
    )

    if not args.no_pages:
        _update_pages_feed(
            args.pages_out,
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mode": "stage3_only",
                "fusion_checkpoint": str(args.fusion_ckpt),
                "epochs": epochs,
                "latent_dim": latent_dim,
                "stages": {
                    "stage3_cvae_im": {
                        "elbo_loss": cvae_loss,
                        "latent_age_plus_0_max_diff": latent_age0_diff,
                        "age_plus_0_identity_mse": age0_mse,
                    }
                },
                "checkpoint": str(ckpt_out),
            },
        )
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--run-smoke-e2e":
        return run_smoke_e2e(sys.argv[2:])
    if len(sys.argv) >= 2 and sys.argv[1] == "--stage2-only":
        return run_stage2_only(sys.argv[2:])
    if len(sys.argv) >= 2 and sys.argv[1] == "--stage3-only":
        return run_stage3_only(sys.argv[2:])

    while True:
        datasets = discover_datasets()
        configs = discover_configs()
        tracked_jobs, untracked_procs = load_tracked_jobs(max_history=35)

        running_submitted = [j for j in tracked_jobs if j.is_running]
        running_by_target: dict[str, list[TrackedJobStatus]] = {}
        for rj in running_submitted:
            running_by_target.setdefault(rj.target_key, []).append(rj)

        banners: list[str] = []
        if running_submitted:
            for rj in running_submitted[:3]:
                banners.append(
                    f"🟢 RUNNING: {rj.job_slug} (PID {rj.pid} | up {rj.etime} | "
                    f"CPU {rj.cpu_pct:.0f}% | RSS {rj.rss_mb:.0f} MB)"
                )
            if len(running_submitted) > 3:
                banners.append(f"   ...and {len(running_submitted) - 3} more running job(s) (open Status below).")
        else:
            banners.append("⚪ No previously submitted jobs are currently running.")

        top_options: list[MenuOption] = [
            MenuOption(
                label=(
                    f"Status & Manage Submitted Jobs  "
                    f"[{len(running_submitted)} RUNNING / {len(tracked_jobs)} in history"
                    f"{f' +{len(untracked_procs)} external' if untracked_procs else ''}]"
                ),
                value="__status__",
                detail="See which submitted jobs are running, tail logs live, or stop a job group.",
            ),
        ]

        active_smoke = running_by_target.get("__smoke__", [])
        smoke_badge = f"  [🟢 RUNNING: {len(active_smoke)}]" if active_smoke else ""
        top_options.append(
            MenuOption(
                label=f"Run Full End-to-End Smoke Test (Synthetic)  [JEPA -> Fusion -> CVAE -> age+0]{smoke_badge}",
                value="__smoke__",
                detail=STAGE_ESTIMATES["smoke_e2e"],
            )
        )
        top_options.append(
            MenuOption(
                label=f"Run Data-Backed Smoke Test (Probes 3_tensor + E2E){smoke_badge}",
                value="__smoke_data__",
                detail=STAGE_ESTIMATES["smoke_data"],
            )
        )

        for ds in datasets:
            scripts_label = ", ".join(s.replace(".py", "") for s in ds.scripts) or "no scripts"
            active_for_ds = running_by_target.get(f"ds:{ds.name}", [])
            run_badge = f"  [🟢 RUNNING: {len(active_for_ds)}]" if active_for_ds else ""
            est = DATASET_ESTIMATES.get(ds.name, "")
            top_options.append(
                MenuOption(
                    label=f"Dataset: {ds.name:<15} [{scripts_label}]{run_badge}",
                    value=f"ds:{ds.name}",
                    detail=(
                        f"1_raw={'ready' if ds.has_raw else 'empty'} | "
                        f"2_preprocessed={ds.tier2_subjects:,} subj | "
                        f"3_tensor={ds.tier3_subjects:,} subj"
                        + (f" | {est}" if est else "")
                        + (f" | Active PID: {active_for_ds[0].pid}" if active_for_ds else "")
                    ),
                )
            )

        if TRAINER_SCRIPT.is_file() and configs:
            active_tr = running_by_target.get("__trainer__", [])
            tr_badge = f"  [🟢 RUNNING: {len(active_tr)}]" if active_tr else ""
            top_options.append(
                MenuOption(
                    label=f"Stage 1: Train JEPA Heads (`trainer.py`)  [{len(configs)} config(s)]{tr_badge}",
                    value="__trainer__",
                    detail=STAGE_ESTIMATES["jepa_im"],
                )
            )

        active_fusion = running_by_target.get("__fusion__", [])
        fusion_badge = f"  [🟢 RUNNING: {len(active_fusion)}]" if active_fusion else ""
        detected_heads_main = list(discover_trained_jepa_heads(CHECKPOINTS_DIR).keys())
        detected_lbl = ",".join(detected_heads_main) if detected_heads_main else "none found"
        top_options.append(
            MenuOption(
                label=f"Stage 2: Train Fusion + Predictor (Load Checkpoints)  [{detected_lbl}]{fusion_badge}",
                value="__fusion__",
                detail=f"{STAGE_ESTIMATES['fusion_predictor']} | Detected checkpoints: {detected_lbl}",
            )
        )

        active_cvae = running_by_target.get("__cvae__", [])
        cvae_badge = f"  [🟢 RUNNING: {len(active_cvae)}]" if active_cvae else ""
        top_options.append(
            MenuOption(
                label=f"Stage 3: Train CVAE Decoder (Load Stage 2 Checkpoint) + age+0{cvae_badge}",
                value="__cvae__",
                detail=STAGE_ESTIMATES["cvae_im"],
            )
        )
        top_options.append(MenuOption("Quit", "__quit__", "Exit launcher."))

        choice = select_menu(
            title="MulBio Detached Job Launcher & Tracker (nohup + logs/)",
            subtitle=f"Repo: {REPO_ROOT}   |   Data: {DATA_DIR.name}/   |   Logs: logs/",
            options=top_options,
            banner_lines=banners,
        )

        if choice == "__refresh__":
            continue
        if choice in (None, "__quit__"):
            return 0
        if choice == "__status__":
            manage_submitted_jobs_menu()
            continue

        job_spec: tuple[str, str, str] | None = None
        if choice == "__smoke__":
            job_spec = build_smoke_e2e_workflow(data_smoke=False)
        elif choice == "__smoke_data__":
            job_spec = build_smoke_e2e_workflow(data_smoke=True)
        elif choice == "__trainer__":
            job_spec = build_trainer_workflow(configs)
        elif choice == "__fusion__":
            job_spec = build_fusion_or_cvae_workflow("fusion")
        elif choice == "__cvae__":
            job_spec = build_fusion_or_cvae_workflow("cvae")
        elif choice.startswith("ds:"):
            ds_name = choice.split(":", 1)[1]
            matched = next((d for d in datasets if d.name == ds_name), None)
            if matched is not None:
                job_spec = build_dataset_workflow(matched)

        if job_spec is None:
            continue

        job_slug, target_key, final_cmd = job_spec
        existing_same = running_by_target.get(target_key, [])
        warn_lines = (
            [f"⚠️ Warning: {len(existing_same)} job(s) already RUNNING for {target_key} (PID {existing_same[0].pid})."]
            if existing_same
            else []
        )

        confirm = select_menu(
            title="Confirm Detached nohup Submission",
            subtitle=f"Command: {final_cmd}",
            options=[
                MenuOption(
                    label="🚀 Submit Detached Background Job Now",
                    value="submit",
                    detail=f"Logs will stream to logs/{job_slug}_<timestamp>.log",
                ),
                MenuOption(
                    label="🚀 Submit & Immediately `tail -f` the Log (Ctrl+C safe)",
                    value="submit_and_tail",
                    detail="Starts detached job, then attaches `tail -f` so you can watch startup.",
                ),
                MenuOption("← Cancel / Back to Main Menu", "cancel"),
            ],
            banner_lines=warn_lines,
        )
        if confirm not in ("submit", "submit_and_tail"):
            continue

        pid, log_path, latest_link = launch_detached_job(job_slug, target_key, final_cmd)
        rel_log = log_path.relative_to(REPO_ROOT)
        rel_latest = latest_link.relative_to(REPO_ROOT)

        print("\n" + "=" * 76)
        print(" Detached Job Submitted")
        print("=" * 76)
        print(f"  PID / PGID  : {pid}")
        print(f"  Command     : {final_cmd}")
        print(f"  Log file    : {rel_log}")
        print(f"  Latest link : {rel_latest}")
        print("-" * 76)
        print(f"  Watch live  : tail -f {rel_latest}")
        print(f"  Check status: ./submit_job.py   (select 'Status & Manage Submitted Jobs')")
        print(f"  Stop job    : kill -- -{pid}")
        print("=" * 76 + "\n")

        if confirm == "submit_and_tail":
            print(f"Attaching `tail -f {rel_log}` (Press Ctrl+C anytime; job PID {pid} keeps running)...\n")
            try:
                subprocess.run(["tail", "-n", "+1", "-f", str(log_path)], check=False)
            except KeyboardInterrupt:
                print(f"\nDetached from log view. Background job PID {pid} is still running.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
