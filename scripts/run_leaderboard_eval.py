#!/usr/bin/env python3
"""
scripts/run_leaderboard_eval.py

Two-Stage Leaderboard Runner:
  1. Loads a trained MulBio JEPA checkpoint and freezes all JEPA parameters.
  2. Evaluates Task 2 (Longitudinal Latent Prediction: Skill vs Persistence,
     Direction Cosine, Future Recall@1/@5, Horizon Breakdown) across sequential
     subject visits `(t_k -> t_{k+1})`.
  3. Trains the modality's Stage-2 Conditional VAE (`LatentCVAE`) on frozen
     `train` JEPA latents, synthesizes a twin cohort from `val/test` latents,
     and evaluates Task 1 (Fréchet Distance, Marginal W1, Correlation Error,
     TSTR Utility, and DCR Privacy Ratio).

Usage:
    python3 scripts/run_leaderboard_eval.py \
      --config configs/genomes_1000_window_jepa.json \
      --checkpoint checkpoints/latest.pt \
      --cvae-epochs 15
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from mulbio.device import (
    configure_backend,
    describe_device,
    resolve_device,
)  # noqa: E402

from mulbio.eval.leaderboard import (
    LeaderboardReport,
    evaluate_longitudinal_latent_predictions,
    evaluate_synthetic_generation,
)
from mulbio.models.cvae_decoders import (
    BaseLatentCVAE,
    GenomicWindowLatentCVAE,
    ImagingLatentCVAE,
    TabularLatentCVAE,
    TextEmbeddingLatentCVAE,
)


def build_cvae_for_modality(
    modality: str,
    sample_payload: Any,
    jepa_dim: int,
) -> BaseLatentCVAE:
    if modality == "ehr_tab":
        vals = (
            sample_payload["values"]
            if isinstance(sample_payload, dict)
            else sample_payload
        )
        n_feat = int(vals.shape[-1])
        return TabularLatentCVAE(num_features=n_feat, jepa_dim=jepa_dim)
    if modality == "im":
        vol = (
            sample_payload["volume"]
            if isinstance(sample_payload, dict)
            else sample_payload
        )
        s_dims = 3 if vol.ndim == 5 else 2
        return ImagingLatentCVAE(spatial_dims=s_dims, jepa_dim=jepa_dim)
    if modality == "gen":
        n_win = (
            int(sample_payload["window_coords"].shape[1])
            if "window_coords" in sample_payload
            else 256
        )
        k_dim = (
            int(sample_payload["student_ntv3_deltas"].shape[-1])
            if "student_ntv3_deltas" in sample_payload
            else 64
        )
        return GenomicWindowLatentCVAE(
            num_windows=n_win, ntv3_dim=k_dim, jepa_dim=jepa_dim
        )
    if modality == "ehr_txt":
        emb = (
            sample_payload["chunk_embeddings"]
            if isinstance(sample_payload, dict)
            else sample_payload
        )
        return TextEmbeddingLatentCVAE(
            num_chunks=int(emb.shape[1]),
            txt_embed_dim=int(emb.shape[-1]),
            jepa_dim=jepa_dim,
        )
    raise ValueError(f"Unsupported modality for Stage-2 CVAE: {modality}")


def flatten_modality_for_metrics(modality: str, x_or_recon: Any) -> torch.Tensor:
    """Project real or synthesized modality outputs to `[B, F]` numeric summaries for FD / W1 / Corr / DCR."""
    if isinstance(x_or_recon, dict):
        if "values" in x_or_recon:
            v = x_or_recon["values"].float()
            return v.mean(dim=1) if v.ndim == 3 else v
        if "window_dosage" in x_or_recon:
            return torch.cat(
                [
                    x_or_recon["window_dosage"].float(),
                    x_or_recon["window_ntv3_delta"].float().mean(dim=-1),
                ],
                dim=-1,
            )
        if "student_dosages" in x_or_recon:
            dos = x_or_recon["teacher_dosages"].float().sum(dim=-1)
            ntv = x_or_recon["teacher_ntv3_deltas"].float().sum(dim=2).mean(dim=-1)
            return torch.cat([dos, ntv], dim=-1)
        if "volume" in x_or_recon:
            return x_or_recon["volume"].float().flatten(start_dim=1)
        if "chunk_embeddings" in x_or_recon:
            return x_or_recon["chunk_embeddings"].float().mean(dim=1)
    t = x_or_recon.float()
    return (
        t.mean(dim=1)
        if (modality == "ehr_txt" and t.ndim == 3)
        else t.flatten(start_dim=1)
    )


def move_payload_to_device(payload: Any, device: torch.device) -> Any:
    if isinstance(payload, torch.Tensor):
        return payload.to(device, non_blocking=True)
    if isinstance(payload, dict):
        return {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in payload.items()
        }
    return payload


def extract_visit_pairs_and_latents(
    jepa_model: nn.Module,
    forward_fn: Any,
    dataloader: Any,
    modality: str,
    device: torch.device,
) -> tuple[
    list[tuple[Any, torch.Tensor]],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Run frozen JEPA over `dataloader` to collect:
      - `(raw_payload, z_pooled)` batches for Stage-2 CVAE training/evaluation
      - sequential intra-subject `(z_t, z_pred_{t+dt}, z_true_{t+dt}, delta_days)` pairs
        whenever a subject has >= 2 longitudinal events for `modality`.
    """
    jepa_model.eval()
    payload_latent_batches: list[tuple[Any, torch.Tensor]] = []
    z_curr_list: list[torch.Tensor] = []
    z_pred_list: list[torch.Tensor] = []
    z_true_list: list[torch.Tensor] = []
    dt_list: list[torch.Tensor] = []

    # Optional learned trajectory predictor if attached to model, else linear damped velocity baseline
    traj_pred = getattr(jepa_model, "trajectory_predictor", None)

    with torch.no_grad():
        for batch in dataloader:
            # Handle both subject-mode longitudinal timelines and flat modality batches
            if isinstance(batch, dict) and "events_by_subject" in batch:
                for subj_events in batch["events_by_subject"]:
                    mod_evs = [
                        ev for ev in subj_events if ev.get("modality") == modality
                    ]
                    if not mod_evs:
                        continue
                    ev_latents: list[torch.Tensor] = []
                    ev_days: list[float] = []
                    for ev in mod_evs:
                        p_dev = move_payload_to_device(ev["payload"], device)
                        out = forward_fn(
                            jepa_model, modality, p_dev, device, mask_ratio=0.0
                        )
                        z_ev = out.pooled_embedding.detach()
                        ev_latents.append(z_ev)
                        ev_days.append(float(ev.get("days_from_t0", 0.0)))
                        payload_latent_batches.append((p_dev, z_ev))

                    for i in range(len(ev_latents) - 1):
                        dt_val = max(1e-3, ev_days[i + 1] - ev_days[i])
                        zc = ev_latents[i]
                        zt = ev_latents[i + 1]
                        dt_t = torch.tensor([dt_val], device=device)
                        zp = traj_pred(zc, dt_t) if callable(traj_pred) else zc
                        z_curr_list.append(zc)
                        z_pred_list.append(zp)
                        z_true_list.append(zt)
                        dt_list.append(dt_t)
            else:
                raw_p = (
                    batch.get("payload", batch) if isinstance(batch, dict) else batch
                )
                p_dev = move_payload_to_device(raw_p, device)
                out = forward_fn(jepa_model, modality, p_dev, device, mask_ratio=0.0)
                payload_latent_batches.append((p_dev, out.pooled_embedding.detach()))

    if z_curr_list:
        return (
            payload_latent_batches,
            torch.cat(z_curr_list, dim=0),
            torch.cat(z_pred_list, dim=0),
            torch.cat(z_true_list, dim=0),
            torch.cat(dt_list, dim=0),
        )
    empty = torch.zeros((0, int(getattr(jepa_model, "embed_dim", 256))), device=device)
    return payload_latent_batches, empty, empty, empty, torch.zeros((0,), device=device)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MulBio Dual-Task Leaderboard Evaluation."
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to experiment JSON config."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional trained JEPA .pt checkpoint.",
    )
    parser.add_argument(
        "--cvae-epochs",
        type=int,
        default=15,
        help="Epochs to fit post-hoc Stage-2 CVAE.",
    )
    parser.add_argument("--cvae-lr", type=float, default=1e-3)
    parser.add_argument(
        "--out-json", type=Path, default=Path("logs/leaderboard_latest.json")
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    modality = str(cfg["model"]["modality"])
    embed_dim = int(cfg["model"].get("embed_dim", 256))
    device = resolve_device("auto")
    configure_backend(device)
    print(f"[LEADERBOARD] device={describe_device(device)}")

    import trainer  # Reuse repository's exact build_dataloaders, build_model & forward_modality_batch

    loaders = trainer.build_dataloaders(cfg)
    jepa_model = trainer.build_model(cfg).to(device)
    if args.checkpoint is not None and args.checkpoint.is_file():
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state_dict = (
            ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        )
        jepa_model.load_state_dict(state_dict, strict=False)
        print(f"[LEADERBOARD] Loaded frozen JEPA weights from {args.checkpoint}")

    for p in jepa_model.parameters():
        p.requires_grad = False
    jepa_model.eval()

    train_loader = loaders["train"]
    eval_loader = loaders.get("val") or loaders.get("test") or train_loader

    train_batches, _, _, _, _ = extract_visit_pairs_and_latents(
        jepa_model, trainer.forward_modality_batch, train_loader, modality, device
    )
    eval_batches, z_curr, z_pred, z_true, dt_days = extract_visit_pairs_and_latents(
        jepa_model, trainer.forward_modality_batch, eval_loader, modality, device
    )

    reports: list[LeaderboardReport] = []

    # --- Task 2: Longitudinal Latent Prediction ---
    if z_curr.shape[0] >= 2:
        long_report = evaluate_longitudinal_latent_predictions(
            z_current=z_curr,
            z_pred_future=z_pred,
            z_true_future=z_true,
            delta_days=dt_days,
            modality=modality,
        )
        reports.append(long_report)
        print("\n" + long_report.format_markdown_table())
    else:
        print(
            f"\n[LEADERBOARD] Skipping Task 2 longitudinal pairs for static/single-visit `{modality}` cohort."
        )

    # --- Task 1: Stage-2 CVAE Training & Synthetic Data Evaluation ---
    if train_batches and eval_batches:
        sample_p, _ = train_batches[0]
        cvae = build_cvae_for_modality(modality, sample_p, jepa_dim=embed_dim).to(
            device
        )
        opt = torch.optim.AdamW(cvae.parameters(), lr=args.cvae_lr, weight_decay=1e-4)

        print(
            f"\n[CVAE] Fitting post-hoc `{modality}` CVAE on frozen JEPA latents ({args.cvae_epochs} epochs)..."
        )
        cvae.train()
        for ep in range(1, args.cvae_epochs + 1):
            ep_loss = 0.0
            for raw_p, z_lat in train_batches:
                opt.zero_grad(set_to_none=True)
                out = cvae.forward_elbo(raw_p, z_lat)
                out.loss.backward()
                opt.step()
                ep_loss += float(out.loss.item())
            if ep == 1 or ep % 5 == 0 or ep == args.cvae_epochs:
                print(
                    f"  [CVAE Epoch {ep:02d}/{args.cvae_epochs:02d}] elbo_loss={ep_loss / len(train_batches):.4f}"
                )

        cvae.eval()
        real_tr_feats = torch.cat(
            [flatten_modality_for_metrics(modality, p) for p, _ in train_batches], dim=0
        )
        real_ev_feats = torch.cat(
            [flatten_modality_for_metrics(modality, p) for p, _ in eval_batches], dim=0
        )
        syn_ev_feats = torch.cat(
            [
                flatten_modality_for_metrics(modality, cvae.sample(z_lat))
                for _, z_lat in eval_batches
            ],
            dim=0,
        )

        # Use L2 norm of frozen JEPA latent (or first principal axis) as intrinsic biological target for TSTR check
        tr_z_norm = torch.cat([z.mean(dim=-1) for _, z in train_batches], dim=0)
        ev_z_norm = torch.cat([z.mean(dim=-1) for _, z in eval_batches], dim=0)

        syn_report = evaluate_synthetic_generation(
            real_train_features=real_tr_feats,
            real_holdout_features=real_ev_feats,
            synthetic_features=syn_ev_feats,
            modality=modality,
            real_train_targets=tr_z_norm,
            real_holdout_targets=ev_z_norm,
            synthetic_targets=ev_z_norm,
        )
        reports.append(syn_report)
        print("\n" + syn_report.format_markdown_table())

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    combined = {
        "config": str(args.config),
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "modality": modality,
        "reports": [
            {"task": r.task_name, "metrics": r.metrics, "horizons": r.horizon_breakdown}
            for r in reports
        ],
    }
    args.out_json.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print(f"\n[LEADERBOARD] Saved JSON summary -> {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
