#!/usr/bin/env python3
"""
Top-level MulBio JEPA trainer driven by a JSON configuration file, with optional
MLflow experiment tracking (experiment name automatically set to the config stem,
e.g. `python trainer.py example1.json` -> MLflow experiment `"example1"`).

Usage:
    python trainer.py example1.json
    python trainer.py configs/ehr_mimic.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from safetensors.torch import save_file as _save_safetensors  # type: ignore[import-not-found]

    _HAS_SAFETENSORS = True
except ImportError:
    _save_safetensors = None
    _HAS_SAFETENSORS = False


def save_checkpoint(model: torch.nn.Module, stem_path: Path) -> Path:
    """Save model weights as `.safetensors` when installed, falling back to `.pt`."""
    if _HAS_SAFETENSORS and _save_safetensors is not None:
        out = stem_path.with_suffix(".safetensors")
        _save_safetensors(model.state_dict(), str(out))
        return out
    out = stem_path.with_suffix(".pt")
    torch.save(model.state_dict(), out)
    return out

# Allow running `python trainer.py <config.json>` directly from repo root even without `pip install -e .`
REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mulbio.data.preprocessed import ModalityCode, PreprocessedDirectoryDataset  # noqa: E402
from mulbio.models.ehr_jepa import EHRJEPA  # noqa: E402
from mulbio.models.genomic_jepa import GenomicJEPA  # noqa: E402
from mulbio.models.imaging_jepa import ImagingJEPA  # noqa: E402
from mulbio.training.loops import cosine_ema_momentum  # noqa: E402

try:
    import mlflow  # type: ignore[import-not-found]

    _HAS_MLFLOW = True
except ImportError:
    mlflow = None
    _HAS_MLFLOW = False


def setup_logger(log_file: Path | None = None) -> logging.Logger:
    """Configure console (and optional file) logging."""
    logger = logging.getLogger("mulbio.trainer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    """Select `"cuda"`, `"mps"`, or `"cpu"` when `requested="auto"`."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def flatten_config(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested JSON config keys (`model.embed_dim`, `training.lr`) for MLflow param logging."""
    flat: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(flatten_config(v, prefix=key))
        elif isinstance(v, list):
            flat[key] = ",".join(str(x) for x in v)
        else:
            flat[key] = v
    return flat


class SyntheticSmokeDataset(Dataset[dict[str, torch.Tensor]]):
    """Fallback synthetic dataset when `data.allow_synthetic_fallback` is enabled and no local shards exist."""

    def __init__(
        self,
        modality: ModalityCode,
        num_samples: int = 32,
        genomic_window_size: int = 1024,
        patch_dim: int = 512,
        num_patches: int = 64,
        ehr_max_events: int = 128,
        vocab_size: int = 4096,
    ) -> None:
        self.modality = modality
        self.num_samples = num_samples
        self.genomic_window_size = genomic_window_size
        self.patch_dim = patch_dim
        self.num_patches = num_patches
        self.ehr_max_events = ehr_max_events
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(10_000 + idx)
        if self.modality == "gen":
            steps = torch.randint(10, 300, (self.genomic_window_size,), generator=g, dtype=torch.long)
            return {
                "positions": torch.cumsum(steps, dim=0),
                "dosages": torch.randint(0, 3, (self.genomic_window_size,), generator=g).float(),
            }
        if self.modality == "im":
            return {
                "patches": torch.randn((self.num_patches, self.patch_dim), generator=g, dtype=torch.float32),
            }
        return {
            "code_ids": torch.randint(1, self.vocab_size, (self.ehr_max_events,), generator=g, dtype=torch.long),
            "values": torch.randn((self.ehr_max_events,), generator=g, dtype=torch.float32),
            "timestamps": torch.linspace(0.0, 72.0, self.ehr_max_events, dtype=torch.float32),
        }


def build_model(modality: ModalityCode, model_cfg: dict[str, Any]) -> torch.nn.Module:
    """Instantiate GenomicJEPA, ImagingJEPA, or EHRJEPA from the `model` JSON section."""
    embed_dim = int(model_cfg.get("embed_dim", 256))
    num_heads = int(model_cfg.get("num_heads", 4))
    depth = int(model_cfg.get("depth", 3))

    if modality == "gen":
        return GenomicJEPA(
            embed_dim=embed_dim,
            block_size=int(model_cfg.get("block_size", 64)),
            num_heads=num_heads,
            depth=depth,
        )
    if modality == "im":
        return ImagingJEPA(
            in_channels=int(model_cfg.get("in_channels", 1)),
            patch_size=int(model_cfg.get("patch_size", 8)),
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
        )
    if modality == "ehr":
        return EHRJEPA(
            vocab_size=int(model_cfg.get("vocab_size", 4096)),
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
        )
    raise ValueError(f"Unsupported modality '{modality}'. Expected one of: 'gen', 'im', 'ehr'.")


def build_dataset(
    modality: ModalityCode,
    data_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    logger: logging.Logger,
) -> Dataset[Any]:
    """Build `PreprocessedDirectoryDataset`, falling back to synthetic data only if explicitly enabled."""
    preprocessed_root = Path(data_cfg.get("preprocessed_root", "data/preprocessed"))
    datasets = data_cfg.get("datasets")  # e.g. ["1000_genomes"] or ["mimic_iv", "eicu"]
    genomic_window_size = int(data_cfg.get("genomic_window_size", 1024))
    ehr_max_events = int(data_cfg.get("ehr_max_events", 128))

    ds = PreprocessedDirectoryDataset(
        modality=modality,
        preprocessed_root=preprocessed_root,
        datasets=datasets,
        genomic_window_size=genomic_window_size,
        ehr_max_events=ehr_max_events,
    )

    if len(ds) > 0:
        logger.info(
            "Discovered %d preprocessed '%s' subject(s) in %s (datasets=%s)",
            len(ds),
            modality,
            preprocessed_root,
            datasets or "ALL",
        )
        return ds

    if bool(data_cfg.get("allow_synthetic_fallback", False)):
        n_syn = int(data_cfg.get("synthetic_num_samples", 32))
        patch_size = int(model_cfg.get("patch_size", 8))
        in_ch = int(model_cfg.get("in_channels", 1))
        grid_size = int(data_cfg.get("grid_size", 64))
        num_patches = max(8, (grid_size // patch_size) ** 3)
        logger.warning(
            "No preprocessed subjects found in %s for modality='%s' (datasets=%s). "
            "Using SyntheticSmokeDataset (%d samples) because allow_synthetic_fallback=true.",
            preprocessed_root,
            modality,
            datasets,
            n_syn,
        )
        return SyntheticSmokeDataset(
            modality=modality,
            num_samples=n_syn,
            genomic_window_size=genomic_window_size,
            patch_dim=in_ch * (patch_size**3),
            num_patches=num_patches,
            ehr_max_events=ehr_max_events,
            vocab_size=int(model_cfg.get("vocab_size", 4096)),
        )

    raise FileNotFoundError(
        f"No preprocessed subjects found under '{preprocessed_root}/{modality}' for datasets={datasets}. "
        f"Run the cohort download.py & preprocess.py scripts first, or set "
        f'"allow_synthetic_fallback": true in your config JSON to run a smoke test.'
    )


def forward_modality_batch(
    modality: ModalityCode,
    model: torch.nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    mask_ratio: float,
):
    """Route a batch dictionary to the matching JEPA `forward_jepa` signature."""
    if modality == "gen":
        pos = batch["positions"].to(device, non_blocking=True)
        dos = batch["dosages"].to(device, non_blocking=True)
        return model.forward_jepa(pos, dos, mask_ratio=mask_ratio)  # type: ignore[operator]
    if modality == "im":
        patches = batch["patches"].to(device, non_blocking=True)
        return model.forward_jepa(patches, mask_ratio=mask_ratio)  # type: ignore[operator]
    codes = batch["code_ids"].to(device, non_blocking=True)
    vals = batch["values"].to(device, non_blocking=True)
    times = batch["timestamps"].to(device, non_blocking=True)
    return model.forward_jepa(codes, vals, times, forecast_horizon_ratio=mask_ratio)  # type: ignore[operator]


def train_from_config(config_path: Path) -> Path:
    """Run a full MulBio JEPA training job defined by `config_path` and return the final checkpoint path."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    experiment_name = config_path.stem  # e.g. "example1.json" -> "example1"

    model_cfg: dict[str, Any] = cfg.get("model", {})
    data_cfg: dict[str, Any] = cfg.get("data", {})
    train_cfg: dict[str, Any] = cfg.get("training", {})
    mlflow_cfg: dict[str, Any] = cfg.get("mlflow", {})

    modality: ModalityCode = model_cfg.get("modality", "gen")
    output_dir = Path(train_cfg.get("output_dir", f"checkpoints/{experiment_name}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(output_dir / "train.log")
    logger.info("Loaded config '%s' -> experiment='%s'", config_path, experiment_name)

    seed = int(train_cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(str(train_cfg.get("device", "auto")))
    logger.info("Using device: %s | Modality: %s", device, modality)

    dataset = build_dataset(modality, data_cfg, model_cfg, logger)
    batch_size = int(train_cfg.get("batch_size", 8))
    num_workers = int(train_cfg.get("num_workers", 0))
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(dataset) > batch_size),
    )

    model = build_model(modality, model_cfg).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable_params)
    logger.info("Initialized %s (%s trainable parameters)", model.__class__.__name__, f"{num_trainable:,}")

    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    epochs = int(train_cfg.get("epochs", 5))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    base_ema = float(train_cfg.get("ema_momentum", 0.996))
    mask_ratio = float(train_cfg.get("mask_ratio", 0.25))
    log_every = max(1, int(train_cfg.get("log_every_steps", 5)))
    save_every = max(1, int(train_cfg.get("save_every_epochs", 1)))
    use_amp = bool(train_cfg.get("amp", True)) and (device.type == "cuda")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_amp)
    )

    # Optional MLflow setup: experiment name is strictly derived from config_path.stem
    mlflow_enabled = bool(mlflow_cfg.get("enabled", True))
    use_mlflow = False
    if mlflow_enabled:
        if _HAS_MLFLOW:
            tracking_uri = mlflow_cfg.get("tracking_uri")
            if tracking_uri:
                mlflow.set_tracking_uri(str(tracking_uri))
            mlflow.set_experiment(experiment_name)
            use_mlflow = True
            logger.info(
                "MLflow logging ENABLED -> experiment='%s' (uri=%s)",
                experiment_name,
                mlflow.get_tracking_uri(),
            )
        else:
            logger.warning(
                "MLflow is enabled in '%s', but `mlflow` is not installed. "
                "Continuing with local console/file logging (`pip install mlflow` to enable).",
                config_path.name,
            )
    else:
        logger.info("MLflow logging disabled via config (`mlflow.enabled = false`).")

    run_name = mlflow_cfg.get("run_name") or f"{modality}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_ctx = mlflow.start_run(run_name=run_name) if use_mlflow else nullcontext()

    global_step = 0
    best_loss = math.inf
    final_ckpt_stem = output_dir / "model_final"

    with run_ctx:
        if use_mlflow:
            mlflow.log_params(flatten_config(cfg))
            mlflow.log_param("num_trainable_params", num_trainable)
            mlflow.log_param("resolved_device", str(device))
            mlflow.log_param("dataset_size", len(dataset))
            mlflow.log_artifact(str(config_path))

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss_sum = 0.0
            epoch_batches = 0
            t0 = time.time()

            for batch in loader:
                global_step += 1
                optimizer.zero_grad(set_to_none=True)

                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    out = forward_modality_batch(modality, model, batch, device=device, mask_ratio=mask_ratio)
                    loss = out.loss

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip).item())
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                ema_m = cosine_ema_momentum(global_step, total_steps, base_momentum=base_ema)
                model.step_ema(momentum=ema_m)  # type: ignore[operator]

                loss_val = float(loss.detach().cpu().item())
                emb_std = float(out.pooled_embedding.detach().std(dim=0).mean().cpu().item())
                cur_lr = float(scheduler.get_last_lr()[0])

                epoch_loss_sum += loss_val
                epoch_batches += 1

                if global_step % log_every == 0 or global_step == 1:
                    logger.info(
                        "Epoch %d/%d | Step %d/%d | loss=%.5f | emb_std=%.4f | ema=%.5f | lr=%.2e",
                        epoch,
                        epochs,
                        global_step,
                        total_steps,
                        loss_val,
                        emb_std,
                        ema_m,
                        cur_lr,
                    )
                    if use_mlflow:
                        mlflow.log_metrics(
                            {
                                "train_loss": loss_val,
                                "embedding_std": emb_std,
                                "grad_norm": grad_norm,
                                "ema_momentum": ema_m,
                                "lr": cur_lr,
                            },
                            step=global_step,
                        )

            mean_epoch_loss = epoch_loss_sum / max(1, epoch_batches)
            elapsed = time.time() - t0
            logger.info(
                "==> Epoch %d/%d complete in %.1fs | mean_loss=%.5f",
                epoch,
                epochs,
                elapsed,
                mean_epoch_loss,
            )
            if use_mlflow:
                mlflow.log_metrics(
                    {"epoch_loss": mean_epoch_loss, "epoch_seconds": elapsed},
                    step=epoch,
                )

            if mean_epoch_loss < best_loss:
                best_loss = mean_epoch_loss
                save_checkpoint(model, output_dir / "model_best")

            if epoch % save_every == 0 or epoch == epochs:
                save_checkpoint(model, output_dir / f"model_epoch_{epoch:03d}")

        final_ckpt = save_checkpoint(model, final_ckpt_stem)
        resolved_cfg_out = output_dir / "config_resolved.json"
        resolved_cfg_out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        if use_mlflow and bool(mlflow_cfg.get("log_checkpoints", False)):
            mlflow.log_artifact(str(final_ckpt))

        logger.info("Training finished! Best loss=%.5f | Final weights: %s", best_loss, final_ckpt)

    return final_ckpt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="trainer.py",
        description="Train a MulBio JEPA model from a JSON config file with optional MLflow tracking.",
    )
    parser.add_argument(
        "config_file",
        type=Path,
        help="Path to JSON configuration file (e.g., example1.json -> logs MLflow experiment 'example1').",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    train_from_config(args.config_file)
