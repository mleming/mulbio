#!/usr/bin/env python3
"""
scripts/export_mlflow_public.py

Queries the authenticated Cloud Run MLflow server and writes a sanitized,
DUA-safe static JSON payload for GitHub Pages (`web/data/runs.json`).

This feed is *enrichment*: the published site renders from the committed
artifacts under `web/data/stages/` whether or not the tracking server is
reachable. When this export is absent the experiments dashboard says so rather
than substituting placeholder numbers.

Sanitization is allowlist-based in both directions:
  - experiments must match `EXPERIMENT_PREFIXES` (override with MULBIO_PUBLIC_EXPERIMENTS)
  - runs tagged `private=true` are skipped outright
  - params and metrics must match the allowlists below, so a new metric is
    invisible until it is deliberately published

Params are matched on their final dotted segment, because `mulbio-train` logs a
flattened config (`training.lr`, `model.embed_dim`) while `submit_job.py` logs
bare names (`lr`, `latent_dim`).

Usage:
    MLFLOW_TRACKING_URI=... MLFLOW_TRACKING_USERNAME=... MLFLOW_TRACKING_PASSWORD=... \
        python3 scripts/export_mlflow_public.py [--out web/data/runs.json] [--max-runs 100]
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Experiments whose names match any of these glob patterns are eligible for export.
# `mulbio-train` names experiments after the config stem (`adni_im`, `mulbio_toy_smoke_gen`)
# and `submit_job.py` uses `mulbio_smoke_e2e`, so match on the project prefix plus the
# cohort/config names actually in `configs/`.
DEFAULT_EXPERIMENT_PATTERNS = (
    "mulbio*",
    "*_im",
    "*_gen",
    "*_ehr_tab",
    "*_ehr_txt",
    "*_jepa",
    "pooled_*",
)

# Allowed param leaf names (matched against the final dotted segment).
ALLOWED_PARAM_LEAVES = {
    "model_arch",
    "modalities",
    "modality",
    "resolved_device",
    "device",
    "mode",
    "embed_dim",
    "latent_dim",
    "num_heads",
    "depth",
    "predictor_depth",
    "patch_size",
    "block_size",
    "ntv3_dim",
    "vocab_size",
    "in_channels",
    "lr",
    "weight_decay",
    "epochs",
    "batch_size",
    "mask_ratio",
    "ema_momentum",
    "jepa_ema",
    "grad_clip_norm",
    "seed",
    "num_workers",
    "amp",
    "num_trainable_params",
    "train_size",
    "val_size",
    "heads",
    "tier3_cohorts",
    "visit_window_days",
    "sample_unit",
}

# Allowed metric names: exact matches plus prefix families.
ALLOWED_METRIC_NAMES = {
    "train_loss",
    "val_loss",
    "epoch_loss",
    "epoch_seconds",
    "embedding_std",
    "grad_norm",
    "ema_momentum",
    "lr",
    "stage2_fusion_loss",
    "stage3_cvae_loss",
    "latent_age_plus_0_max_diff",
    "age_plus_0_identity_mse",
    "c_index",
    "brier_score",
    "synth_r2",
    "synth_ssim",
    "val_vicreg_loss",
    "val_latent_mse",
}
ALLOWED_METRIC_PREFIXES = ("stage1_", "stage2_", "stage3_", "lb.")

# Metrics worth fetching full step history for (the dashboard charts these).
CURVE_METRIC_NAMES = {
    "train_loss",
    "val_loss",
    "epoch_loss",
    "embedding_std",
    "grad_norm",
    "c_index",
}

MAX_CURVE_POINTS = 200


def experiment_patterns() -> tuple[str, ...]:
    raw = os.environ.get("MULBIO_PUBLIC_EXPERIMENTS", "").strip()
    if raw:
        return tuple(p.strip() for p in raw.split(",") if p.strip())
    return DEFAULT_EXPERIMENT_PATTERNS


def is_public_experiment(name: str, patterns: tuple[str, ...]) -> bool:
    lowered = name.lower()
    return any(fnmatch.fnmatch(lowered, pat.lower()) for pat in patterns)


def is_allowed_metric(key: str) -> bool:
    return key in ALLOWED_METRIC_NAMES or key.startswith(ALLOWED_METRIC_PREFIXES)


def is_allowed_param(key: str) -> bool:
    return key.rsplit(".", 1)[-1] in ALLOWED_PARAM_LEAVES


def export_public_runs(out_path: Path, max_runs: int = 100) -> int:
    """Write the sanitized run feed. Returns the number of runs exported."""
    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI is not set. Export the tracking variables, or skip this "
            "step -- the site renders from web/data/stages/ without it."
        )

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    patterns = experiment_patterns()

    all_experiments = client.search_experiments()
    selected = [e for e in all_experiments if is_public_experiment(e.name, patterns)]
    skipped = [e.name for e in all_experiments if e not in selected]
    print(
        f"Matched {len(selected)}/{len(all_experiments)} experiment(s) against {patterns}"
    )
    if skipped:
        print(
            f"  Not published: {', '.join(sorted(skipped)[:10])}{' ...' if len(skipped) > 10 else ''}"
        )

    exported_experiments: list[dict[str, object]] = []
    total_runs = 0

    for exp in sorted(selected, key=lambda e: e.name):
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=max_runs,
        )

        clean_runs: list[dict[str, object]] = []
        for run in runs:
            if run.data.tags.get("private", "").lower() == "true":
                continue

            params = {k: v for k, v in run.data.params.items() if is_allowed_param(k)}
            metrics = {
                k: round(float(v), 6)
                for k, v in run.data.metrics.items()
                if is_allowed_metric(k)
            }
            if not metrics:
                continue
            tags = {k: v[:12] for k, v in run.data.tags.items() if k == "git.commit"}

            curves: dict[str, list[dict[str, float | int]]] = {}
            for m_key in CURVE_METRIC_NAMES & metrics.keys():
                history = client.get_metric_history(run.info.run_id, m_key)
                if len(history) < 2:
                    continue
                stride = max(1, len(history) // MAX_CURVE_POINTS)
                curves[m_key] = [
                    {"step": int(pt.step), "value": round(float(pt.value), 6)}
                    for pt in history[::stride]
                ]

            clean_runs.append(
                {
                    "run_id": run.info.run_id[:8],
                    "run_name": run.info.run_name or run.info.run_id[:8],
                    "started_at": datetime.fromtimestamp(
                        run.info.start_time / 1000.0, tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%M UTC"),
                    "duration_min": round(
                        (
                            (run.info.end_time or run.info.start_time)
                            - run.info.start_time
                        )
                        / 60000.0,
                        1,
                    ),
                    "params": params,
                    "metrics": metrics,
                    "tags": tags,
                    "curves": curves,
                }
            )

        if not clean_runs:
            print(f"  {exp.name}: no publishable finished runs")
            continue
        total_runs += len(clean_runs)
        print(f"  {exp.name}: {len(clean_runs)} run(s)")
        exported_experiments.append(
            {
                "experiment_name": exp.name,
                "run_count": len(clean_runs),
                "runs": clean_runs,
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source": "mlflow",
        "experiments": exported_experiments,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported {len(exported_experiments)} experiment(s), {total_runs} run(s) to {out_path}"
    )
    return total_runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="export_mlflow_public.py")
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "web" / "data" / "runs.json"
    )
    parser.add_argument("--max-runs", type=int, default=100)
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Exit 0 even when no runs match (used by CI, which treats this step as optional).",
    )
    args = parser.parse_args(argv)

    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    try:
        n = export_public_runs(out_path, max_runs=args.max_runs)
    except Exception as exc:  # noqa: BLE001 - CI treats the whole step as best-effort
        print(f"MLflow export failed: {exc}", file=sys.stderr)
        return 0 if args.allow_empty else 1
    if n == 0 and not args.allow_empty:
        print("No publishable runs found.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
