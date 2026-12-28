#!/usr/bin/env python3
"""
scripts/export_mlflow_public.py

Queries the authenticated Cloud Run MLflow server and writes a sanitized,
DUA-safe static JSON payload for GitHub Pages.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

# Only experiments listed here are exposed publicly
PUBLIC_EXPERIMENTS = [
    "mulbio-pretrain",
    "mulbio-longitudinal-outcomes",
    "mulbio-crossmodal-synth",
]

# Strict allowlists so internal paths, CLI flags, or subject IDs never leak
ALLOWED_PARAMS = {
    "model_arch",
    "modalities",
    "embed_dim",
    "jepa_ema",
    "lr",
    "batch_size",
    "epochs",
    "predictor_depth",
}
ALLOWED_METRICS = {
    "train_loss",
    "val_vicreg_loss",
    "val_latent_mse",
    "c_index",
    "brier_score",
    "synth_r2",
    "synth_ssim",
}
CURVE_METRICS = {"train_loss", "val_vicreg_loss", "c_index"}
ALLOWED_TAGS = {"git.commit"}


def export_public_runs(out_path: Path) -> None:
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    exported_experiments: list[dict[str, object]] = []

    for exp_name in PUBLIC_EXPERIMENTS:
        exp = client.get_experiment_by_name(exp_name)
        if exp is None:
            continue

        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=100,
        )

        clean_runs: list[dict[str, object]] = []
        for run in runs:
            # Optional: skip any run explicitly tagged private="true"
            if run.data.tags.get("private", "").lower() == "true":
                continue

            params = {k: v for k, v in run.data.params.items() if k in ALLOWED_PARAMS}
            metrics = {
                k: round(float(v), 6)
                for k, v in run.data.metrics.items()
                if k in ALLOWED_METRICS
            }
            tags = {k: v[:12] for k, v in run.data.tags.items() if k in ALLOWED_TAGS}

            # Pull downsampled step curves for chartable metrics
            curves: dict[str, list[dict[str, float | int]]] = {}
            for m_key in CURVE_METRICS & metrics.keys():
                history = client.get_metric_history(run.info.run_id, m_key)
                stride = max(1, len(history) // 200)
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
                        ((run.info.end_time or run.info.start_time) - run.info.start_time)
                        / 60000.0,
                        1,
                    ),
                    "params": params,
                    "metrics": metrics,
                    "tags": tags,
                    "curves": curves,
                }
            )

        exported_experiments.append(
            {
                "experiment_name": exp_name,
                "run_count": len(clean_runs),
                "runs": clean_runs,
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "experiments": exported_experiments,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(exported_experiments)} experiment(s) to {out_path}")


if __name__ == "__main__":
    export_public_runs(Path("web/experiments/runs.json"))