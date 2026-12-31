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

# stdlib-only, like `_env` above, so `--validate-only` keeps working in the Pages
# deploy job without the render stack installed.
from mulbio.stage_config import StageConfigError, apply_stage_config  # noqa: E402

# Stage 5 renders a results folder and nothing else: no model, no tensors, no torch.
# That is the point of the split -- a program with no way to compute a number cannot
# publish one it invented -- and it also means the Pages deploy job can run this with
# only the standard library plus whatever the figure helpers below need.

RESULTS_SCHEMA_VERSION = "1.0"
SCHEMA_VERSION = "1.0"

MODELS_DIR_NAME = "models"

MODELS_INDEX_NAME = "models.json"

MODELS_SCHEMA_VERSION = 1

_SLUG_OK = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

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
            ["git", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return out.stdout.strip()
    except OSError:
        return ""


def build_provenance(source: str, seed: int, device: str) -> Provenance:
    """Provenance for a render. `device` is whatever stage 4 measured on, as a string.

    The torch version is recorded only if torch happens to be importable. Stage 5 does
    not need it, and the authoritative record is the one stage 4 wrote into the results
    folder from the machine that actually ran the model.
    """
    try:
        from mulbio import __version__ as mulbio_version
    except ImportError:
        mulbio_version = "0.0.0"
    try:
        import torch

        torch_version = str(torch.__version__)
    except ImportError:
        torch_version = "not installed (stage 5 does not need it)"
    return Provenance(
        source=source,
        git_commit=_git("rev-parse", "--short", "HEAD") or "unknown",
        git_dirty=bool(_git("status", "--porcelain")),
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        seed=seed,
        device=str(device),
        torch_version=torch_version,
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


def headline_for(stage_id: str, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    if metrics.get("source") == "tier3_real" and stage_id == "stage1_jepa":
        head: list[dict[str, Any]] = []
        for mod, entry in sorted(metrics["per_modality"].items()):
            if entry.get("available") and entry.get("r2_vs_ema_target") is not None:
                head.append(
                    {
                        "label": f"{mod} R2 vs EMA target",
                        "value": entry["r2_vs_ema_target"],
                    }
                )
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
            head.append(
                {
                    "label": "identity at dt=0",
                    "value": rollout["identity_at_zero"].get("value"),
                }
            )
        if metrics["checkpoint"].get("final_loss") is not None:
            head.append(
                {
                    "label": "stage-2 final loss",
                    "value": metrics["checkpoint"]["final_loss"],
                }
            )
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
            head.append(
                {"label": f"best readout R2 ({best[0]})", "value": best[1]["r2"]}
            )
        head.append(
            {"label": "unavailable", "value": len(metrics.get("unavailable", {}))}
        )
        return head
    if stage_id == "stage5_benchmarks":
        by_name = {b["name"]: b for b in metrics["benchmarks"]}
        picks = ("sex_auroc", "site_accuracy", "brain_age_mae")
        return [
            {
                "label": by_name[k]["name"].replace("_", " "),
                "value": by_name[k]["value"],
            }
            for k in picks
            if k in by_name and by_name[k]["value"] is not None
        ]
    if stage_id == "stage1_jepa":
        return [
            {"label": "im final loss", "value": metrics["final_loss"]["im"]},
            {"label": "gen final loss", "value": metrics["final_loss"]["gen"]},
            {
                "label": "R² vs EMA target",
                "value": metrics["latent_prediction"]["r2_vs_ema_target"],
            },
        ]
    if stage_id == "stage2_fusion":
        return [
            {"label": "fusion loss", "value": metrics["fusion_loss"]},
            {"label": "modalities", "value": len(metrics["modalities"])},
            {
                "label": "D_M at Δt=0",
                "value": metrics["rollout"]["mahalanobis_distance"][0],
            },
        ]
    if stage_id == "stage3_decoders":
        return [
            {"label": "ELBO", "value": metrics["elbo_loss"]},
            {"label": "age+0 voxel MSE", "value": metrics["age_identity"]["voxel_mse"]},
            {"label": "recon MSE", "value": metrics["reconstruction_mse"]},
        ]
    best_var = max(
        metrics["crossmodal_r2"]["fused"].items(), key=lambda kv: kv[1]["r2"]
    )
    return [
        {"label": "C-index", "value": metrics["survival"]["c_index"]},
        {
            "label": "SSIM (median)",
            "value": metrics["image_reconstruction"]["ssim_median"],
        },
        {"label": f"best readout R² ({best_var[0]})", "value": best_var[1]["r2"]},
        {"label": "held-out subjects", "value": metrics["split"]["n_test"]},
    ]


def write_stage(out_root: Path, stage_id: str, built: dict[str, Any]) -> dict[str, Any]:
    stage_dir = out_root / "stages" / stage_id
    stage_dir.mkdir(parents=True, exist_ok=True)
    metrics = built["metrics"]
    (stage_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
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

        spec_path = (
            REPO_ROOT
            / "datasets"
            / cohort
            / "2_preprocessed"
            / "ehr_tab_feature_spec.json"
        )
        resolved = None
        if spec_path.is_file():
            try:
                resolved = int(
                    json.loads(spec_path.read_text(encoding="utf-8")).get(
                        "num_features", 0
                    )
                )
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
        split_file = (
            REPO_ROOT / "datasets" / cohort / "3_tensor" / f"splits_seed{seed}.json"
        )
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
                    entry["note"] = (
                        "cohort publishes no split; a local split is the only option"
                    )
        per_cohort[cohort] = entry

    comparable = sorted(c for c, e in per_cohort.items() if e["comparable"])
    return {
        "seed": seed,
        "cohorts": per_cohort,
        "any_comparable": bool(comparable),
        "comparable_cohorts": comparable,
    }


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
            metrics = json.loads(
                (out_root / stage["metrics_path"]).read_text(encoding="utf-8")
            )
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
            (
                s.get("headline", [])
                for s in stages
                if s.get("id") == "stage5_benchmarks"
            ),
            [],
        ),
        "benchmarks": _compare_rows(stages, model_root),
    }

    models = [
        m for m in index["models"] if isinstance(m, dict) and m.get("id") != model_id
    ]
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
    return (
        index
        if isinstance(index, dict) and isinstance(index.get("models"), list)
        else None
    )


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
                    problems.append(
                        f"stage '{sid}' references missing asset: {sibling}"
                    )
    return problems


# ---------------------------------------------------------------------------

PAGES_EXTRA = '-e ".[pages]"'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_pages_assets.py",
        description="Render web/data/: per-stage metrics, figures and a manifest for GitHub Pages.",
    )
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "web" / "data")
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        help=(
            "Results folder written by scripts/run_stage4_eval.py, e.g. results/<model-id>. "
            "Required unless --validate-only. This program renders what is in that folder "
            "and has no way to produce a number of its own."
        ),
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check an existing manifest and exit.",
    )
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
        argv = apply_stage_config(
            parser, list(sys.argv[1:] if argv is None else argv), stage="4/5"
        )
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
                f"    python3 scripts/build_pages_assets.py --model-id {mid}"
                for mid in registered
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
                commit = str(
                    (entry.get("provenance") or {}).get("git_commit") or "unknown"
                )
                by_commit.setdefault(commit, []).append(str(entry.get("id")))
            if len(by_commit) > 1:
                detail = "; ".join(
                    f"{commit}: {', '.join(sorted(ids))}"
                    for commit, ids in sorted(by_commit.items())
                )
                print(
                    f"[NOTE] models were built from {len(by_commit)} different commits "
                    f"({detail}). Rebuild any that should match the others.",
                    file=sys.stderr,
                )
        for p in problems:
            print(f"[INVALID] {p}", file=sys.stderr)
        print(
            "[VALID] manifest and assets agree."
            if not problems
            else f"[INVALID] {len(problems)} problem(s)."
        )
        return 1 if problems else 0

    if args.results is None:
        print(
            "[ERROR] --results is required. Stage 5 renders a results folder; it loads no\n"
            "        model and reads no tensors, so it cannot produce numbers itself.\n"
            "        Produce one first:\n"
            "          python3 scripts/run_stage4_eval.py --head-ckpts im=<ckpt> ... --out results",
            file=sys.stderr,
        )
        return 2

    results_dir = Path(args.results)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    index_path = results_dir / "index.json"
    if not index_path.is_file():
        print(
            f"[ERROR] no index.json in {_shown(results_dir)}; that is not a stage-4 results folder.",
            file=sys.stderr,
        )
        return 2
    try:
        results_index = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"[ERROR] {_shown(index_path)} is not valid JSON: {exc}", file=sys.stderr)
        return 2

    found = str(results_index.get("schema_version") or "")
    if found != RESULTS_SCHEMA_VERSION:
        print(
            f"[ERROR] {_shown(index_path)} is schema {found or '(none)'}, this renderer reads "
            f"{RESULTS_SCHEMA_VERSION}. Re-run stage 4 rather than rendering a layout it did not write.",
            file=sys.stderr,
        )
        return 2
    if results_index.get("source") != "tier3_real":
        print(
            f"[ERROR] {_shown(index_path)} records source={results_index.get('source')!r}. "
            "Only measured results are publishable.",
            file=sys.stderr,
        )
        return 2

    prov = build_provenance("tier3_real", int(results_index.get("seed", 0) or 0), "n/a")
    prov.tier3_cohorts = sorted(
        (results_index.get("provenance") or {}).get("cohorts") or {}
    )
    for key in ("git_commit", "git_branch", "generated_at"):
        if results_index.get(key):
            setattr(prov, key, results_index[key])

    print(
        f"[BUILD] out={_shown(out_root)} results={_shown(results_dir)} "
        f"model={results_index.get('model_id')}"
    )

    batteries: dict[str, str] = dict(results_index.get("batteries") or {})
    if not batteries:
        print(f"[ERROR] {_shown(index_path)} lists no batteries.", file=sys.stderr)
        return 2

    stages = []
    for battery_id, filename in batteries.items():
        metrics_path = results_dir / filename
        if not metrics_path.is_file():
            print(
                f"[ERROR] {_shown(index_path)} lists {filename!r}, which is not in the folder.",
                file=sys.stderr,
            )
            return 2
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        stages.append(
            write_stage(
                out_root, battery_id, {"metrics": metrics, "figures": [], "charts": []}
            )
        )

    composition = {
        "source": "tier3_real",
        "availability": results_index.get("cohort") or {},
        "provenance": results_index.get("provenance") or {},
        "checkpoints": results_index.get("checkpoints") or {},
    }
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
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[BUILD] Wrote {_shown(out_root / 'manifest.json')}")

    if model_id:
        index_path = update_models_index(
            data_root,
            model_id,
            args.model_label or model_id,
            manifest,
            stages,
            out_root,
            make_default=args.make_default,
        )
        index = read_models_index(data_root) or {}
        names = ", ".join(str(m.get("id")) for m in index.get("models", []))
        print(
            f"[BUILD] Registered '{model_id}' in {_shown(index_path)} (models: {names})"
        )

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
