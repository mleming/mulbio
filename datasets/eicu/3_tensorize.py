#!/usr/bin/env python3
"""
datasets/eicu/3_tensorize.py

Step 3 (2_preprocessed -> 3_tensor) strictly for `eicu`:
Fits leakage-free empirical z-score statistics (`mean`, `std`) exclusively on
observed values from the deterministic training split (`train_ratio=0.8`) and
compiles `datasets/eicu/2_preprocessed/<sid>/ehr_tab/{static.npz,visits.npz}`
into `weights_only=True` PyTorch `.pt` tensors under:

    datasets/eicu/3_tensor/<subject_id>/ehr_tab/static_ehr_tab.pt
    datasets/eicu/3_tensor/<subject_id>/ehr_tab/<YYYY-MM-DDTHHMM>_d+<NNNNN>_stay<id>_b<idx>.pt
    datasets/eicu/3_tensor/ehr_tab_scaler.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if __package__ in (None, "") and SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from mulbio.data.utils import (
        DiskSpaceError,
        build_tensor_manifest,
        deterministic_train_subset,
        ensure_free_space,
        get_subject_dir,
        get_tier_dir,
        normalize_subject_id,
        resolve_subject_limit,
        save_tensor_atomic,
        sync_tier3_timeline,
    )
    _HAS_MANIFEST_BUILDER = True
except ImportError:
    _HAS_MANIFEST_BUILDER = False

    class DiskSpaceError(RuntimeError):
        pass

    def get_tier_dir(dataset: str, tier: str) -> Path:
        return REPO_ROOT / "datasets" / dataset / tier

    def get_subject_dir(dataset: str, tier: str, sid: str, modality: str) -> Path:
        return get_tier_dir(dataset, tier) / sid / modality

    def normalize_subject_id(raw_sid: str, dataset: str = "eicu") -> str:
        return raw_sid.strip()

    def resolve_subject_limit(max_subjects: int) -> int | None:
        return max_subjects if max_subjects and max_subjects > 0 else None

    def ensure_free_space(target_dir: Path, extra_bytes: int = 0, min_free_gb: float = 20.0) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        if min_free_gb <= 0:
            return
        if shutil.disk_usage(target_dir).free - extra_bytes < int(min_free_gb * (1024**3)):
            raise DiskSpaceError(f"Insufficient disk space in {target_dir} (< {min_free_gb:.1f} GB free).")

    def deterministic_train_subset(
        all_sids: list[str],
        dataset: str,
        seed: int = 42,
        train_ratio: float = 0.8,
        tier_root: Path | str | None = None,
    ) -> set[str]:
        # NOTE: this standalone fallback orders by blake2b with a different key layout than
        # `mulbio.data.utils.deterministic_train_subset`, so the two pick different subjects.
        # Recording the manifest is what keeps either choice out of val/test.
        scored = sorted(
            all_sids,
            key=lambda s: hashlib.blake2b(f"{dataset}:{seed}:{s}".encode("utf-8"), digest_size=8).digest(),
        )
        n_train = max(1, int(round(len(scored) * train_ratio)))
        chosen = set(scored[:n_train])
        if tier_root is not None:
            root = Path(tier_root)
            root.mkdir(parents=True, exist_ok=True)
            payload = {
                "dataset": dataset,
                "seed": int(seed),
                "train_ratio": float(train_ratio),
                "count": len(chosen),
                "fit_subject_ids": sorted(chosen),
            }
            tmp = root / ".tmp_preprocessing_fit_manifest.json"
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp.replace(root / "preprocessing_fit_manifest.json")
        return chosen

    def save_tensor_atomic(payload: dict[str, Any], out_path: Path, min_free_gb: float = 20.0) -> None:
        ensure_free_space(out_path.parent, extra_bytes=4 * (1024**2), min_free_gb=min_free_gb)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.parent / f".tmp_{out_path.name}"
        torch.save(payload, tmp)
        tmp.replace(out_path)

    def sync_tier3_timeline(
        dataset: str, subject_id: str, modality: str, extra_covariates: dict[str, object] | None = None
    ) -> None:
        t2_tl = get_tier_dir(dataset, "2_preprocessed") / subject_id / "subject_timeline.json"
        t3_dir = get_tier_dir(dataset, "3_tensor") / subject_id
        t3_dir.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {}
        if t2_tl.is_file():
            data = json.loads(t2_tl.read_text(encoding="utf-8"))
        data.setdefault("dataset", dataset)
        data.setdefault("subject_id", subject_id)
        mods = set(data.get("modalities") or [])
        mods.add(modality)
        data["modalities"] = sorted(mods)
        if extra_covariates:
            data["static_covariates"] = {**(data.get("static_covariates") or {}), **extra_covariates}
        tmp = t3_dir / ".tmp_subject_timeline.json"
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(t3_dir / "subject_timeline.json")

    def build_tensor_manifest(dataset: str) -> Path:
        return get_tier_dir(dataset, "3_tensor")


DATASET_NAME = "eicu"
MODALITY = "ehr_tab"


def fit_leakage_free_scaler(
    tier2_root: Path,
    train_sids: set[str],
    n_static_total: int,
    n_static_cont: int,
    n_dyn_total: int,
    n_dyn_cont: int,
) -> dict[str, np.ndarray]:
    """Compute per-feature mean/std strictly over observed entries in `train_sids`."""
    st_sum = np.zeros(n_static_total, dtype=np.float64)
    st_sq = np.zeros(n_static_total, dtype=np.float64)
    st_cnt = np.zeros(n_static_total, dtype=np.int64)

    dy_sum = np.zeros(n_dyn_total, dtype=np.float64)
    dy_sq = np.zeros(n_dyn_total, dtype=np.float64)
    dy_cnt = np.zeros(n_dyn_total, dtype=np.int64)

    for sid in sorted(train_sids):
        ehr_dir = tier2_root / sid / MODALITY
        st_file = ehr_dir / "static.npz"
        vi_file = ehr_dir / "visits.npz"
        if st_file.is_file():
            with np.load(st_file) as st_npz:
                sv = st_npz["values"].astype(np.float64)
                sm = st_npz["obs_mask"].astype(bool) & np.isfinite(sv)
                st_sum[sm] += sv[sm]
                st_sq[sm] += sv[sm] ** 2
                st_cnt[sm] += 1
        if vi_file.is_file():
            with np.load(vi_file) as vi_npz:
                vv = vi_npz["values"].astype(np.float64)
                vm = vi_npz["obs_mask"].astype(bool) & np.isfinite(vv)
                vv_clean = np.where(vm, vv, 0.0)
                dy_sum += vv_clean.sum(axis=0)
                dy_sq += (vv_clean ** 2).sum(axis=0)
                dy_cnt += vm.sum(axis=0)

    st_mean = np.zeros(n_static_total, dtype=np.float32)
    st_std = np.ones(n_static_total, dtype=np.float32)
    for j in range(n_static_cont):
        if st_cnt[j] > 0:
            mean_j = st_sum[j] / st_cnt[j]
            var_j = max(0.0, (st_sq[j] / st_cnt[j]) - (mean_j ** 2))
            st_mean[j] = float(mean_j)
            st_std[j] = float(max(math.sqrt(var_j), 1e-3)) if var_j > 1e-6 else 1.0

    dy_mean = np.zeros(n_dyn_total, dtype=np.float32)
    dy_std = np.ones(n_dyn_total, dtype=np.float32)
    for j in range(n_dyn_cont):
        if dy_cnt[j] > 0:
            mean_j = dy_sum[j] / dy_cnt[j]
            var_j = max(0.0, (dy_sq[j] / dy_cnt[j]) - (mean_j ** 2))
            dy_mean[j] = float(mean_j)
            dy_std[j] = float(max(math.sqrt(var_j), 1e-3)) if var_j > 1e-6 else 1.0

    return {
        "static_mean": st_mean,
        "static_std": st_std,
        "dynamic_mean": dy_mean,
        "dynamic_std": dy_std,
    }


def _standardize_matrix(
    raw_vals: np.ndarray,
    obs_mask: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    z_clip: float,
    n_cont: int,
) -> np.ndarray:
    """Z-score continuous columns where observed, clip extreme z-outliers, and zero-fill missing cells."""
    clean = np.where(obs_mask & np.isfinite(raw_vals), raw_vals, 0.0).astype(np.float32)
    out = np.zeros_like(clean, dtype=np.float32)
    if clean.ndim == 1:
        z_cont = (clean[:n_cont] - mean[:n_cont]) / std[:n_cont]
        out[:n_cont] = np.where(obs_mask[:n_cont], np.clip(z_cont, -z_clip, z_clip), 0.0)
        out[n_cont:] = np.where(obs_mask[n_cont:], clean[n_cont:], 0.0)
    else:
        z_cont = (clean[:, :n_cont] - mean[None, :n_cont]) / std[None, :n_cont]
        out[:, :n_cont] = np.where(obs_mask[:, :n_cont], np.clip(z_cont, -z_clip, z_clip), 0.0)
        out[:, n_cont:] = np.where(obs_mask[:, n_cont:], clean[:, n_cont:], 0.0)
    return out


def _format_temporal_prefix(acq_iso: str, days_val: float) -> str:
    date_part = acq_iso[:10]
    hhmm = acq_iso[11:13] + acq_iso[14:16] if len(acq_iso) >= 16 else "0000"
    day_int = int(round(days_val))
    sign = "+" if day_int >= 0 else "-"
    return f"{date_part}T{hhmm}_d{sign}{abs(day_int):05d}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="eICU-CRD Step 3 (2_preprocessed -> 3_tensor/<sid>/ehr_tab/*.pt)."
    )
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--shard-mode",
        choices=["bin", "stay"],
        default="bin",
        help="`bin` writes one `.pt` event per clinical window; `stay` writes one `(T_stay, F)` `.pt` per ICU stay.",
    )
    parser.add_argument("--z-clip", type=float, default=10.0)
    parser.add_argument("--rebuild-scaler", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
    tier3_root = get_tier_dir(DATASET_NAME, "3_tensor")

    schema_path = tier2_root / "ehr_tab_schema.json"
    if not tier2_root.is_dir() or not schema_path.is_file():
        sys.exit(
            f"Error: {schema_path} not found. Run `python3 datasets/eicu/2_preprocess.py` before `3_tensorize.py`."
        )

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    static_feat_names = tuple(str(x) for x in schema["static_feature_names"])
    dyn_feat_names = tuple(str(x) for x in schema["dynamic_feature_names"])
    n_static_cont = int(schema["static_continuous_count"])
    n_dyn_cont = int(schema["dynamic_continuous_count"])
    bin_hours = float(schema.get("bin_hours", 6.0))

    all_sids = sorted(
        d.name
        for d in tier2_root.iterdir()
        if d.is_dir()
        and not d.name.startswith(".")
        and (d / MODALITY / "visits.npz").is_file()
        and (d / MODALITY / "static.npz").is_file()
    )
    if not all_sids:
        sys.exit(f"Error: No preprocessed eICU subjects found under {tier2_root}.")

    allowed = {normalize_subject_id(s, DATASET_NAME) for s in args.subjects} if args.subjects else None
    filtered_sids = [s for s in all_sids if (allowed is None or s in allowed)]
    limit = resolve_subject_limit(args.max_subjects)
    target_sids = filtered_sids[:limit] if limit is not None else filtered_sids

    if args.dry_run:
        print(
            f"[DRY-RUN:eicu] Would fit leakage-free train scaler across {len(all_sids):,} cohort subjects "
            f"and compile {len(target_sids):,} subject(s) -> {tier3_root}/<sid>/{MODALITY}/ (mode={args.shard_mode})."
        )
        return 0

    tier3_root.mkdir(parents=True, exist_ok=True)
    scaler_pt_path = tier3_root / "ehr_tab_scaler.pt"

    if scaler_pt_path.is_file() and not args.rebuild_scaler:
        scaler_obj = torch.load(scaler_pt_path, map_location="cpu", weights_only=True)
        st_mean = scaler_obj["static_mean"].numpy()
        st_std = scaler_obj["static_std"].numpy()
        dy_mean = scaler_obj["dynamic_mean"].numpy()
        dy_std = scaler_obj["dynamic_std"].numpy()
        print(f"[3_tensorize:eicu] Loaded cached train-split scaler from {scaler_pt_path}")
    else:
        train_sids = deterministic_train_subset(
            all_sids, DATASET_NAME, seed=args.seed, train_ratio=0.8, tier_root=tier3_root
        )
        stats = fit_leakage_free_scaler(
            tier2_root=tier2_root,
            train_sids=train_sids,
            n_static_total=len(static_feat_names),
            n_static_cont=n_static_cont,
            n_dyn_total=len(dyn_feat_names),
            n_dyn_cont=n_dyn_cont,
        )
        st_mean, st_std = stats["static_mean"], stats["static_std"]
        dy_mean, dy_std = stats["dynamic_mean"], stats["dynamic_std"]
        save_tensor_atomic(
            {
                "dataset": DATASET_NAME,
                "seed": int(args.seed),
                "num_train_subjects": len(train_sids),
                "bin_hours": bin_hours,
                "static_feature_names": static_feat_names,
                "dynamic_feature_names": dyn_feat_names,
                "static_mean": torch.from_numpy(st_mean.copy()),
                "static_std": torch.from_numpy(st_std.copy()),
                "dynamic_mean": torch.from_numpy(dy_mean.copy()),
                "dynamic_std": torch.from_numpy(dy_std.copy()),
            },
            scaler_pt_path,
            min_free_gb=args.min_free_gb,
        )
        print(
            f"[3_tensorize:eicu] Fitted leakage-free scaler on {len(train_sids):,}/{len(all_sids):,} train subjects "
            f"-> {scaler_pt_path}"
        )

    written_subjects = 0
    written_shards = 0

    try:
        for sid in target_sids:
            in_dir = tier2_root / sid / MODALITY
            out_dir = get_subject_dir(DATASET_NAME, "3_tensor", sid, MODALITY)

            if not args.overwrite and out_dir.is_dir():
                has_dyn = any(
                    p.is_file() and not p.name.startswith((".", "static_"))
                    for p in out_dir.glob("*.pt")
                )
                if has_dyn and (out_dir / "static_ehr_tab.pt").is_file():
                    continue

            if args.overwrite and out_dir.is_dir():
                for old_pt in out_dir.glob("*.pt"):
                    old_pt.unlink(missing_ok=True)

            with np.load(in_dir / "static.npz") as st_npz:
                st_vals_raw = st_npz["values"]
                st_mask = st_npz["obs_mask"].astype(bool)

            with np.load(in_dir / "visits.npz") as vi_npz:
                vi_vals_raw = vi_npz["values"]
                vi_mask = vi_npz["obs_mask"].astype(bool)
                vi_cnt = vi_npz["obs_count"].astype(np.int32)
                vi_days = vi_npz["days_from_t0"].astype(np.float32)
                vi_stays = vi_npz["stay_ids"].astype(np.int64)
                vi_dates = [str(x) for x in vi_npz["acq_dates_iso"].tolist()]

            if vi_vals_raw.shape[0] == 0:
                continue

            st_z = _standardize_matrix(st_vals_raw, st_mask, st_mean, st_std, args.z_clip, n_static_cont)
            vi_z = _standardize_matrix(vi_vals_raw, vi_mask, dy_mean, dy_std, args.z_clip, n_dyn_cont)

            out_dir.mkdir(parents=True, exist_ok=True)
            save_tensor_atomic(
                {
                    "is_static": True,
                    "values": torch.from_numpy(st_z),
                    "obs_mask": torch.from_numpy(st_mask.copy()),
                    "feature_names": static_feat_names,
                },
                out_dir / "static_ehr_tab.pt",
                min_free_gb=args.min_free_gb,
            )

            if args.shard_mode == "bin":
                for b_i in range(vi_z.shape[0]):
                    d_val = float(vi_days[b_i])
                    acq_iso = vi_dates[b_i]
                    stay_id = int(vi_stays[b_i])
                    prefix = _format_temporal_prefix(acq_iso, d_val)
                    save_tensor_atomic(
                        {
                            "values": torch.from_numpy(vi_z[b_i].copy()),
                            "obs_mask": torch.from_numpy(vi_mask[b_i].copy()),
                            "obs_count": torch.from_numpy(vi_cnt[b_i].copy()),
                            "days_from_t0": torch.tensor(d_val, dtype=torch.float32),
                            "acq_date_iso": acq_iso,
                            "stay_id": str(stay_id),
                            "bin_hours": bin_hours,
                            "feature_names": dyn_feat_names,
                        },
                        out_dir / f"{prefix}_stay{stay_id}_b{b_i:04d}.pt",
                        min_free_gb=args.min_free_gb,
                    )
                    written_shards += 1
            else:
                for s_ord, stay_id in enumerate(dict.fromkeys(vi_stays.tolist())):
                    idx_mask = vi_stays == stay_id
                    stay_days = vi_days[idx_mask]
                    stay_dates = [d for d, m in zip(vi_dates, idx_mask.tolist()) if m]
                    d0 = float(stay_days[0])
                    acq0 = stay_dates[0]
                    prefix = _format_temporal_prefix(acq0, d0)
                    save_tensor_atomic(
                        {
                            "values": torch.from_numpy(vi_z[idx_mask].copy()),
                            "obs_mask": torch.from_numpy(vi_mask[idx_mask].copy()),
                            "obs_count": torch.from_numpy(vi_cnt[idx_mask].copy()),
                            "days_from_t0": torch.tensor(d0, dtype=torch.float32),
                            "bin_days_from_t0": torch.from_numpy(stay_days.copy()),
                            "acq_date_iso": acq0,
                            "acq_dates_iso": tuple(stay_dates),
                            "stay_id": str(int(stay_id)),
                            "bin_hours": bin_hours,
                            "feature_names": dyn_feat_names,
                        },
                        out_dir / f"{prefix}_stay{int(stay_id)}_s{s_ord:02d}.pt",
                        min_free_gb=args.min_free_gb,
                    )
                    written_shards += 1

            sync_tier3_timeline(
                dataset=DATASET_NAME,
                subject_id=sid,
                modality=MODALITY,
                extra_covariates={
                    "num_ehr_bins": int(vi_z.shape[0]),
                    "shard_mode": args.shard_mode,
                },
            )
            written_subjects += 1

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    if _HAS_MANIFEST_BUILDER and not args.skip_manifest and written_subjects > 0:
        manifest_path = build_tensor_manifest(DATASET_NAME)
        print(f"[MANIFEST] Updated eICU tensor manifest: {manifest_path}")

    print(
        f"[DONE] eICU 3_tensor ready in {tier3_root} | "
        f"subjects_written={written_subjects:,} | dynamic_pt_shards={written_shards:,} (mode={args.shard_mode})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())