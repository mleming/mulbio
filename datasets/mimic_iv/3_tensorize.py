#!/usr/bin/env python3
"""
datasets/mimic_iv/3_tensorize.py

Step 3 (2_preprocessed -> 3_tensor):
Converts MIMIC-IV Tier-2 files across the canonical MulBio modalities
(`ehr_txt`, `ehr_tab`, `im/chest`) into `weights_only=True`-safe `.pt` payloads:

  - `3_tensor/<sid>/ehr_txt/*.pt`  : `input_ids [L]`, `attention_mask [L]`
  - `3_tensor/<sid>/ehr_tab/*.pt`  : `values [T_bins, F]`, `obs_mask [T_bins, F]`
  - `3_tensor/<sid>/im/chest/*.pt` : `volume [1, 1, H, W]` (2D CXR as D=1 3D slice, `body_part="chest"`)

Run from repo root:
    python3 datasets/mimic_iv/3_tensorize.py --max-subjects 50 --dry-run
    python3 datasets/mimic_iv/3_tensorize.py --modalities ehr_txt ehr_tab im
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if __package__ in (None, ""):
    for p_entry in (SRC_DIR, REPO_ROOT):
        if p_entry.is_dir() and str(p_entry) not in sys.path:
            sys.path.insert(0, str(p_entry))

from mulbio._env import install_hint
from mulbio.data.utils import (  # noqa: E402
    DiskSpaceError,
    TEMPORAL_PREFIX_RE,
    build_tensor_manifest,
    compute_days_from_t0,
    get_subject_dir,
    get_tier_dir,
    parse_iso_timestamp,
    read_subject_timeline,
    rebase_subject_t0_if_earlier,
    save_tensor_atomic,
    write_subject_timeline,
)

DATASET_NAME = "mimic_iv"
MIMIC_MODALITIES = ("ehr_txt", "ehr_tab", "im")
CXR_BODY_PART = "chest"
NOTE_CATEGORY_TO_ID = {"discharge": 0, "radiology": 1, "ecg": 2}
CXR_VIEW_TO_ID = {"PA": 0, "AP": 1, "LATERAL": 2, "LL": 2, "UNK": 3}

CHEXPERT_PATHOLOGIES: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)


def build_text_tokenizer(
    tokenizer_name: str,
    max_length: int,
) -> tuple[Callable[[str], tuple[torch.Tensor, torch.Tensor]], str]:
    if tokenizer_name.lower() != "byte":
        try:
            from transformers import AutoTokenizer  # type: ignore[import-not-found]

            tok = AutoTokenizer.from_pretrained(tokenizer_name)

            def _hf_encode(text: str) -> tuple[torch.Tensor, torch.Tensor]:
                enc = tok(
                    text,
                    truncation=True,
                    max_length=max_length,
                    return_attention_mask=True,
                    add_special_tokens=True,
                )
                return (
                    torch.tensor(enc["input_ids"], dtype=torch.long),
                    torch.tensor(enc["attention_mask"], dtype=torch.bool),
                )

            return _hf_encode, tokenizer_name
        except ImportError as err:
            # Do NOT silently fall back. Byte ids and wordpiece ids are both
            # `long [L]`, the trunk's embedding table is sized for the larger of
            # the two, and nothing downstream compares them - so a quiet fallback
            # produces a cohort whose notes are tokenized two incompatible ways
            # with no error at any point. `--tokenizer byte` is how you ask for
            # bytes deliberately.
            raise RuntimeError(
                f"Tokenizer {tokenizer_name!r} needs `transformers`, which is not installed "
                f"({err}).\n"
                f"{install_hint('mulbio[text]')}\n"
                "Or pass `--tokenizer byte` to use the UTF-8 byte tokenizer deliberately. "
                "Do not mix the two within a cohort: the id spaces are unrelated."
            ) from err
        except Exception as err:
            raise RuntimeError(
                f"Could not load tokenizer {tokenizer_name!r}: {err}\n"
                "Pass `--tokenizer byte` to use the UTF-8 byte tokenizer deliberately."
            ) from err

    def _byte_encode(text: str) -> tuple[torch.Tensor, torch.Tensor]:
        raw_bytes = text.encode("utf-8", errors="ignore")[: max(1, max_length - 2)]
        ids = torch.tensor([1] + [b + 4 for b in raw_bytes] + [2], dtype=torch.long)
        return ids, torch.ones_like(ids, dtype=torch.bool)

    return _byte_encode, "utf8-byte-v1"


def load_tab_feature_spec(tier2_root: Path) -> tuple[dict[str, int], torch.Tensor, torch.Tensor]:
    spec_path = tier2_root / "ehr_tab_feature_spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing {spec_path}; run `python3 datasets/mimic_iv/2_preprocess.py` first.")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    features = spec.get("features", [])
    if not features:
        raise ValueError(f"{spec_path} contains 0 features.")

    feat_to_idx: dict[str, int] = {}
    means: list[float] = []
    stds: list[float] = []
    for idx, item in enumerate(features):
        feat_to_idx[str(item["feature_key"])] = idx
        means.append(float(item.get("mean", 0.0)))
        std_val = float(item.get("std", 1.0))
        stds.append(std_val if std_val > 1e-6 else 1.0)

    return feat_to_idx, torch.tensor(means, dtype=torch.float32), torch.tensor(stds, dtype=torch.float32)


# MIMIC top-codes anchor_age at 91 for HIPAA, so any computed age at or above it is
# a de-identification artifact rather than a real age. Writing "91" into the note
# text would state a fact the data does not contain.
AGE_TOP_CODE_YEARS: float = 90.0
DAYS_PER_YEAR: float = 365.25


def format_age_prefix(age_years: float | None) -> str:
    """
    A short age preamble to prepend to a note before tokenization.

    Clinical notes routinely open with the patient's age ("72 y/o M presenting
    with..."), so a pretrained clinical encoder has seen age-in-text extensively.
    Writing it in that idiom lets the trunk reuse that representation rather than
    having to learn a new convention, which is the advantage of putting age in the
    text over adding another numeric channel.

    Returns "" when age is unknown, so a missing value produces no prefix rather
    than a fabricated one.
    """
    if age_years is None or not (0.0 <= age_years < 130.0):
        return ""
    if age_years >= AGE_TOP_CODE_YEARS:
        # Bucketed rather than exact: the underlying value is censored.
        return f"[age {int(AGE_TOP_CODE_YEARS)}+ y] "
    # Floor, not round: age is years completed, and rounding 89.9 up to 90 would
    # also collide with the top-code bucket's own label.
    return f"[age {int(age_years)} y] "


def age_at_note(baseline_age_years: float | None, days_from_t0: float) -> float | None:
    """The subject's age when a note was written, from their baseline age at t0."""
    if baseline_age_years is None:
        return None
    return float(baseline_age_years) + float(days_from_t0) / DAYS_PER_YEAR


def note_json_to_tensor_dict(
    json_path: Path,
    encode_fn: Callable[[str], tuple[torch.Tensor, torch.Tensor]],
    tokenizer_id: str,
    tier2_t0_iso: str | None,
    baseline_age_years: float | None = None,
    age_prefix: bool = True,
) -> dict[str, Any]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    text = str(raw.get("text", "")).strip()
    acq_iso = str(raw["charttime_iso"])
    t0_iso = tier2_t0_iso or str(raw.get("t0_iso") or acq_iso)
    days_val = compute_days_from_t0(acq_iso, t0_iso)

    # The text trunk's time channel carries token position, not clinical time, so a
    # note's age never reaches its own encoding. Putting it in the text does, and
    # survives the pretrained trunk unchanged.
    note_age = age_at_note(baseline_age_years, days_val) if age_prefix else None
    prefix = format_age_prefix(note_age) if age_prefix else ""
    input_ids, attention_mask = encode_fn(prefix + text)

    cat_str = str(raw.get("note_category", "discharge")).lower()
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        # Two fields, not one. The literal prefix is "" both when the flag is off and
        # when the subject's age is unknown, so the flag is recorded separately -
        # otherwise a cohort could silently mix prefixed and unprefixed notes the way
        # it could once mix tokenizers.
        "age_prefix": prefix or "",
        "age_prefix_enabled": bool(age_prefix),
        "age_years_at_note": (
            torch.tensor(float(note_age), dtype=torch.float32)
            if note_age is not None else torch.tensor(float("nan"))
        ),
        "note_category_id": torch.tensor(NOTE_CATEGORY_TO_ID.get(cat_str, 0), dtype=torch.long),
        "days_from_t0": torch.tensor(days_val, dtype=torch.float32),
        "acq_date_iso": acq_iso,
        "note_category": cat_str,
        "tokenizer": tokenizer_id,
    }


def encounter_csv_to_tensor_dict(
    csv_path: Path,
    feat_to_idx: dict[str, int],
    feat_means: torch.Tensor,
    feat_stds: torch.Tensor,
    bin_hours: float,
    max_time_bins: int,
    out_dtype: torch.dtype,
    tier2_t0_iso: str | None,
) -> dict[str, Any] | None:
    num_features = len(feat_to_idx)
    bin_days = max(1e-4, bin_hours / 24.0)

    parsed_rows: list[tuple[str, float, int, float]] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fkey = (row.get("feature_key") or "").strip()
            if fkey not in feat_to_idx:
                continue
            try:
                val = float(row["valuenum"])
                ts_iso = row["charttime_iso"].strip()
                d_val = (
                    compute_days_from_t0(ts_iso, tier2_t0_iso)
                    if tier2_t0_iso
                    else float(row.get("days_from_t0") or 0.0)
                )
            except (KeyError, ValueError):
                continue
            parsed_rows.append((ts_iso, d_val, feat_to_idx[fkey], val))

    if not parsed_rows:
        return None

    parsed_rows.sort(key=lambda r: r[1])
    acq_iso = parsed_rows[0][0]
    enc_start_day = parsed_rows[0][1]

    bins_accum: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    bin_timestamps: dict[int, list[float]] = defaultdict(list)
    for _, d_val, f_idx, val in parsed_rows:
        b_id = int(max(0.0, (d_val - enc_start_day)) // bin_days)
        bins_accum[b_id][f_idx].append(val)
        bin_timestamps[b_id].append(d_val)

    occupied_bins = sorted(bins_accum.keys())[-max_time_bins:]
    t_steps = len(occupied_bins)

    values = torch.zeros((t_steps, num_features), dtype=torch.float32)
    obs_mask = torch.zeros((t_steps, num_features), dtype=torch.bool)
    step_days = torch.zeros((t_steps,), dtype=torch.float32)

    for step_i, b_id in enumerate(occupied_bins):
        step_days[step_i] = sum(bin_timestamps[b_id]) / len(bin_timestamps[b_id])
        for f_idx, vals in bins_accum[b_id].items():
            mean_obs = sum(vals) / len(vals)
            z_val = (mean_obs - float(feat_means[f_idx])) / float(feat_stds[f_idx])
            values[step_i, f_idx] = max(-10.0, min(10.0, z_val))
            obs_mask[step_i, f_idx] = True

    return {
        "values": values.to(dtype=out_dtype).contiguous(),
        "obs_mask": obs_mask.contiguous(),
        "step_days_from_t0": step_days,
        "days_from_t0": torch.tensor(enc_start_day, dtype=torch.float32),
        "acq_date_iso": acq_iso,
    }


def cxr_jpg_to_tensor_dict(
    jpg_path: Path,
    target_hw: tuple[int, int],
    out_dtype: torch.dtype,
    tier2_t0_iso: str | None,
) -> dict[str, Any]:
    """
    Load MIMIC-CXR JPEG, z-normalize foreground, resize, and format as `[1, 1, H, W]`
    (`C=1, D=1, H, W`) under `body_part="chest"`.
    """
    from PIL import Image  # type: ignore[import-not-found]

    sidecar_path = jpg_path.with_suffix(".json")
    meta: dict[str, Any] = (
        json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.is_file() else {}
    )
    acq_iso = str(meta.get("mulbio_acq_date_iso") or "")
    if not acq_iso:
        m = TEMPORAL_PREFIX_RE.match(jpg_path.name)
        if not m:
            raise ValueError(f"Missing acquisition timestamp for CXR {jpg_path}")
        raw_d = m.group("date")
        acq_iso = f"{raw_d[:10]}T{raw_d[11:13]}:{raw_d[13:15]}:00" if "T" in raw_d else raw_d

    t0_iso = tier2_t0_iso or str(meta.get("mulbio_t0_iso") or acq_iso)
    days_val = compute_days_from_t0(acq_iso, t0_iso)

    with Image.open(jpg_path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)

    orig_shape = (1, int(arr.shape[0]), int(arr.shape[1]))
    fg = arr > 5.0
    if int(fg.sum()) > 100:
        lo, hi = np.percentile(arr[fg], [0.5, 99.5])
        clipped = np.clip(arr, lo, hi)
        norm = (clipped - float(clipped[fg].mean())) / (float(clipped[fg].std()) + 1e-6)
    else:
        norm = (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)

    img_4d = torch.from_numpy(norm.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    resized_4d = F.interpolate(img_4d, size=target_hw, mode="bilinear", align_corners=False)

    view_str = str(meta.get("view_position", "UNK")).upper()
    payload: dict[str, Any] = {
        "volume": resized_4d.to(dtype=out_dtype).contiguous(),
        "body_part": CXR_BODY_PART,
        "orig_shape": torch.tensor(orig_shape, dtype=torch.int32),
        "view_position_id": torch.tensor(CXR_VIEW_TO_ID.get(view_str, 3), dtype=torch.long),
        "days_from_t0": torch.tensor(days_val, dtype=torch.float32),
        "acq_date_iso": acq_iso,
        "view_position": view_str,
        "modality_subtype": "CXR",
    }

    chex_dict = meta.get("chexpert_labels")
    if isinstance(chex_dict, dict):
        chex_vals = torch.zeros((len(CHEXPERT_PATHOLOGIES),), dtype=torch.float32)
        chex_mask = torch.zeros((len(CHEXPERT_PATHOLOGIES),), dtype=torch.bool)
        for idx, col in enumerate(CHEXPERT_PATHOLOGIES):
            if col in chex_dict and chex_dict[col] is not None:
                chex_vals[idx] = float(chex_dict[col])
                chex_mask[idx] = True
        payload["chexpert_labels"] = chex_vals
        payload["chexpert_mask"] = chex_mask

    return payload


def discover_tier2_cxr_jpgs(subj_dir: Path) -> list[Path]:
    """Find Tier-2 chest radiographs in `im/chest/` (with fallback to legacy flat `im/`)."""
    chest_dir = subj_dir / "im" / CXR_BODY_PART
    if chest_dir.is_dir():
        return sorted(p for p in chest_dir.glob("*.jpg") if not p.name.startswith("."))
    flat_im = subj_dir / "im"
    if flat_im.is_dir():
        return sorted(p for p in flat_im.glob("*.jpg") if not p.name.startswith("."))
    return []


def sync_tier3_timeline(dataset: str, sid: str, active_mods: set[str]) -> str | None:
    t2_tl = read_subject_timeline(dataset, "2_preprocessed", sid) or {}
    t3_tl = read_subject_timeline(dataset, "3_tensor", sid) or {}

    candidates = [s for s in (t2_tl.get("t0_iso"), t3_tl.get("t0_iso")) if isinstance(s, str) and s]
    if not candidates:
        return None
    best_t0 = min(candidates, key=lambda s: parse_iso_timestamp(s))
    t0_iso = rebase_subject_t0_if_earlier(dataset, "3_tensor", sid, best_t0)

    mods = set(t2_tl.get("modalities_present", [])) | set(t3_tl.get("modalities_present", [])) | active_mods
    write_subject_timeline(
        dataset=dataset,
        tier="3_tensor",
        subject_id=sid,
        t0_iso=t0_iso,
        t0_source=str(t2_tl.get("t0_source") or "earliest_mimic_clinical_event"),
        date_shift_note=str(t2_tl.get("date_shift_note") or ""),
        static_covariates={**t3_tl.get("static_covariates", {}), **t2_tl.get("static_covariates", {})},
        censoring={**t3_tl.get("censoring", {}), **t2_tl.get("censoring", {})},
        modalities_present=sorted(mods),
    )
    return t0_iso


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MIMIC-IV Step 3 (2_preprocessed -> 3_tensor/<sid>/{ehr_txt,ehr_tab,im/chest})."
    )
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=0,
        help="Max subjects to tensorize (default: 0 = ALL preprocessed subjects).",
    )
    parser.add_argument("--modalities", nargs="+", choices=MIMIC_MODALITIES, default=list(MIMIC_MODALITIES))
    parser.add_argument(
        "--no-age-prefix",
        dest="age_prefix",
        action="store_false",
        help=(
            "Do not prepend the patient's age at the note to its text. The age is "
            "otherwise absent from the text encoder, whose time channel carries token "
            "position rather than clinical time."
        ),
    )
    parser.set_defaults(age_prefix=True)
    parser.add_argument("--tokenizer", type=str, default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--bin-hours", type=float, default=1.0)
    parser.add_argument("--max-time-bins", type=int, default=128)
    parser.add_argument("--cxr-size", type=int, nargs=2, default=(512, 512), metavar=("H", "W"))
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    out_dtype = dtype_map[args.dtype]
    tab_dtype = torch.float32 if args.dtype == "float32" else out_dtype
    cxr_hw = (int(args.cxr_size[0]), int(args.cxr_size[1]))

    tier2_root = get_tier_dir(args.dataset, "2_preprocessed")
    if not tier2_root.is_dir():
        sys.exit(f"Error: Tier-2 directory not found: {tier2_root}")

    req = set(args.modalities)
    encode_fn: Callable[[str], tuple[torch.Tensor, torch.Tensor]] | None = None
    tokenizer_id = ""
    if "ehr_txt" in req and not args.dry_run:
        encode_fn, tokenizer_id = build_text_tokenizer(args.tokenizer, args.max_seq_len)

    feat_to_idx: dict[str, int] = {}
    feat_means = torch.empty(0)
    feat_stds = torch.empty(0)
    if "ehr_tab" in req and (tier2_root / "ehr_tab_feature_spec.json").is_file():
        feat_to_idx, feat_means, feat_stds = load_tab_feature_spec(tier2_root)

    allowed = {str(s) for s in args.subjects} if args.subjects else None
    max_subj: int | None = args.max_subjects if args.max_subjects > 0 else None
    subjects_done = 0
    counts = Counter[str]()

    try:
        for subj_dir in sorted(tier2_root.iterdir()):
            if not subj_dir.is_dir() or subj_dir.name.startswith("."):
                continue
            if max_subj is not None and subjects_done >= max_subj:
                break
            sid = subj_dir.name
            if allowed is not None and sid not in allowed:
                continue

            t2_tl = read_subject_timeline(args.dataset, "2_preprocessed", sid)
            tier2_t0_iso = str(t2_tl["t0_iso"]) if (t2_tl and t2_tl.get("t0_iso")) else None
            # anchor_age is the subject's age at t0; each note's age is that plus its offset.
            _raw_age = (t2_tl or {}).get("static_covariates", {}).get("anchor_age")
            try:
                baseline_age = float(_raw_age) if _raw_age is not None else None
            except (TypeError, ValueError):
                baseline_age = None
            if not args.dry_run and tier2_t0_iso:
                tier2_t0_iso = rebase_subject_t0_if_earlier(args.dataset, "3_tensor", sid, tier2_t0_iso)

            wrote_mods: set[str] = set()

            t2_txt_dir = subj_dir / "ehr_txt"
            if "ehr_txt" in req and t2_txt_dir.is_dir():
                out_txt_dir = get_subject_dir(args.dataset, "3_tensor", sid, "ehr_txt")
                for j_path in sorted(t2_txt_dir.glob("*.json")):
                    pt_path = out_txt_dir / f"{j_path.stem}.pt"
                    if not args.overwrite and pt_path.is_file() and TEMPORAL_PREFIX_RE.match(pt_path.name):
                        continue
                    if args.dry_run:
                        print(f"  [DRY-RUN] {j_path} -> {pt_path}")
                    else:
                        assert encode_fn is not None
                        payload = note_json_to_tensor_dict(
                            j_path, encode_fn, tokenizer_id, tier2_t0_iso,
                            baseline_age_years=baseline_age, age_prefix=args.age_prefix,
                        )
                        save_tensor_atomic(payload, pt_path, min_free_gb=args.min_free_gb)
                    counts["ehr_txt"] += 1
                    wrote_mods.add("ehr_txt")

            t2_tab_dir = subj_dir / "ehr_tab"
            if "ehr_tab" in req and feat_to_idx and t2_tab_dir.is_dir():
                out_tab_dir = get_subject_dir(args.dataset, "3_tensor", sid, "ehr_tab")
                for c_path in sorted(t2_tab_dir.glob("*.csv")):
                    pt_path = out_tab_dir / f"{c_path.stem}.pt"
                    if not args.overwrite and pt_path.is_file() and TEMPORAL_PREFIX_RE.match(pt_path.name):
                        continue
                    if args.dry_run:
                        print(f"  [DRY-RUN] {c_path} -> {pt_path}")
                        counts["ehr_tab"] += 1
                        wrote_mods.add("ehr_tab")
                    else:
                        tab_payload = encounter_csv_to_tensor_dict(
                            c_path, feat_to_idx, feat_means, feat_stds,
                            args.bin_hours, args.max_time_bins, tab_dtype, tier2_t0_iso
                        )
                        if tab_payload is not None:
                            save_tensor_atomic(tab_payload, pt_path, min_free_gb=args.min_free_gb)
                            counts["ehr_tab"] += 1
                            wrote_mods.add("ehr_tab")

            cxr_jpgs = discover_tier2_cxr_jpgs(subj_dir) if "im" in req else []
            if cxr_jpgs:
                out_im_chest_dir = get_subject_dir(args.dataset, "3_tensor", sid, "im") / CXR_BODY_PART
                for jpg_path in cxr_jpgs:
                    pt_path = out_im_chest_dir / f"{jpg_path.stem}.pt"
                    if not args.overwrite and pt_path.is_file() and TEMPORAL_PREFIX_RE.match(pt_path.name):
                        continue
                    if args.dry_run:
                        print(f"  [DRY-RUN] {jpg_path} -> {pt_path}")
                    else:
                        im_payload = cxr_jpg_to_tensor_dict(jpg_path, cxr_hw, out_dtype, tier2_t0_iso)
                        save_tensor_atomic(im_payload, pt_path, min_free_gb=args.min_free_gb)
                    counts["im"] += 1
                    wrote_mods.add("im")

            if wrote_mods:
                subjects_done += 1
                if not args.dry_run:
                    sync_tier3_timeline(args.dataset, sid, wrote_mods)

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    if not args.dry_run and not args.skip_manifest and sum(counts.values()) > 0:
        manifest_path = build_tensor_manifest(args.dataset)
        print(f"[MANIFEST] Updated longitudinal tensor manifest: {manifest_path}")

    action = "Would write" if args.dry_run else "Wrote"
    print(
        f"\n[SUMMARY] {action} across {subjects_done} MIMIC subject(s): "
        f"ehr_txt={counts['ehr_txt']}, ehr_tab={counts['ehr_tab']}, im/chest(CXR)={counts['im']}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
