#!/usr/bin/env python3
"""Stage 1.5: Scan Tier-3 cohorts for multi-modal subjects and fit Generalized
Orthogonal Procrustes rotations across frozen Stage-1 JEPA trunks.

Example:
    python3 scripts/fit_procrustes_rotations.py \
        --tier3-roots data/tier3/adni data/tier3/mimic_iv data/tier3/cptac \
        --checkpoints-dir checkpoints/stage1 \
        --output checkpoints/stage1_5/procrustes_rotations.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from mulbio.models.procrustes_align import (
    MODALITIES,
    fit_generalized_procrustes,
    scan_tier3_multimodal_subjects,
)
from mulbio.pipeline import encode_modality, load_models


def _encode_subject_file(models: Any, modality: str, pt_path: Path) -> torch.Tensor:
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict payload in {pt_path}, got {type(payload).__name__}")
    z = encode_modality(models, modality, payload)
    return z.detach().float().cpu().reshape(-1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier3-roots",
        type=Path,
        nargs="+",
        required=True,
        help="One or more Tier-3 cohort directories (each containing im/, gen/, ehr_tab/, ehr_txt/).",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        required=True,
        help="Directory holding frozen Stage-1 JEPA trunk checkpoints.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/stage1_5/procrustes_rotations.pt"),
        help="Output path for fitted Procrustes rotations and normalization buffers.",
    )
    parser.add_argument(
        "--anchor",
        type=str,
        default=None,
        choices=list(MODALITIES),
        help="Anchor modality whose rotation stays I_d (default: highest paired coverage).",
    )
    parser.add_argument(
        "--max-unpaired-per-modality",
        type=int,
        default=2000,
        help="Cap on unpaired subjects per modality used for mean/RMS estimation.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=25,
        help="Maximum Generalized Procrustes iterations.",
    )
    parser.add_argument(
        "--proper-rotation",
        action="store_true",
        help="Enforce det(Q) = +1 (SO(d)) instead of O(d).",
    )
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args(argv)

    # 1. Database scan: discover all subjects and their available modalities
    index = scan_tier3_multimodal_subjects(args.tier3_roots)
    paired_keys = [s for s, mods in index.items() if len(mods) >= 2]
    print(f"[SCAN] Found {len(index)} total subjects across {len(args.tier3_roots)} cohort(s); "
          f"{len(paired_keys)} share >= 2 modalities.")
    if not paired_keys:
        raise SystemExit("Error: no subjects share >= 2 modalities across the provided Tier-3 roots.")

    # Select all paired subjects plus a bounded sample of unpaired subjects for centering/scaling
    selected: dict[str, list[tuple[str, Path]]] = {m: [] for m in MODALITIES}
    unpaired_counts = {m: 0 for m in MODALITIES}
    for subj_key, mods in index.items():
        is_paired = len(mods) >= 2
        for m, pt_path in mods.items():
            if is_paired:
                selected[m].append((subj_key, pt_path))
            elif unpaired_counts[m] < args.max_unpaired_per_modality:
                selected[m].append((subj_key, pt_path))
                unpaired_counts[m] += 1

    # 2. Load frozen Stage-1 trunks and encode
    # `load_models` names this `weights_dir`; the script's own flag stays
    # `--checkpoints-dir`. Passing the flag's name raised TypeError on every run.
    models = load_models(weights_dir=args.checkpoints_dir, device=args.device)
    modality_embeddings: dict[str, dict[str, torch.Tensor]] = {}
    for m in MODALITIES:
        if m not in models.encoders or not selected[m]:
            continue
        print(f"[ENCODE] {m}: encoding {len(selected[m])} subject(s)...")
        emb_m: dict[str, torch.Tensor] = {}
        for subj_key, pt_path in selected[m]:
            emb_m[subj_key] = _encode_subject_file(models, m, pt_path)
        modality_embeddings[m] = emb_m

    # 3. Fit Generalized Orthogonal Procrustes rotations
    fit = fit_generalized_procrustes(
        modality_embeddings,
        anchor=args.anchor,
        max_iters=args.max_iters,
        proper_rotation=args.proper_rotation,
    )
    fit.save(args.output)

    print(f"\n[OK] Saved Stage 1.5 Procrustes rotations to {args.output}")
    print(f"     Anchor modality: {fit.anchor} (latent_dim={fit.latent_dim})")
    print("     Pairwise alignment (pre -> post cosine):")
    for pair, n in sorted(fit.pair_counts.items()):
        if n == 0:
            continue
        pre = fit.pre_cosine.get(pair, float("nan"))
        post = fit.post_cosine.get(pair, float("nan"))
        print(f"       {pair:18s} (n={n:5d}): {pre:+.4f} -> {post:+.4f}")

    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(
        json.dumps(
            {
                "anchor": fit.anchor,
                "latent_dim": fit.latent_dim,
                "pair_counts": fit.pair_counts,
                "pre_cosine": fit.pre_cosine,
                "post_cosine": fit.post_cosine,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
