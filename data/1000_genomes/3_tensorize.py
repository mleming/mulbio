#!/usr/bin/env python3
"""
data/1000_genomes/3_tensorize.py

Step 3 (2_preprocessed -> 3_tensor):
1. Fits a leak-free 50 kb window Set-BPE haplotype grammar strictly on `train`
   subjects (`2_preprocessed/gen_haplotype_grammar.json`) and compiles a fast
   tensorized lookup table (`3_tensor/gen_grammar_compiled.pt`).
2. Writes unmerged common base tokens + rare residual variants into each
   subject's `3_tensor/<sid>/gen/static_gen.pt` so `StochasticGenomicViewCompiler`
   can dynamically sample variable haplotype / NTv3 views onto an aligned 50 kb
   window grid every training epoch (while keeping fallback `positions` and
   `dosages` keys for legacy smoke tests).

Run from repo root:
    python3 data/1000_genomes/3_tensorize.py --dry-run
    python3 data/1000_genomes/3_tensorize.py --window-bp 50000
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.utils import (
    DiskSpaceError,
    build_tensor_manifest,
    get_subject_dir,
    get_tier_dir,
    read_subject_timeline,
    save_tensor_atomic,
    write_subject_timeline,
)

DATASET_NAME = "1000_genomes"
CHROM_LINEAR_STRIDE = 250_000_000


def linear_window_id(chrom_id: int, pos: int, window_bp: int) -> int:
    """Map `(chrom_id, pos)` to a globally unique, monotonic integer 50 kb window ID."""
    windows_per_chrom = CHROM_LINEAR_STRIDE // window_bp
    return int(chrom_id) * windows_per_chrom + (int(pos) // window_bp)


def _deterministic_train_subset(
    subject_ids: list[str], dataset: str, seed: int, train_ratio: float = 0.8
) -> set[str]:
    if len(subject_ids) <= 2:
        return set(subject_ids[:1])
    ordered = sorted(
        subject_ids,
        key=lambda sid: hashlib.sha256(f"{seed}:{dataset}:{sid}".encode("utf-8")).hexdigest() + f":{sid}",
    )
    n_train = max(1, int(len(ordered) * train_ratio))
    return set(ordered[:n_train])


def fit_window_set_grammar(
    tier2_root: Path,
    train_sids: set[str],
    window_bp: int,
    min_common_count: int,
    max_merges_per_window: int,
) -> dict[str, Any]:
    """Fit leak-free per-window Set-BPE pair merge rules strictly across `train_sids`."""
    var_counts: Counter[int] = Counter()
    var_meta: dict[int, tuple[int, int]] = {}
    raw_per_subj_windows: list[dict[int, list[int]]] = []

    print(f"[GRAMMAR] Counting variant frequencies across {len(train_sids)} training subject(s)...")
    for sid in sorted(train_sids):
        npz_path = tier2_root / sid / "gen" / "static_variants.npz"
        if not npz_path.is_file():
            continue
        with np.load(npz_path) as data:
            chroms = data["chrom_id"].tolist()
            positions = data["pos"].tolist()
            hashes = data["allele_hash"].tolist()

        win_map: dict[int, list[int]] = defaultdict(list)
        for c_id, pos, v_hash in zip(chroms, positions, hashes):
            vh = int(v_hash)
            var_counts[vh] += 1
            if vh not in var_meta:
                var_meta[vh] = (int(c_id), int(pos))
            w_id = linear_window_id(int(c_id), int(pos), window_bp)
            win_map[w_id].append(vh)
        raw_per_subj_windows.append(win_map)

    common_hashes = [vh for vh, cnt in var_counts.items() if cnt >= min_common_count]
    common_hashes.sort(key=lambda vh: (var_meta[vh][0], var_meta[vh][1], vh))

    next_token_id = 1  # Reserve 0 for PAD / ID-free NTv3 tokens
    base_tokens: dict[str, dict[str, int]] = {}
    hash_to_tok: dict[int, int] = {}
    tok_to_pos: dict[int, int] = {}

    for vh in common_hashes:
        c_id, pos = var_meta[vh]
        lin_pos = c_id * CHROM_LINEAR_STRIDE + pos
        w_id = linear_window_id(c_id, pos, window_bp)
        tok_id = next_token_id
        next_token_id += 1
        hash_to_tok[vh] = tok_id
        tok_to_pos[tok_id] = lin_pos
        base_tokens[str(vh)] = {
            "token_id": tok_id,
            "chrom_id": c_id,
            "pos": pos,
            "linear_pos": lin_pos,
            "window_id": w_id,
            "train_count": var_counts[vh],
        }

    num_base_tokens = next_token_id
    subj_window_sets: dict[int, list[set[int]]] = defaultdict(list)
    for win_map in raw_per_subj_windows:
        for w_id, vh_list in win_map.items():
            t_set = {hash_to_tok[vh] for vh in vh_list if vh in hash_to_tok}
            if len(t_set) >= 2:
                subj_window_sets[w_id].append(t_set)

    merge_rules_flat: list[list[int]] = []  # [window_id, tok_a, tok_b, new_tok, mid_linear_pos]
    raw_occ = 0
    comp_occ = 0

    for w_id in sorted(subj_window_sets.keys()):
        sets_list = subj_window_sets[w_id]
        raw_occ += sum(len(s) for s in sets_list)

        for _ in range(max_merges_per_window):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for s in sets_list:
                if len(s) < 2:
                    continue
                ordered = sorted(s)
                limit = min(len(ordered), 24)
                for i in range(limit):
                    ti = ordered[i]
                    for j in range(i + 1, limit):
                        pair_counts[(ti, ordered[j])] += 1

            if not pair_counts:
                break
            (best_a, best_b), best_cnt = pair_counts.most_common(1)[0]
            if best_cnt < min_common_count:
                break

            new_tok = next_token_id
            next_token_id += 1
            mid_pos = (tok_to_pos[best_a] + tok_to_pos[best_b]) // 2
            tok_to_pos[new_tok] = mid_pos
            merge_rules_flat.append([w_id, best_a, best_b, new_tok, mid_pos])

            for s in sets_list:
                if best_a in s and best_b in s:
                    s.remove(best_a)
                    s.remove(best_b)
                    s.add(new_tok)

        comp_occ += sum(len(s) for s in sets_list)

    observed_windows = sorted({info["window_id"] for info in base_tokens.values()})
    ratio = (raw_occ / max(1, comp_occ)) if raw_occ > 0 else 1.0
    print(
        f"[GRAMMAR] Base common tokens={num_base_tokens - 1:,} | "
        f"Merge rules={len(merge_rules_flat):,} | Total vocab={next_token_id:,} | "
        f"Multi-variant window compression={ratio:.2f}x."
    )

    return {
        "dataset": DATASET_NAME,
        "window_bp": window_bp,
        "min_common_count": min_common_count,
        "max_merges_per_window": max_merges_per_window,
        "num_base_tokens": num_base_tokens,
        "vocab_size": next_token_id,
        "observed_windows": observed_windows,
        "base_tokens": base_tokens,
        "merge_rules": merge_rules_flat,
    }


def save_compiled_grammar_pt(
    grammar: dict[str, Any],
    out_pt_path: Path,
    ntv3_lookup: dict[int, torch.Tensor] | None,
    ntv3_dim: int,
    min_free_gb: float,
) -> None:
    """Compile JSON grammar + optional NTv3 lookup into a fast tensor bundle for DataLoader workers."""
    rules = grammar.get("merge_rules", [])
    rules_t = (
        torch.tensor(rules, dtype=torch.long)
        if rules
        else torch.zeros((0, 5), dtype=torch.long)
    )
    obs_win_t = torch.tensor(grammar.get("observed_windows", []), dtype=torch.long)

    num_base = int(grammar["num_base_tokens"])
    k_dim = (
        int(next(iter(ntv3_lookup.values())).shape[-1])
        if (ntv3_lookup and len(ntv3_lookup) > 0)
        else ntv3_dim
    )
    base_ntv3 = torch.zeros((num_base, k_dim), dtype=torch.float16)
    has_ntv3 = False
    if ntv3_lookup:
        for vh_str, info in grammar["base_tokens"].items():
            vh_int = int(vh_str)
            tok_id = int(info["token_id"])
            if vh_int in ntv3_lookup and tok_id < num_base:
                base_ntv3[tok_id] = ntv3_lookup[vh_int].to(torch.float16)
                has_ntv3 = True

    compiled = {
        "window_bp": int(grammar["window_bp"]),
        "vocab_size": int(grammar["vocab_size"]),
        "num_base_tokens": num_base,
        "ntv3_dim": k_dim,
        "has_ntv3": has_ntv3,
        "observed_windows": obs_win_t,
        "merge_rules": rules_t,
        "base_ntv3_deltas": base_ntv3,
    }
    save_tensor_atomic(compiled, out_pt_path, min_free_gb=min_free_gb)


def build_subject_base_tensor(
    npz_path: Path,
    grammar: dict[str, Any],
    fallback_seq_len: int,
    ntv3_lookup: dict[int, torch.Tensor] | None,
) -> dict[str, Any]:
    """
    Package unmerged common base tokens and rare variants sorted by `(window_id, linear_pos)`
    for fast runtime multi-view Set-BPE compilation inside `StochasticGenomicViewCompiler`.
    """
    window_bp = int(grammar["window_bp"])
    base_tokens: dict[str, dict[str, int]] = grammar["base_tokens"]

    with np.load(npz_path) as data:
        chroms = data["chrom_id"].tolist()
        positions = data["pos"].tolist()
        hashes = data["allele_hash"].tolist()
        dosages = data["dosage"].tolist()

    common_rows: list[tuple[int, int, int, float]] = []  # (win_id, lin_pos, base_tok_id, dosage)
    rare_rows: list[tuple[int, int, float, int]] = []    # (win_id, lin_pos, dosage, allele_hash)

    for c_id, pos, v_hash, dos in zip(chroms, positions, hashes, dosages):
        vh = int(v_hash)
        vh_str = str(vh)
        lin_pos = int(c_id) * CHROM_LINEAR_STRIDE + int(pos)
        w_id = linear_window_id(int(c_id), int(pos), window_bp)
        if vh_str in base_tokens:
            tok_id = int(base_tokens[vh_str]["token_id"])
            common_rows.append((w_id, lin_pos, tok_id, float(dos)))
        else:
            rare_rows.append((w_id, lin_pos, float(dos), vh))

    common_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    rare_rows.sort(key=lambda r: (r[0], r[1]))

    c_win_t = torch.tensor([r[0] for r in common_rows], dtype=torch.long)
    c_pos_t = torch.tensor([r[1] for r in common_rows], dtype=torch.long)
    c_tok_t = torch.tensor([r[2] for r in common_rows], dtype=torch.long)
    c_dos_t = torch.tensor([r[3] for r in common_rows], dtype=torch.float16)

    r_win_t = torch.tensor([r[0] for r in rare_rows], dtype=torch.long)
    r_pos_t = torch.tensor([r[1] for r in rare_rows], dtype=torch.long)
    r_dos_t = torch.tensor([r[2] for r in rare_rows], dtype=torch.float16)

    # Lightweight 1D fallback `positions` & `dosages` so plain non-transform inspections still work
    all_pos = torch.cat([c_pos_t, r_pos_t], dim=0)
    all_dos = torch.cat([c_dos_t.float(), r_dos_t.float()], dim=0)
    if all_pos.numel() > 0:
        ord_idx = torch.argsort(all_pos)
        all_pos, all_dos = all_pos[ord_idx], all_dos[ord_idx]

    if all_pos.numel() >= fallback_seq_len:
        sel = torch.linspace(0, all_pos.numel() - 1, steps=fallback_seq_len).long()
        fb_pos, fb_dos = all_pos[sel], all_dos[sel]
    else:
        pad_n = fallback_seq_len - all_pos.numel()
        last_p = int(all_pos[-1].item()) if all_pos.numel() > 0 else 0
        fb_pos = torch.cat([all_pos, torch.arange(1, pad_n + 1, dtype=torch.long) + last_p], dim=0)
        fb_dos = torch.cat([all_dos, torch.zeros(pad_n, dtype=torch.float32)], dim=0)

    payload: dict[str, Any] = {
        "is_static": True,
        "window_bp": window_bp,
        "common_window_ids": c_win_t,
        "common_positions": c_pos_t,
        "common_base_token_ids": c_tok_t,
        "common_dosages": c_dos_t,
        "rare_window_ids": r_win_t,
        "rare_positions": r_pos_t,
        "rare_dosages": r_dos_t,
        "positions": fb_pos,
        "dosages": fb_dos,
    }

    if ntv3_lookup and rare_rows:
        k_dim = int(next(iter(ntv3_lookup.values())).shape[-1])
        r_deltas = torch.zeros((len(rare_rows), k_dim), dtype=torch.float16)
        for i, (_, _, _, vh) in enumerate(rare_rows):
            if vh in ntv3_lookup:
                r_deltas[i] = ntv3_lookup[vh].to(torch.float16)
        payload["rare_ntv3_delta"] = r_deltas

    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="1000 Genomes Step 3 (2_preprocessed -> 3_tensor multi-view window grammar + static_gen.pt)."
    )
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-bp", type=int, default=50_000)
    parser.add_argument("--min-common-count", type=int, default=3)
    parser.add_argument("--max-merges-per-window", type=int, default=32)
    parser.add_argument("--ntv3-dim", type=int, default=64)
    parser.add_argument("--genomic-window-size", type=int, default=1024)
    parser.add_argument("--rebuild-grammar", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    tier2_root = get_tier_dir(args.dataset, "2_preprocessed")
    tier3_root = get_tier_dir(args.dataset, "3_tensor")
    if not tier2_root.is_dir():
        sys.exit(f"Error: Tier-2 directory not found: {tier2_root}")

    all_sids = sorted(
        d.name
        for d in tier2_root.iterdir()
        if d.is_dir() and not d.name.startswith(".") and (d / "gen" / "static_variants.npz").is_file()
    )
    if not all_sids:
        sys.exit(f"Error: No subjects with gen/static_variants.npz found under {tier2_root}")

    allowed = {str(s) for s in args.subjects} if args.subjects else None
    target_sids = [s for s in all_sids if (allowed is None or s in allowed)][: args.max_subjects]

    if args.dry_run:
        print(
            f"[DRY-RUN] Would compile 50 kb window grammar and write {len(target_sids)} "
            f"multi-view `static_gen.pt` tensor(s) under {tier3_root}/<subject_id>/gen/"
        )
        return 0

    grammar_json_path = tier2_root / "gen_haplotype_grammar.json"
    if grammar_json_path.is_file() and not args.rebuild_grammar:
        grammar = json.loads(grammar_json_path.read_text(encoding="utf-8"))
        print(f"[GRAMMAR] Loaded existing grammar (vocab={grammar['vocab_size']:,}) from {grammar_json_path}")
    else:
        train_sids = _deterministic_train_subset(all_sids, args.dataset, seed=args.seed, train_ratio=0.8)
        eff_min = min(args.min_common_count, max(1, len(train_sids) // 2))
        grammar = fit_window_set_grammar(
            tier2_root=tier2_root,
            train_sids=train_sids,
            window_bp=args.window_bp,
            min_common_count=eff_min,
            max_merges_per_window=args.max_merges_per_window,
        )
        tmp_g = tier2_root / ".tmp_gen_haplotype_grammar.json"
        tmp_g.write_text(json.dumps(grammar, indent=2) + "\n", encoding="utf-8")
        tmp_g.replace(grammar_json_path)

    ntv3_path = tier2_root / "ntv3_deltas.pt"
    ntv3_lookup: dict[int, torch.Tensor] | None = (
        torch.load(ntv3_path, map_location="cpu", weights_only=True) if ntv3_path.is_file() else None
    )

    tier3_root.mkdir(parents=True, exist_ok=True)
    compiled_pt_path = tier3_root / "gen_grammar_compiled.pt"
    save_compiled_grammar_pt(
        grammar=grammar,
        out_pt_path=compiled_pt_path,
        ntv3_lookup=ntv3_lookup,
        ntv3_dim=args.ntv3_dim,
        min_free_gb=args.min_free_gb,
    )
    print(f"[GRAMMAR] Wrote compiled runtime merge table -> {compiled_pt_path}")

    written = 0
    try:
        for sid in target_sids:
            npz_path = tier2_root / sid / "gen" / "static_variants.npz"
            out_gen_dir = get_subject_dir(args.dataset, "3_tensor", sid, "gen")
            pt_path = out_gen_dir / "static_gen.pt"
            if not args.overwrite and pt_path.is_file():
                continue

            payload = build_subject_base_tensor(
                npz_path=npz_path,
                grammar=grammar,
                fallback_seq_len=args.genomic_window_size,
                ntv3_lookup=ntv3_lookup,
            )
            save_tensor_atomic(payload, pt_path, min_free_gb=args.min_free_gb)

            t2_tl = read_subject_timeline(args.dataset, "2_preprocessed", sid) or {}
            write_subject_timeline(
                dataset=args.dataset,
                tier="3_tensor",
                subject_id=sid,
                t0_iso=str(t2_tl.get("t0_iso") or "2000-01-01"),
                t0_source=str(t2_tl.get("t0_source") or "static_germline_cohort"),
                static_covariates={
                    **t2_tl.get("static_covariates", {}),
                    "num_common_base_variants": int(payload["common_base_token_ids"].numel()),
                    "num_rare_variants": int(payload["rare_positions"].numel()),
                },
                censoring=t2_tl.get("censoring", {}),
                modalities_present=["gen"],
            )
            written += 1

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    if not args.skip_manifest and written > 0:
        manifest_path = build_tensor_manifest(args.dataset)
        print(f"[MANIFEST] Updated tensor manifest: {manifest_path}")

    print(f"\n[SUMMARY] Wrote {written} multi-view `static_gen.pt` tensor(s) (vocab_size={grammar['vocab_size']:,}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())