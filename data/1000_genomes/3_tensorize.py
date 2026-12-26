#!/usr/bin/env python3
"""
data/1000_genomes/3_tensorize.py

Step 3 (2_preprocessed -> 3_tensor):
Memory-bounded, chromosome-partitioned Set-BPE grammar fitter and tensorizer:
1. Fits a leak-free 50 kb window Set-BPE haplotype grammar strictly on `train`
   subjects one chromosome at a time (`2_preprocessed/gen_haplotype_grammar.json`)
   so peak RAM stays bounded even across 2,504+ whole-genome subjects, and
   compiles a fast tensorized lookup table (`3_tensor/gen_grammar_compiled.pt`).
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
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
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

ID_TO_CHROM: dict[int, str] = {
    **{i: f"chr{i}" for i in range(1, 23)},
    23: "chrX",
    24: "chrY",
    25: "chrM",
}


def current_rss_mb() -> float:
    """Return current resident set size (RSS) in MiB on Linux/macOS."""
    try:
        status = Path("/proc/self/status")
        if status.is_file():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru / 1024.0)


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


def _load_chrom_slice(
    npz_path: Path, target_chrom: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load only `(pos, allele_hash)` rows belonging to `target_chrom` from a sorted
    `static_variants.npz` archive via `np.searchsorted`.
    """
    with np.load(npz_path) as data:
        chroms = data["chrom_id"]
        if chroms.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint64)
        lo = int(np.searchsorted(chroms, target_chrom, side="left"))
        hi = int(np.searchsorted(chroms, target_chrom, side="right"))
        if lo >= hi:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint64)
        return data["pos"][lo:hi].copy(), data["allele_hash"][lo:hi].copy()


def _discover_present_chroms(npz_paths: list[Path]) -> list[int]:
    """Quickly find which chromosome IDs (`1..25`) are present across training subjects."""
    present: set[int] = set()
    for p in npz_paths:
        with np.load(p) as data:
            chroms = data["chrom_id"]
            if chroms.size > 0:
                present.update(int(c) for c in np.unique(chroms).tolist())
        if len(present) >= 25:
            break
    return sorted(present)


def fit_window_set_grammar(
    tier2_root: Path,
    train_sids: set[str],
    window_bp: int,
    min_common_count: int,
    max_merges_per_window: int,
) -> dict[str, Any]:
    """
    Fit leak-free per-window Set-BPE pair merge rules strictly across `train_sids`,
    streaming one chromosome at a time to bound peak memory on full WGS cohorts.
    """
    train_npz_paths = [
        tier2_root / sid / "gen" / "static_variants.npz"
        for sid in sorted(train_sids)
        if (tier2_root / sid / "gen" / "static_variants.npz").is_file()
    ]
    if not train_npz_paths:
        raise FileNotFoundError(f"No training `static_variants.npz` files found in {tier2_root}")

    present_chroms = _discover_present_chroms(train_npz_paths)
    chrom_labels = ", ".join(ID_TO_CHROM.get(c, f"chr{c}") for c in present_chroms)
    print(
        f"[GRAMMAR] Discovered {len(present_chroms)} active chromosome(s) ({chrom_labels}) "
        f"across {len(train_npz_paths):,} training subject(s) (RSS={current_rss_mb():.0f} MB)."
    )

    # -------------------------------------------------------------------------
    # Stage A: Assign contiguous base token IDs (1 .. num_base_tokens - 1)
    #          chromosome-by-chromosome so only 1 chromosome's Counter lives in RAM.
    # -------------------------------------------------------------------------
    next_token_id = 1  # Reserve 0 for PAD / ID-free NTv3 tokens
    base_tokens: dict[str, dict[str, int]] = {}
    # Per-chromosome compact maps for Stage B: chrom_id -> {allele_hash: (tok_id, lin_pos)}
    chrom_hash_to_tok: dict[int, dict[int, tuple[int, int]]] = {}
    observed_windows_set: set[int] = set()

    for c_id in present_chroms:
        c_name = ID_TO_CHROM.get(c_id, f"chr{c_id}")
        t0 = time.monotonic()
        var_counts: Counter[int] = Counter()
        var_pos: dict[int, int] = {}

        for npz_p in train_npz_paths:
            pos_arr, hash_arr = _load_chrom_slice(npz_p, c_id)
            if hash_arr.size == 0:
                continue
            # Vectorized unique per subject if duplicate hashes somehow occurred
            for pos_v, vh in zip(pos_arr.tolist(), hash_arr.tolist()):
                vh_i = int(vh)
                var_counts[vh_i] += 1
                if vh_i not in var_pos:
                    var_pos[vh_i] = int(pos_v)

        common_vh = [vh for vh, cnt in var_counts.items() if cnt >= min_common_count]
        common_vh.sort(key=lambda vh: (var_pos[vh], vh))

        local_map: dict[int, tuple[int, int]] = {}
        for vh in common_vh:
            pos_v = var_pos[vh]
            lin_pos = c_id * CHROM_LINEAR_STRIDE + pos_v
            w_id = linear_window_id(c_id, pos_v, window_bp)
            observed_windows_set.add(w_id)

            tok_id = next_token_id
            next_token_id += 1
            local_map[vh] = (tok_id, lin_pos)
            base_tokens[str(vh)] = {
                "token_id": tok_id,
                "chrom_id": c_id,
                "pos": pos_v,
                "linear_pos": lin_pos,
                "window_id": w_id,
                "train_count": int(var_counts[vh]),
            }

        chrom_hash_to_tok[c_id] = local_map
        dt_s = max(1e-3, time.monotonic() - t0)
        print(
            f"  [GRAMMAR-COUNT:{c_name}] unique_sites={len(var_counts):,} | "
            f"common_base_tokens={len(common_vh):,} | {dt_s:.1f}s | RSS={current_rss_mb():.0f} MB"
        )
        del var_counts, var_pos, common_vh
        gc.collect()

    num_base_tokens = next_token_id

    # -------------------------------------------------------------------------
    # Stage B: Fit Set-BPE pair-merge rules one chromosome at a time, allocating
    #          merged macro-token IDs >= `num_base_tokens` and freeing window
    #          sets immediately after each chromosome finishes.
    # -------------------------------------------------------------------------
    merge_rules_flat: list[list[int]] = []  # [window_id, tok_a, tok_b, new_tok, mid_linear_pos]
    raw_occ = 0
    comp_occ = 0

    for c_id in present_chroms:
        local_map = chrom_hash_to_tok.pop(c_id, {})
        if not local_map:
            continue
        c_name = ID_TO_CHROM.get(c_id, f"chr{c_id}")
        t0 = time.monotonic()

        subj_window_sets: dict[int, list[set[int]]] = defaultdict(list)
        tok_to_pos: dict[int, int] = {tok_id: lin_pos for tok_id, lin_pos in local_map.values()}

        for npz_p in train_npz_paths:
            pos_arr, hash_arr = _load_chrom_slice(npz_p, c_id)
            if hash_arr.size == 0:
                continue
            per_win: dict[int, set[int]] = defaultdict(set)
            for pos_v, vh in zip(pos_arr.tolist(), hash_arr.tolist()):
                hit = local_map.get(int(vh))
                if hit is not None:
                    w_id = linear_window_id(c_id, int(pos_v), window_bp)
                    per_win[w_id].add(hit[0])
            for w_id, t_set in per_win.items():
                if len(t_set) >= 2:
                    subj_window_sets[w_id].append(t_set)

        chrom_merges = 0
        chrom_raw = 0
        chrom_comp = 0

        for w_id in sorted(subj_window_sets.keys()):
            sets_list = subj_window_sets[w_id]
            chrom_raw += sum(len(s) for s in sets_list)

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
                chrom_merges += 1

                for s in sets_list:
                    if best_a in s and best_b in s:
                        s.remove(best_a)
                        s.remove(best_b)
                        s.add(new_tok)

            chrom_comp += sum(len(s) for s in sets_list)

        raw_occ += chrom_raw
        comp_occ += chrom_comp
        c_ratio = (chrom_raw / max(1, chrom_comp)) if chrom_raw > 0 else 1.0
        dt_s = max(1e-3, time.monotonic() - t0)
        print(
            f"  [GRAMMAR-MERGE:{c_name}] windows={len(subj_window_sets):,} | "
            f"merges={chrom_merges:,} | compression={c_ratio:.2f}x | "
            f"{dt_s:.1f}s | RSS={current_rss_mb():.0f} MB"
        )

        del subj_window_sets, tok_to_pos, local_map
        gc.collect()

    observed_windows = sorted(observed_windows_set)
    ratio = (raw_occ / max(1, comp_occ)) if raw_occ > 0 else 1.0
    print(
        f"[GRAMMAR] Complete: base_common_tokens={num_base_tokens - 1:,} | "
        f"merge_rules={len(merge_rules_flat):,} | total_vocab={next_token_id:,} | "
        f"overall_window_compression={ratio:.2f}x (RSS={current_rss_mb():.0f} MB)."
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
    hash_to_base_tok: dict[int, int],
    window_bp: int,
    fallback_seq_len: int,
    ntv3_lookup: dict[int, torch.Tensor] | None,
) -> dict[str, Any]:
    """
    Package unmerged common base tokens and rare variants sorted by `(window_id, linear_pos)`
    using a compact `int -> int` token lookup (`hash_to_base_tok`) rather than string keys.
    """
    with np.load(npz_path) as data:
        chroms = data["chrom_id"].tolist()
        positions = data["pos"].tolist()
        hashes = data["allele_hash"].tolist()
        dosages = data["dosage"].tolist()

    common_rows: list[tuple[int, int, int, float]] = []  # (win_id, lin_pos, base_tok_id, dosage)
    rare_rows: list[tuple[int, int, float, int]] = []    # (win_id, lin_pos, dosage, allele_hash)

    windows_per_chrom = CHROM_LINEAR_STRIDE // window_bp

    for c_id, pos, v_hash, dos in zip(chroms, positions, hashes, dosages):
        vh = int(v_hash)
        c_int = int(c_id)
        p_int = int(pos)
        lin_pos = c_int * CHROM_LINEAR_STRIDE + p_int
        w_id = c_int * windows_per_chrom + (p_int // window_bp)
        tok_id = hash_to_base_tok.get(vh)
        if tok_id is not None:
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
        description="1000 Genomes Step 3 (Memory-bounded chromosome-by-chromosome grammar + static_gen.pt)."
    )
    parser.add_argument("--dataset", type=str, default=DATASET_NAME)
    parser.add_argument("--subjects", nargs="+", default=None)
    parser.add_argument("--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-bp", type=int, default=50_000)
    parser.add_argument("--min-common-count", type=int, default=3)
    parser.add_argument("--max-merges-per-window", type=int, default=32)
    parser.add_argument("--ntv3-dim", type=int, default=64)
    parser.add_argument("--genomic-window-size", type=int, default=1024)
    parser.add_argument("--log-every-subjects", type=int, default=100)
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
    filtered_sids = [s for s in all_sids if (allowed is None or s in allowed)]
    target_sids = filtered_sids[: args.max_subjects] if args.max_subjects > 0 else filtered_sids

    if args.dry_run:
        print(
            f"[DRY-RUN] Would fit chromosome-partitioned 50 kb window grammar and write "
            f"{len(target_sids):,} multi-view `static_gen.pt` tensor(s) under {tier3_root}/<subject_id>/gen/"
        )
        return 0

    grammar_json_path = tier2_root / "gen_haplotype_grammar.json"
    if grammar_json_path.is_file() and not args.rebuild_grammar:
        grammar = json.loads(grammar_json_path.read_text(encoding="utf-8"))
        print(
            f"[GRAMMAR] Loaded existing grammar (vocab={grammar['vocab_size']:,}) "
            f"from {grammar_json_path} (RSS={current_rss_mb():.0f} MB)"
        )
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
    print(f"[GRAMMAR] Wrote compiled runtime merge table -> {compiled_pt_path} (RSS={current_rss_mb():.0f} MB)")

    # Convert verbose nested `base_tokens` JSON dict into a compact `int -> int` map
    # and release the nested metadata dicts before looping over subjects.
    window_bp = int(grammar["window_bp"])
    vocab_size = int(grammar["vocab_size"])
    hash_to_base_tok: dict[int, int] = {
        int(vh_str): int(info["token_id"])
        for vh_str, info in grammar["base_tokens"].items()
    }
    del grammar
    gc.collect()

    written = 0
    t_enc_start = time.monotonic()
    try:
        for idx, sid in enumerate(target_sids, start=1):
            npz_path = tier2_root / sid / "gen" / "static_variants.npz"
            out_gen_dir = get_subject_dir(args.dataset, "3_tensor", sid, "gen")
            pt_path = out_gen_dir / "static_gen.pt"
            if not args.overwrite and pt_path.is_file():
                continue

            payload = build_subject_base_tensor(
                npz_path=npz_path,
                hash_to_base_tok=hash_to_base_tok,
                window_bp=window_bp,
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

            if args.log_every_subjects > 0 and idx % args.log_every_subjects == 0:
                dt_s = max(1e-3, time.monotonic() - t_enc_start)
                print(
                    f"  [TENSORIZE-PROGRESS] {idx:,}/{len(target_sids):,} subjects | "
                    f"written={written:,} | elapsed={dt_s:.1f}s | RSS={current_rss_mb():.0f} MB"
                )

    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    if not args.skip_manifest and written > 0:
        manifest_path = build_tensor_manifest(args.dataset)
        print(f"[MANIFEST] Updated tensor manifest: {manifest_path}")

    print(
        f"\n[SUMMARY] Wrote {written:,} multi-view `static_gen.pt` tensor(s) "
        f"(vocab_size={vocab_size:,}, final RSS={current_rss_mb():.0f} MB)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())