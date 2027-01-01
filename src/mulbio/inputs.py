"""Readers that turn user-supplied files into the payloads each JEPA encoder expects.

Kept deliberately permissive: a genome may arrive as a VCF, a Tier-3 `static_gen.pt`, a
sparse `static_variants.npz` from `2_preprocess.py`, or a two-column text file of
positions and dosages, and all four reach `GenomicJEPA` without the caller converting
anything first. When a compiled Set-BPE grammar (`gen_grammar_compiled.pt`) and/or a
CADD table (`--cadd`, `ntv3_deltas.pt`, or `~/.cache/mulbio/cadd/*/cached_lookup_SNVs.tsv.gz`)
are available, raw VCF and NPZ inputs are compiled directly into 50 kb window sets with
standardized functional CADD vectors attached to rare and novel SNVs.
"""

from __future__ import annotations

import gzip
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from mulbio._env import install_hint
from mulbio.data.genomics_utils import unpack_base_token_hash

GENOMIC_SUFFIXES = (".vcf", ".vcf.gz", ".npz", ".pt", ".tsv", ".csv", ".txt", ".zarr")
IMAGING_SUFFIXES = (".nii", ".nii.gz", ".pt", ".npy")

NIFTI_SUFFIXES = (".nii", ".nii.gz")

_CHROM_LINEAR_STRIDE = 250_000_000
_DEFAULT_WINDOW_BP = 50_000
_DEFAULT_CADD_SCALING: dict[str, tuple[float, float]] = {
    "cadd.phred": (4.5, 4.5),
    "cadd.raw": (0.15, 0.75),
}


class MissingImagingDependency(RuntimeError):
    """Raised when NIfTI I/O is requested but the optional imaging extra is absent."""


def require_nibabel(action: str) -> Any:
    """Import nibabel, or explain how to get it."""
    try:
        import nibabel as nib
    except ImportError as exc:  # pragma: no cover - exercised via the simulated test
        raise MissingImagingDependency(
            f"{action} needs nibabel, which ships in the optional imaging extra.\n"
            f"{install_hint('mulbio[imaging]')}\n"
            "Or choose a .npy output path, which needs only numpy."
        ) from exc
    return nib


def _pad_or_trim(x: torch.Tensor, length: int, pad_value: float = 0.0) -> torch.Tensor:
    if x.shape[-1] >= length:
        return x[..., :length]
    pad = torch.full((*x.shape[:-1], length - x.shape[-1]), pad_value, dtype=x.dtype)
    return torch.cat([x, pad], dim=-1)


def _discover_genomic_companions(
    source_path: Path,
    weights_dir: Path | None = None,
    explicit_grammar: Path | None = None,
) -> tuple[Path | None, Path | None, Path | None]:
    """Auto-discover `(gen_grammar_compiled.pt, gen_haplotype_grammar.json, ntv3_deltas.pt)`."""
    comp_pt: Path | None = None
    gram_json: Path | None = None
    deltas_pt: Path | None = None

    if explicit_grammar is not None and explicit_grammar.is_file():
        if explicit_grammar.suffix == ".json":
            gram_json = explicit_grammar
        else:
            comp_pt = explicit_grammar

    roots: list[Path] = []
    if weights_dir is not None and Path(weights_dir).is_dir():
        roots.append(Path(weights_dir))
    start = source_path if source_path.is_dir() else source_path.parent
    for anc in [start, *list(start.parents)[:5]]:
        if anc.is_dir():
            roots.extend(
                [
                    anc,
                    anc / "3_tensor",
                    anc / "2_preprocessed",
                    anc.parent / "3_tensor",
                    anc.parent / "2_preprocessed",
                ]
            )
    cwd_ds = Path.cwd() / "datasets"
    if cwd_ds.is_dir():
        for c_sub in sorted(cwd_ds.iterdir()):
            if (c_sub / "3_tensor" / "gen_grammar_compiled.pt").is_file():
                roots.append(c_sub / "3_tensor")
                roots.append(c_sub / "2_preprocessed")
                break

    for r in roots:
        if not r.is_dir():
            continue
        if comp_pt is None and (r / "gen_grammar_compiled.pt").is_file():
            comp_pt = r / "gen_grammar_compiled.pt"
        if gram_json is None and (r / "gen_haplotype_grammar.json").is_file():
            gram_json = r / "gen_haplotype_grammar.json"
        if deltas_pt is None and (r / "ntv3_deltas.pt").is_file():
            deltas_pt = r / "ntv3_deltas.pt"
    return comp_pt, gram_json, deltas_pt


def _load_hash_to_base_tok(
    comp_pt: Path | None, gram_json: Path | None
) -> tuple[dict[int, int], int]:
    """Recover `{allele_hash: base_token_id}` and `window_bp` from compiled `.pt` or `.json`."""
    hash_to_tok: dict[int, int] = {}
    win_bp = _DEFAULT_WINDOW_BP

    if comp_pt is not None and comp_pt.is_file():
        try:
            g_pt = torch.load(comp_pt, map_location="cpu", weights_only=True)
            if isinstance(g_pt, dict):
                win_bp = int(g_pt.get("window_bp", win_bp))
                bt = g_pt.get("base_token_hashes")
                if isinstance(bt, torch.Tensor) and bt.ndim == 2 and bt.shape[1] == 2:
                    # Hashes are stored as the signed reading of an unsigned 64-bit
                    # digest, so about half come back negative and must be masked
                    # home before they will match a subject's `allele_hash`.
                    for vh_i, tid_i in bt.tolist():
                        hash_to_tok[unpack_base_token_hash(vh_i)] = int(tid_i)
                elif isinstance(g_pt.get("hash_to_base_tok"), Mapping):
                    for k, v in g_pt["hash_to_base_tok"].items():
                        hash_to_tok[int(k)] = int(v)
        except Exception:
            pass

    if not hash_to_tok and gram_json is not None and gram_json.is_file():
        try:
            raw_g = json.loads(gram_json.read_text(encoding="utf-8"))
            win_bp = int(raw_g.get("window_bp", win_bp))
            for vh_str, info in (raw_g.get("base_tokens") or {}).items():
                hash_to_tok[int(vh_str)] = int(info["token_id"])
        except Exception:
            pass
    return hash_to_tok, win_bp


def _resolve_rare_cadd_vectors(
    rare_alleles: list[tuple[int, int, int, str, str]],
    *,
    deltas_pt: Path | None,
    cadd_path: Path | None,
    ntv3_dim: int | None,
    offline: bool = False,
) -> torch.Tensor | None:
    """Resolve standardized functional vectors `[N_rare, K]` for each rare allele.

    Tried in order: vectors precomputed into `deltas_pt`, then a local CADD
    table, then a per-chromosome shard from the Hugging Face Hub.

    Args:
        rare_alleles: `(allele_hash, chrom_id, pos, ref, alt)` per rare variant.
        deltas_pt: A `ntv3_deltas.pt` mapping allele hashes to vectors, if one
            was built for this cohort.
        cadd_path: A local CADD table to read scores from.
        ntv3_dim: Width to emit. None infers it from the precomputed vectors or
            the sidecar's feature names.
        offline: Resolve only from local files. The Hub fetch below runs by
            default, so a caller that must not touch the network has to say so
            -- `read_genomics(offline=True)` previously did not reach here, and
            the fetch happened anyway.

    Returns:
        `[N_rare, K]` vectors, or None when there are no rare alleles.
    """
    if not rare_alleles:
        return None

    from mulbio.data.genomics_utils import hash_variant_id
    from mulbio.data.variant_annotation import normalize_chrom

    precomputed: dict[int, torch.Tensor] = {}
    sidecar_meta: dict[str, Any] = {}
    if deltas_pt is not None and deltas_pt.is_file():
        try:
            loaded = torch.load(deltas_pt, map_location="cpu", weights_only=True)
            if isinstance(loaded, dict):
                precomputed = {
                    int(k): v.float().flatten()
                    for k, v in loaded.items()
                    if isinstance(v, torch.Tensor)
                }
        except Exception:
            precomputed = {}
        sc_p = deltas_pt.with_suffix(".json")
        if sc_p.is_file():
            try:
                sidecar_meta = json.loads(sc_p.read_text(encoding="utf-8"))
            except Exception:
                sidecar_meta = {}

    fnames: list[str] = list(
        sidecar_meta.get("feature_names") or ["cadd.present", "cadd.phred", "cadd.raw"]
    )
    inferred_k = (
        int(next(iter(precomputed.values())).numel())
        if precomputed
        else (int(ntv3_dim) if ntv3_dim and ntv3_dim > 0 else len(fnames))
    )
    k_dim = int(ntv3_dim) if (ntv3_dim and ntv3_dim > 0) else inferred_k

    cadd_tsvs: list[Path] = []
    cadd_tbi_map: dict[Path, Path] = {}
    if cadd_path is not None and Path(cadd_path).is_file():
        cadd_tsvs.append(Path(cadd_path))
    else:
        if os.environ.get("MULBIO_CADD_CACHE_DIR"):
            c_root = Path(os.environ["MULBIO_CADD_CACHE_DIR"]).expanduser().resolve()
        elif os.environ.get("MULBIO_CACHE_DIR"):
            c_root = Path(os.environ["MULBIO_CACHE_DIR"]).expanduser().resolve() / "cadd"
        else:
            c_root = Path.home() / ".cache" / "mulbio" / "cadd"
        if c_root.is_dir():
            for sub in sorted(c_root.iterdir()):
                cand = sub / "cached_lookup_SNVs.tsv.gz"
                if cand.is_file():
                    cadd_tsvs.append(cand)

    if not cadd_tsvs and os.environ.get("MULBIO_CADD_HF_DISABLE", "").strip().lower() not in ("1", "true", "yes"):
        hf_needed_chroms = sorted({c_id for vh, c_id, _, _, _ in rare_alleles if vh not in precomputed and c_id > 0})
        if hf_needed_chroms:
            from mulbio.hub import download_cadd_chrom_from_hf

            hf_spec = os.environ.get("MULBIO_CADD_HF_SPEC", "hf")
            for c_id in hf_needed_chroms:
                try:
                    gz_path, tbi_path = download_cadd_chrom_from_hf(
                        c_id, spec=hf_spec, local_files_only=offline
                    )
                    cadd_tsvs.append(gz_path)
                    if tbi_path is not None:
                        cadd_tbi_map[gz_path] = tbi_path
                except Exception:  # noqa: BLE001
                    continue

    missing_by_chrom_pos: dict[tuple[int, int], set[int]] = {}
    for vh, c_id, pos_i, ref_s, alt_s in rare_alleles:
        if vh not in precomputed and c_id > 0:
            if (
                not ref_s
                or not alt_s
                or (len(ref_s) == 1 and len(alt_s) == 1)
                or cadd_path is not None
            ):
                missing_by_chrom_pos.setdefault((c_id, pos_i), set()).add(vh)

    cadd_matched: dict[int, tuple[float, float]] = {}
    if missing_by_chrom_pos and cadd_tsvs:
        needed_chroms = {c for c, _ in missing_by_chrom_pos}
        needed_pos_by_c: dict[int, set[int]] = {}
        for c, p in missing_by_chrom_pos:
            needed_pos_by_c.setdefault(c, set()).add(p)

        for tsv_p in cadd_tsvs:
            try:
                if (
                    cadd_path is None
                    and tsv_p.name == "whole_genome_SNVs.tsv.gz"
                    and tsv_p.stat().st_size > 2 * (1024**3)
                ):
                    continue
            except OSError:
                continue
            tbi_p = cadd_tbi_map.get(tsv_p)
            if tbi_p is None:
                cand_tbi = Path(f"{tsv_p}.tbi")
                if cand_tbi.is_file():
                    tbi_p = cand_tbi

            if tbi_p is not None and tbi_p.is_file():
                try:
                    import pysam  # type: ignore[import-untyped]

                    with pysam.TabixFile(str(tsv_p), index=str(tbi_p)) as tbx:
                        contigs = set(tbx.contigs)
                        for (tbx_c, p_val), wanted_vhs in missing_by_chrom_pos.items():
                            if wanted_vhs.issubset(cadd_matched.keys()):
                                continue
                            c_str = "X" if tbx_c == 23 else ("Y" if tbx_c == 24 else str(tbx_c))
                            contig = (
                                c_str
                                if c_str in contigs
                                else (f"chr{c_str}" if f"chr{c_str}" in contigs else None)
                            )
                            if contig is None:
                                continue
                            try:
                                for row in tbx.fetch(contig, p_val - 1, p_val):
                                    cols = row.rstrip("\r\n").split("\t")
                                    if len(cols) < 6:
                                        continue
                                    ref_u, alt_u = cols[2].strip().upper(), cols[3].strip().upper()
                                    vh_cand = hash_variant_id(tbx_c, p_val, ref_u, alt_u)
                                    if vh_cand in wanted_vhs:
                                        try:
                                            raw_f = float(cols[4])
                                            phr_f = float(cols[5])
                                            cadd_matched[vh_cand] = (phr_f, raw_f)
                                        except ValueError:
                                            continue
                            except ValueError:
                                continue
                    continue
                except Exception:  # noqa: BLE001
                    pass

            opener = gzip.open if tsv_p.name.endswith((".gz", ".bgz")) else open
            try:
                with opener(tsv_p, "rt", encoding="utf-8", errors="replace") as fh:  # type: ignore[operator]
                    for line in fh:
                        if not line or line.startswith("#"):
                            continue
                        cols = line.rstrip("\r\n").split("\t")
                        if len(cols) < 6:
                            continue
                        c_norm = normalize_chrom(cols[0])
                        if c_norm is None or c_norm not in needed_chroms:
                            continue
                        try:
                            p_val = int(cols[1])
                        except ValueError:
                            continue
                        if p_val not in needed_pos_by_c[c_norm]:
                            continue
                        ref_u, alt_u = cols[2].strip().upper(), cols[3].strip().upper()
                        vh_cand = hash_variant_id(c_norm, p_val, ref_u, alt_u)
                        if vh_cand in missing_by_chrom_pos.get((c_norm, p_val), set()):
                            try:
                                raw_f = float(cols[4])
                                phr_f = float(cols[5])
                                cadd_matched[vh_cand] = (phr_f, raw_f)
                            except ValueError:
                                continue
            except Exception:
                continue

    if not precomputed and not cadd_matched:
        return None

    scaling = sidecar_meta.get("scaling") or {}

    def _scale_val(feat_key: str, val: float) -> float:
        st = scaling.get(feat_key)
        if isinstance(st, Mapping):
            med = float(st.get("median", 0.0))
            sc = max(float(st.get("scale", 1.0)), 1e-6)
            return (val - med) / sc
        def_med, def_sc = _DEFAULT_CADD_SCALING.get(feat_key, (0.0, 1.0))
        return (val - def_med) / max(def_sc, 1e-6)

    out = torch.zeros((len(rare_alleles), k_dim), dtype=torch.float32)
    any_hit = False
    for idx, (vh, _cid, _pos, _ref, _alt) in enumerate(rare_alleles):
        if vh in precomputed:
            vec = precomputed[vh]
            w = min(k_dim, int(vec.numel()))
            out[idx, :w] = vec[:w]
            any_hit = True
        elif vh in cadd_matched:
            phr_v, raw_v = cadd_matched[vh]
            row_vec = torch.zeros((max(k_dim, len(fnames)),), dtype=torch.float32)
            placed = False
            for j, fn in enumerate(fnames):
                if fn in ("cadd.present", "cadd_indel.present"):
                    row_vec[j] = 1.0
                    placed = True
                elif fn in ("cadd.phred", "cadd_indel.phred"):
                    row_vec[j] = _scale_val(fn, phr_v)
                    placed = True
                elif fn in ("cadd.raw", "cadd_indel.raw"):
                    row_vec[j] = _scale_val(fn, raw_v)
                    placed = True
            if not placed and k_dim >= 3:
                row_vec[0] = 1.0
                row_vec[1] = _scale_val("cadd.phred", phr_v)
                row_vec[2] = _scale_val("cadd.raw", raw_v)
            elif not placed and k_dim >= 1:
                row_vec[0] = _scale_val("cadd.phred", phr_v)
            out[idx] = row_vec[:k_dim]
            any_hit = True

    return out if any_hit else None


def _compile_alleles_to_window_pack(
    alleles: list[tuple[int, int, int, float, str, str]],
    *,
    comp_pt: Path | None,
    gram_json: Path | None,
    deltas_pt: Path | None,
    cadd_path: Path | None,
    ntv3_dim: int | None,
    num_windows: int = 256,
    max_tokens_per_window: int = 16,
    offline: bool = False,
) -> dict[str, torch.Tensor] | None:
    """Compile `(chrom_id, pos, allele_hash, dosage, ref, alt)` records into `encode_windows` tensors."""
    hash_to_tok, win_bp = _load_hash_to_base_tok(comp_pt, gram_json)
    wins_per_chrom = _CHROM_LINEAR_STRIDE // win_bp

    common_rows: list[tuple[int, int, int, float]] = []
    rare_rows: list[tuple[int, int, float, int, int, int, str, str]] = []
    for c_id, pos_i, vh, dos, ref_s, alt_s in alleles:
        if dos <= 0.0:
            continue
        eff_c = max(1, int(c_id))
        lin_p = eff_c * _CHROM_LINEAR_STRIDE + int(pos_i)
        w_id = eff_c * wins_per_chrom + (int(pos_i) // win_bp)
        tok_id = hash_to_tok.get(vh) if (vh != 0 and hash_to_tok) else None
        if tok_id is not None and tok_id > 0:
            common_rows.append((w_id, lin_p, tok_id, float(dos)))
        else:
            rare_rows.append((w_id, lin_p, float(dos), vh, eff_c, int(pos_i), ref_s, alt_s))

    common_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    rare_rows.sort(key=lambda r: (r[0], r[1]))

    rare_deltas = _resolve_rare_cadd_vectors(
        [(r[3], r[4], r[5], r[6], r[7]) for r in rare_rows],
        deltas_pt=deltas_pt,
        cadd_path=cadd_path,
        ntv3_dim=ntv3_dim,
        offline=offline,
    )

    has_grammar = comp_pt is not None and comp_pt.is_file()
    if not has_grammar and rare_deltas is None and not hash_to_tok:
        return None

    eff_k = (
        int(rare_deltas.shape[-1])
        if rare_deltas is not None
        else (int(ntv3_dim) if ntv3_dim and ntv3_dim > 0 else 64)
    )
    raw_tier3_like: dict[str, Any] = {
        "is_static": True,
        "window_bp": win_bp,
        "common_window_ids": torch.tensor([r[0] for r in common_rows], dtype=torch.long),
        "common_positions": torch.tensor([r[1] for r in common_rows], dtype=torch.long),
        "common_base_token_ids": torch.tensor([r[2] for r in common_rows], dtype=torch.long),
        "common_dosages": torch.tensor([r[3] for r in common_rows], dtype=torch.float32),
        "rare_window_ids": torch.tensor([r[0] for r in rare_rows], dtype=torch.long),
        "rare_positions": torch.tensor([r[1] for r in rare_rows], dtype=torch.long),
        "rare_dosages": torch.tensor([r[2] for r in rare_rows], dtype=torch.float32),
    }
    if rare_deltas is not None:
        raw_tier3_like["rare_ntv3_delta"] = rare_deltas

    from mulbio.data.genomic_views import (
        GenomicWindowViewConfig,
        StochasticGenomicViewCompiler,
    )

    view_cfg = GenomicWindowViewConfig(
        num_windows=num_windows,
        max_tokens_per_window=max_tokens_per_window,
        ntv3_dim=eff_k,
    )
    compiler = StochasticGenomicViewCompiler(comp_pt, cfg=view_cfg, is_train=False)
    compiled = compiler.compile_subject_payload(raw_tier3_like)
    return {
        "window_coords": compiled["window_coords"].unsqueeze(0),
        "window_valid_mask": compiled["window_valid_mask"].unsqueeze(0),
        "token_ids": compiled["student_token_ids"].unsqueeze(0),
        "dosages": compiled["student_dosages"].unsqueeze(0),
        "ntv3_deltas": compiled["student_ntv3_deltas"].unsqueeze(0),
        "is_ntv3_only": compiled["student_is_ntv3_only"].unsqueeze(0),
        "token_mask": compiled["student_token_mask"].unsqueeze(0),
    }


def _compile_tier3_static_gen_pt(
    payload: Mapping[str, Any],
    *,
    comp_pt: Path | None,
    ntv3_dim: int | None,
    num_windows: int = 256,
    max_tokens_per_window: int = 16,
) -> dict[str, torch.Tensor]:
    from mulbio.data.genomic_views import (
        GenomicWindowViewConfig,
        StochasticGenomicViewCompiler,
    )

    r_ntv3 = payload.get("rare_ntv3_delta")
    eff_k = (
        int(r_ntv3.shape[-1])
        if isinstance(r_ntv3, torch.Tensor) and r_ntv3.ndim == 2 and r_ntv3.shape[-1] > 0
        else (int(ntv3_dim) if ntv3_dim and ntv3_dim > 0 else 64)
    )
    view_cfg = GenomicWindowViewConfig(
        num_windows=num_windows,
        max_tokens_per_window=max_tokens_per_window,
        ntv3_dim=eff_k,
    )
    compiler = StochasticGenomicViewCompiler(comp_pt, cfg=view_cfg, is_train=False)
    compiled = compiler.compile_subject_payload(dict(payload))
    return {
        "window_coords": compiled["window_coords"].unsqueeze(0),
        "window_valid_mask": compiled["window_valid_mask"].unsqueeze(0),
        "token_ids": compiled["student_token_ids"].unsqueeze(0),
        "dosages": compiled["student_dosages"].unsqueeze(0),
        "ntv3_deltas": compiled["student_ntv3_deltas"].unsqueeze(0),
        "is_ntv3_only": compiled["student_is_ntv3_only"].unsqueeze(0),
        "token_mask": compiled["student_token_mask"].unsqueeze(0),
    }


def read_genomics(
    path: Path,
    num_variants: int = 1024,
    sample: str | None = None,
    *,
    grammar_path: Path | None = None,
    cadd_path: Path | str | None = None,
    weights_dir: Path | None = None,
    cache_dir: Path | None = None,
    offline: bool = False,
    ntv3_dim: int | None = None,
    num_windows: int = 256,
    max_tokens_per_window: int = 16,
) -> dict[str, torch.Tensor]:
    """Load genomic variants for `GenomicJEPA`, compiling Set-BPE windows + rare CADD vectors when available."""
    path = Path(path)
    if path.is_dir():
        for cand in (
            path / "gen" / "static_gen.pt",
            path / "static_gen.pt",
            path / "gen" / "static_variants.npz",
            path / "static_variants.npz",
        ):
            if cand.is_file():
                path = cand
                break

    name = path.name.lower()
    resolved_cadd: Path | None = None
    if cadd_path is not None:
        cadd_s = str(cadd_path).strip()
        if cadd_s.lower() == "hf" or cadd_s.lower().startswith("hf:"):
            from mulbio.hub import download_cadd_from_hf

            resolved_cadd = download_cadd_from_hf(
                cadd_s, cache_dir=cache_dir, local_files_only=offline
            )
        else:
            resolved_cadd = Path(cadd_s).expanduser()
    elif os.environ.get("MULBIO_CADD_HF_REPO"):
        from mulbio.hub import download_cadd_from_hf

        try:
            resolved_cadd = download_cadd_from_hf(
                "hf", cache_dir=cache_dir, local_files_only=offline
            )
        except Exception:
            resolved_cadd = None

    comp_pt, gram_json, deltas_pt = _discover_genomic_companions(
        path, weights_dir=weights_dir, explicit_grammar=grammar_path
    )
    window_pack: dict[str, torch.Tensor] | None = None
    alleles_parsed: list[tuple[int, int, int, float, str, str]] = []

    if name.endswith(".pt"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(f"{path} does not contain a payload dict")

        if "common_window_ids" in payload or "rare_window_ids" in payload:
            window_pack = _compile_tier3_static_gen_pt(
                payload,
                comp_pt=comp_pt,
                ntv3_dim=ntv3_dim,
                num_windows=num_windows,
                max_tokens_per_window=max_tokens_per_window,
            )
            c_p = torch.as_tensor(payload.get("common_positions", torch.empty(0))).flatten().long()
            c_d = torch.as_tensor(payload.get("common_dosages", torch.empty(0))).flatten().float()
            r_p = torch.as_tensor(payload.get("rare_positions", torch.empty(0))).flatten().long()
            r_d = torch.as_tensor(payload.get("rare_dosages", torch.empty(0))).flatten().float()
            pos = torch.cat([c_p, r_p], dim=0)
            dos = torch.cat([c_d, r_d], dim=0)
            if pos.numel() == 0 and "positions" in payload and "dosages" in payload:
                pos = torch.as_tensor(payload["positions"]).flatten().long()
                dos = torch.as_tensor(payload["dosages"]).flatten().float()
        else:
            for pk, dk in (
                ("positions", "dosages"),
                ("pos", "dosage"),
                ("variant_pos", "variant_dosage"),
            ):
                if pk in payload and dk in payload:
                    pos = torch.as_tensor(payload[pk]).flatten().long()
                    dos = torch.as_tensor(payload[dk]).flatten().float()
                    break
            else:
                raise ValueError(
                    f"{path} has no positions/dosages pair; keys={sorted(payload)[:8]}"
                )

    elif name.endswith(".npz"):
        import numpy as np

        with np.load(path) as data:
            keys = set(data.files)
            pos_key = next(
                (k for k in ("pos", "positions", "variant_pos") if k in keys), None
            )
            dos_key = next(
                (k for k in ("dosage", "dosages", "alt_dosage") if k in keys), None
            )
            if pos_key is None or dos_key is None:
                raise ValueError(
                    f"{path} lacks position/dosage arrays; found {sorted(keys)[:8]}"
                )
            pos_raw = data[pos_key].reshape(-1)
            dos_raw = data[dos_key].reshape(-1)
            pos = torch.as_tensor(pos_raw).flatten().long()
            dos = torch.as_tensor(dos_raw).flatten().float()
            if "chrom_id" in keys and "allele_hash" in keys:
                c_arr = data["chrom_id"].reshape(-1).tolist()
                h_arr = data["allele_hash"].reshape(-1).tolist()
                for c_v, p_v, h_v, d_v in zip(
                    c_arr, pos_raw.tolist(), h_arr, dos_raw.tolist(), strict=True
                ):
                    alleles_parsed.append((int(c_v), int(p_v), int(h_v), float(d_v), "", ""))

    elif name.endswith((".vcf", ".vcf.gz")):
        pos, dos, alleles_parsed = _read_vcf_with_alleles(
            path,
            num_variants=num_variants,
            sample=sample,
            unlimited_for_windows=bool(
                comp_pt is not None
                or gram_json is not None
                or deltas_pt is not None
                or resolved_cadd is not None
            ),
        )

    elif name.endswith((".tsv", ".csv", ".txt")):
        sep = "," if name.endswith(".csv") else None
        rows = [
            ln.split(sep) if sep else ln.split()
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
        pos = torch.tensor([int(float(r[0])) for r in rows], dtype=torch.long)
        dos = torch.tensor([float(r[1]) for r in rows], dtype=torch.float32)
    else:
        raise ValueError(
            f"unsupported genomic input {path.suffix!r}; expected one of {GENOMIC_SUFFIXES}"
        )

    if alleles_parsed and window_pack is None:
        window_pack = _compile_alleles_to_window_pack(
            alleles_parsed,
            comp_pt=comp_pt,
            gram_json=gram_json,
            deltas_pt=deltas_pt,
            cadd_path=resolved_cadd,
            ntv3_dim=ntv3_dim,
            num_windows=num_windows,
            max_tokens_per_window=max_tokens_per_window,
            offline=offline,
        )

    if pos.numel() == 0:
        if window_pack is not None:
            pos = torch.zeros(1, dtype=torch.long)
            dos = torch.zeros(1, dtype=torch.float32)
        else:
            raise ValueError(f"{path} yielded no variants")

    order = torch.argsort(pos)
    pos, dos = pos[order], dos[order]
    out_dict: dict[str, torch.Tensor] = {
        "positions": _pad_or_trim(
            pos.unsqueeze(0), num_variants, pad_value=int(pos[-1])
        ),
        "dosages": _pad_or_trim(dos.unsqueeze(0), num_variants, pad_value=0.0),
        "n_variants_read": torch.tensor(int(order.numel())),
    }
    if window_pack is not None:
        out_dict.update(window_pack)
    return out_dict


def _read_vcf(
    path: Path, num_variants: int, sample: str | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backwards-compatible flat VCF reader returning `(positions, dosages)`."""
    pos, dos, _ = _read_vcf_with_alleles(
        path, num_variants=num_variants, sample=sample, unlimited_for_windows=False
    )
    return pos, dos


def _read_vcf_with_alleles(
    path: Path,
    num_variants: int,
    sample: str | None,
    *,
    unlimited_for_windows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int, float, str, str]]]:
    """Stream a VCF into flat `(positions, dosages)` plus `(chrom_id, pos, allele_hash, dosage, ref, alt)`."""
    from mulbio.data.genomics_utils import hash_variant_id
    from mulbio.data.variant_annotation import normalize_chrom

    cap = max(num_variants, 250_000) if unlimited_for_windows else num_variants
    opener = gzip.open if path.name.endswith(".gz") else open
    positions: list[int] = []
    dosages: list[float] = []
    alleles: list[tuple[int, int, int, float, str, str]] = []
    sample_col: int | None = None

    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:  # type: ignore[operator]
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\n").split("\t")
                if sample and sample in cols:
                    sample_col = cols.index(sample)
                elif len(cols) > 9:
                    sample_col = 9
                continue
            if len(positions) >= cap:
                break
            f = line.rstrip("\n").split("\t")
            if len(f) < 5:
                continue
            try:
                pos_v = int(f[1])
            except ValueError:
                continue
            ref = f[3].strip().upper()
            alts = [a.strip().upper() for a in f[4].split(",") if a.strip()]
            c_id = normalize_chrom(f[0]) or 1

            if sample_col is not None and len(f) > sample_col:
                gt = f[sample_col].split(":", 1)[0].replace("|", "/")
                gt_toks = gt.split("/")
                alt_counts: dict[int, int] = {}
                for a_tok in gt_toks:
                    if a_tok.isdigit() and 1 <= int(a_tok) <= len(alts):
                        alt_counts[int(a_tok)] = alt_counts.get(int(a_tok), 0) + 1
                total_dose = float(sum(alt_counts.values()))
                if len(positions) < num_variants:
                    positions.append(pos_v)
                    dosages.append(total_dose)
                for alt_idx, cnt in sorted(alt_counts.items()):
                    alt_s = alts[alt_idx - 1]
                    if not alt_s.startswith("<") and alt_s != ".":
                        vh = hash_variant_id(c_id, pos_v, ref, alt_s)
                        alleles.append((c_id, pos_v, vh, float(min(2, cnt)), ref, alt_s))
            else:
                if len(positions) < num_variants:
                    positions.append(pos_v)
                    dosages.append(0.0)

    return (
        torch.tensor(positions, dtype=torch.long),
        torch.tensor(dosages, dtype=torch.float32),
        alleles,
    )


def read_imaging(
    path: Path, patch_size: int = 8, grid: int = 64
) -> dict[str, torch.Tensor]:
    """Load a volume and patchify it for `ImagingJEPA.encode`."""
    from mulbio.data.imaging import extract_3d_patches

    path = Path(path)
    name = path.name.lower()
    if name.endswith(NIFTI_SUFFIXES):
        import numpy as np

        nib = require_nibabel(f"Reading {path.name}")
        img = nib.as_closest_canonical(nib.load(str(path)))
        arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
        vol = torch.from_numpy(arr)[None, None]
        affine = torch.from_numpy(np.asarray(img.affine, dtype=np.float32))
    elif name.endswith(".npy"):
        import numpy as np

        vol = torch.from_numpy(np.load(path).astype("float32"))[None, None]
        affine = torch.eye(4)
    elif name.endswith(".pt"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        vol = (
            payload["volume"]
            if isinstance(payload, dict) and "volume" in payload
            else payload
        )
        vol = torch.as_tensor(vol).float()
        while vol.ndim < 5:
            vol = vol.unsqueeze(0)
        affine = torch.eye(4)
    else:
        raise ValueError(
            f"unsupported imaging input {path.suffix!r}; expected one of {IMAGING_SUFFIXES}"
        )

    vol = torch.nn.functional.interpolate(
        vol, size=(grid, grid, grid), mode="trilinear", align_corners=False
    )
    lo, hi = float(vol.min()), float(vol.max())
    if hi > lo:
        vol = (vol - lo) / (hi - lo)
    return {
        "volume": vol,
        "patches": extract_3d_patches(vol, patch_size=patch_size),
        "affine": affine,
    }


def read_ehr_tab(path: Path, max_events: int = 256) -> dict[str, torch.Tensor]:
    """Load a tabular trajectory as code/value/timestamp tensors."""
    path = Path(path)
    if path.name.endswith(".pt"):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        codes = torch.as_tensor(payload["code_ids"]).flatten().long()
        values = torch.as_tensor(payload["values"]).flatten().float()
        times = (
            torch.as_tensor(payload.get("timestamps", torch.zeros_like(values)))
            .flatten()
            .float()
        )
    elif path.suffix in (".csv", ".tsv"):
        sep = "," if path.suffix == ".csv" else "\t"
        rows = [
            ln.split(sep)
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lower().startswith(("code", "#"))
        ]
        codes = torch.tensor([int(float(r[0])) for r in rows], dtype=torch.long)
        values = torch.tensor([float(r[1]) for r in rows], dtype=torch.float32)
        times = torch.tensor(
            [float(r[2]) if len(r) > 2 else 0.0 for r in rows], dtype=torch.float32
        )
    else:
        raise ValueError(
            f"unsupported tabular input {path.suffix!r}; expected .pt, .csv or .tsv"
        )

    return {
        "code_ids": _pad_or_trim(codes.unsqueeze(0), max_events, pad_value=0).long(),
        "values": _pad_or_trim(values.unsqueeze(0), max_events, pad_value=0.0),
        "timestamps": _pad_or_trim(times.unsqueeze(0), max_events, pad_value=0.0),
    }
