"""Interactive in-shell TUI explorer for MulBio genomic data across all 3 tiers."""

from __future__ import annotations

import argparse
import curses
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np

CHROM_LINEAR_STRIDE = 250_000_000
DEFAULT_WINDOW_BP = 50_000
SPARK_CHARS = " ▁▂▃▄▅▆▇█"

CHROM_TO_ID: dict[str, int] = {
    **{str(i): i for i in range(1, 23)},
    **{f"chr{i}": i for i in range(1, 23)},
    "X": 23,
    "chrX": 23,
    "Y": 24,
    "chrY": 24,
    "MT": 25,
    "M": 25,
    "chrM": 25,
    "chrMT": 25,
}
ID_TO_CHROM: dict[int, str] = {
    **{i: f"chr{i}" for i in range(1, 23)},
    23: "chrX",
    24: "chrY",
    25: "chrM",
}
ID_TO_SHORT: dict[int, str] = {
    **{i: str(i) for i in range(1, 23)},
    23: "X",
    24: "Y",
    25: "M",
}

_DECOMPRESS_BIN: str | None = shutil.which("pigz") or shutil.which("gzip")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BaseVariantItem:
    pos: int  # 1-based intra-chromosome bp coordinate
    linear_pos: int  # chrom_id * 250_000_000 + pos
    dosage: float  # 1.0 (het) or 2.0 (hom-alt)
    base_token_id: int  # >0 if common vocabulary token, 0 if rare/unindexed
    allele_hash: int = 0
    allele_label: str = ""  # e.g. "T>C" when available from VCF or catalog
    ntv3_norm: float = 0.0  # L2 norm of precomputed NTv3 delta vector
    cadd_phred: float | None = None  # Raw CADD PHRED score when available


@dataclass
class WindowRecord:
    window_id: int
    chrom_id: int
    start_bp: int
    end_bp: int
    common_items: list[BaseVariantItem] = field(default_factory=list)
    rare_items: list[BaseVariantItem] = field(default_factory=list)

    @property
    def total_variants(self) -> int:
        return len(self.common_items) + len(self.rare_items)

    @property
    def het_count(self) -> int:
        return sum(
            1 for it in (*self.common_items, *self.rare_items) if it.dosage < 1.5
        )

    @property
    def hom_count(self) -> int:
        return sum(
            1 for it in (*self.common_items, *self.rare_items) if it.dosage >= 1.5
        )


@dataclass(frozen=True)
class CompiledViewToken:
    kind: str  # "MACRO", "BASE", "NTv3-DEMOTED", "RARE-NTv3"
    token_id: int  # >0 for ID pathway, 0 for ID-free NTv3 pathway
    pos_bp: int  # Intra-chromosome physical bp (midpoint for macro-tokens)
    dosage: float
    member_count: int  # Number of underlying base variants merged into this token
    ntv3_norm: float
    detail: str


@dataclass
class CompiledGrammarBundle:
    window_bp: int = DEFAULT_WINDOW_BP
    vocab_size: int = 0
    num_base_tokens: int = 0
    ntv3_dim: int = 64
    has_ntv3: bool = False
    # window_id -> list of (tok_a, tok_b, new_tok, mid_linear_pos)
    rules_by_window: dict[int, list[tuple[int, int, int, int]]] = field(
        default_factory=dict
    )
    # base_token_id -> L2 norm of NTv3 delta vector
    base_ntv3_norms: dict[int, float] = field(default_factory=dict)
    # Optional allele_hash -> base_token_id (populated when JSON grammar is available)
    hash_to_base_tok: dict[int, int] = field(default_factory=dict)
    base_tok_to_hash: dict[int, int] = field(default_factory=dict)
    source_path: str = "none"


@dataclass
class SubjectGenomeBundle:
    title: str
    tier_label: str
    window_bp: int
    windows: list[WindowRecord]
    grammar: CompiledGrammarBundle
    catalog_path: Path | None = None
    ntv3_deltas_path: Path | None = None
    cadd_tsv_paths: list[Path] = field(default_factory=list)
    vcf_path: Path | None = None
    vcf_samples: list[str] = field(default_factory=list)
    active_sample_idx: int = 0


# ---------------------------------------------------------------------------
# Streaming & Format Loaders
# ---------------------------------------------------------------------------
def _open_lines(path: Path) -> Iterator[IO[str]]:
    is_gz = path.name.lower().endswith(".gz")
    proc: subprocess.Popen[str] | None = None
    fh: IO[str] | None = None
    try:
        if is_gz and _DECOMPRESS_BIN is not None:
            proc = subprocess.Popen(
                [_DECOMPRESS_BIN, "-dc", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1024 * 1024,
            )
            assert proc.stdout is not None
            yield proc.stdout
        elif is_gz:
            fh = gzip.open(path, "rt", encoding="utf-8", errors="replace")
            yield fh
        else:
            fh = open(path, encoding="utf-8", errors="replace")
            yield fh
    finally:
        if fh is not None:
            fh.close()
        if proc is not None:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


def _hash_variant(chrom_id: int, pos: int, ref: str, alt: str) -> int:
    payload = f"{chrom_id}:{pos}:{ref}:{alt}".encode("ascii", errors="ignore")
    return struct.unpack("<Q", hashlib.blake2b(payload, digest_size=8).digest())[0]


def decode_window_id(w_id: int, window_bp: int) -> tuple[int, int, int]:
    """Invert `linear_window_id` -> `(chrom_id, start_bp, end_bp)`."""
    wins_per_chrom = CHROM_LINEAR_STRIDE // window_bp
    chrom_id = int(w_id) // wins_per_chrom
    offset = int(w_id) % wins_per_chrom
    start_bp = offset * window_bp
    return chrom_id, start_bp, start_bp + window_bp


def parse_region_spec(region: str | None) -> tuple[int | None, int | None, int | None]:
    """Parse `chr19` or `chr19:44,800,000-45,000,000` -> `(chrom_id, start_bp, end_bp)`."""
    if not region or not region.strip():
        return None, None, None
    s = region.strip().replace(",", "")
    if ":" not in s:
        c_id = CHROM_TO_ID.get(s)
        if c_id is None:
            raise ValueError(f"Unrecognized chromosome in region: {region}")
        return c_id, None, None

    c_part, span_part = s.split(":", 1)
    c_id = CHROM_TO_ID.get(c_part)
    if c_id is None:
        raise ValueError(f"Unrecognized chromosome in region: {region}")
    if "-" in span_part:
        lo_s, hi_s = span_part.split("-", 1)
        return c_id, int(lo_s), int(hi_s)
    center = int(span_part)
    return c_id, max(0, center - 25_000), center + 25_000


def _default_cadd_cache_root() -> Path:
    override = os.environ.get("MULBIO_CADD_CACHE_DIR") or os.environ.get("MULBIO_CACHE_DIR")
    if override:
        base = Path(override).expanduser().resolve()
        return base if base.name == "cadd" else (base / "cadd")
    return Path.home() / ".cache" / "mulbio" / "cadd"


def discover_ntv3_deltas_path(target_path: Path) -> Path | None:
    """Walk parent directories of `target_path` to locate `2_preprocessed/ntv3_deltas.pt`."""
    start = target_path if target_path.is_dir() else target_path.parent
    ancestors = [start] + list(start.parents)[:5]
    for anc in ancestors:
        if not anc.is_dir():
            continue
        for cand_root in (
            anc,
            anc / "2_preprocessed",
            anc.parent / "2_preprocessed",
        ):
            cand = cand_root / "ntv3_deltas.pt"
            if cand.is_file():
                return cand
    return None


def load_cadd_phred_from_deltas(deltas_pt_path: Path | None) -> dict[int, float]:
    """Recover unstandardized raw CADD PHRED scores `{allele_hash: phred}` from `ntv3_deltas.pt` + `.json`."""
    if deltas_pt_path is None or not deltas_pt_path.is_file():
        return {}
    sidecar_p = deltas_pt_path.with_suffix(".json")
    phred_idx: int | None = None
    present_idx: int | None = None
    median = 0.0
    scale = 1.0

    if sidecar_p.is_file():
        try:
            meta = json.loads(sidecar_p.read_text(encoding="utf-8"))
            fnames = [str(x) for x in (meta.get("feature_names") or [])]
            for cand_name in ("cadd.phred", "cadd_indel.phred"):
                if cand_name in fnames:
                    phred_idx = fnames.index(cand_name)
                    prefix = cand_name.split(".", 1)[0]
                    pres_name = f"{prefix}.present"
                    if pres_name in fnames:
                        present_idx = fnames.index(pres_name)
                    st = (meta.get("scaling") or {}).get(cand_name) or {}
                    median = float(st.get("median", 0.0))
                    scale = float(st.get("scale", 1.0))
                    break
        except Exception:
            return {}

    if phred_idx is None:
        return {}

    try:
        import torch

        table = torch.load(deltas_pt_path, map_location="cpu", weights_only=True)
    except Exception:
        return {}
    if not isinstance(table, dict):
        return {}

    out: dict[int, float] = {}
    for vh, vec in table.items():
        if not isinstance(vec, torch.Tensor) or vec.numel() <= phred_idx:
            continue
        flat = vec.float().flatten()
        if (
            present_idx is not None
            and present_idx < flat.numel()
            and float(flat[present_idx].item()) < 0.5
        ):
            continue
        raw_phred = float(flat[phred_idx].item()) * scale + median
        if raw_phred >= 0.0:
            out[int(vh)] = round(raw_phred, 2)
    return out


def discover_cadd_subset_tsvs(
    explicit_cadd: Path | None = None,
    deltas_pt_path: Path | None = None,
) -> list[Path]:
    """Return local CADD TSV files suitable for fast streaming lookup (`cached_lookup_SNVs.tsv.gz` or `--cadd`)."""
    if explicit_cadd is not None and explicit_cadd.is_file():
        return [explicit_cadd]

    preferred_build = ""
    if deltas_pt_path is not None and deltas_pt_path.with_suffix(".json").is_file():
        try:
            meta = json.loads(deltas_pt_path.with_suffix(".json").read_text(encoding="utf-8"))
            preferred_build = str(meta.get("genome_build") or "").strip().upper()
        except Exception:
            preferred_build = ""

    cache_root = _default_cadd_cache_root()
    if not cache_root.is_dir():
        return []

    found: list[tuple[int, Path]] = []
    for sub in sorted(cache_root.iterdir()):
        if not sub.is_dir():
            continue
        subset_p = sub / "cached_lookup_SNVs.tsv.gz"
        if subset_p.is_file():
            prio = 0 if (preferred_build and preferred_build in sub.name.upper()) else 1
            found.append((prio, subset_p))
    found.sort(key=lambda item: (item[0], str(item[1])))
    return [p for _, p in found]


def format_cadd_phred(phred: float | None) -> str:
    if phred is None:
        return "—"
    return f"{phred:.1f}"


def matches_cadd_filter(phred: float | None, query_low: str) -> tuple[bool, bool]:
    """Return `(is_cadd_threshold_query, matched)` for queries like `cadd>=20`, `phred>15`, `cadd<=10`."""
    m = re.fullmatch(r"(?:cadd|phred)\s*(>=|<=|>|<|=)\s*(\d+(?:\.\d+)?)", query_low)
    if not m:
        return False, False
    if phred is None:
        return True, False
    op, thr = m.group(1), float(m.group(2))
    if op == ">=":
        return True, phred >= thr
    if op == ">":
        return True, phred > thr
    if op == "<=":
        return True, phred <= thr
    if op == "<":
        return True, phred < thr
    return True, abs(phred - thr) < 0.05


def discover_companion_artifacts(
    target_path: Path,
) -> tuple[Path | None, Path | None, Path | None]:
    """
    Walk parent directories of `target_path` to auto-discover:
      - `gen_grammar_compiled.pt`
      - `gen_haplotype_grammar.json`
      - `unique_variants.tsv.gz`
    """
    compiled_pt: Path | None = None
    grammar_json: Path | None = None
    catalog_tsv: Path | None = None

    ancestors = [target_path] + list(target_path.parents)[:5]
    for anc in ancestors:
        if not anc.is_dir():
            continue
        for candidate_root in (
            anc,
            anc / "3_tensor",
            anc / "2_preprocessed",
            anc.parent / "3_tensor",
            anc.parent / "2_preprocessed",
        ):
            if not candidate_root.is_dir():
                continue
            if (
                compiled_pt is None
                and (candidate_root / "gen_grammar_compiled.pt").is_file()
            ):
                compiled_pt = candidate_root / "gen_grammar_compiled.pt"
            if (
                grammar_json is None
                and (candidate_root / "gen_haplotype_grammar.json").is_file()
            ):
                grammar_json = candidate_root / "gen_haplotype_grammar.json"
            if (
                catalog_tsv is None
                and (candidate_root / "unique_variants.tsv.gz").is_file()
            ):
                catalog_tsv = candidate_root / "unique_variants.tsv.gz"
    return compiled_pt, grammar_json, catalog_tsv


def load_grammar_bundle(
    compiled_pt_path: Path | None,
    grammar_json_path: Path | None,
) -> CompiledGrammarBundle:
    bundle = CompiledGrammarBundle()
    if compiled_pt_path is not None and compiled_pt_path.is_file():
        import torch

        g_data = torch.load(compiled_pt_path, map_location="cpu", weights_only=True)
        bundle.window_bp = int(g_data.get("window_bp", DEFAULT_WINDOW_BP))
        bundle.vocab_size = int(g_data.get("vocab_size", 0))
        bundle.num_base_tokens = int(g_data.get("num_base_tokens", 0))
        bundle.ntv3_dim = int(g_data.get("ntv3_dim", 64))
        bundle.has_ntv3 = bool(g_data.get("has_ntv3", False))
        bundle.source_path = compiled_pt_path.name

        rules_t = g_data.get("merge_rules")
        if isinstance(rules_t, torch.Tensor) and rules_t.numel() > 0:
            for row in rules_t.tolist():
                w_id, ta, tb, t_new, m_pos = (
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                )
                bundle.rules_by_window.setdefault(w_id, []).append(
                    (ta, tb, t_new, m_pos)
                )

        ntv3_t = g_data.get("base_ntv3_deltas")
        if isinstance(ntv3_t, torch.Tensor) and ntv3_t.numel() > 0 and bundle.has_ntv3:
            norms = torch.linalg.vector_norm(ntv3_t.float(), ord=2, dim=-1).tolist()
            bundle.base_ntv3_norms = {
                i: float(v) for i, v in enumerate(norms) if v > 0.0
            }

    if grammar_json_path is not None and grammar_json_path.is_file():
        try:
            raw_g = json.loads(grammar_json_path.read_text(encoding="utf-8"))
            if bundle.vocab_size == 0:
                bundle.window_bp = int(raw_g.get("window_bp", DEFAULT_WINDOW_BP))
                bundle.vocab_size = int(raw_g.get("vocab_size", 0))
                bundle.num_base_tokens = int(raw_g.get("num_base_tokens", 0))
                bundle.source_path = grammar_json_path.name
                for row in raw_g.get("merge_rules", []):
                    w_id, ta, tb, t_new, m_pos = (
                        int(row[0]),
                        int(row[1]),
                        int(row[2]),
                        int(row[3]),
                        int(row[4]),
                    )
                    bundle.rules_by_window.setdefault(w_id, []).append(
                        (ta, tb, t_new, m_pos)
                    )
            for vh_str, info in raw_g.get("base_tokens", {}).items():
                vh_int, tid_int = int(vh_str), int(info["token_id"])
                bundle.hash_to_base_tok[vh_int] = tid_int
                bundle.base_tok_to_hash[tid_int] = vh_int
        except Exception:
            pass

    return bundle


def load_tier3_pt(
    pt_path: Path,
    grammar: CompiledGrammarBundle,
    catalog_path: Path | None,
) -> SubjectGenomeBundle:
    import torch

    payload: dict[str, Any] = torch.load(pt_path, map_location="cpu", weights_only=True)
    window_bp = int(payload.get("window_bp", grammar.window_bp or DEFAULT_WINDOW_BP))
    wins_per_chrom = CHROM_LINEAR_STRIDE // window_bp

    win_map: dict[int, WindowRecord] = {}

    def _get_win(w_id: int) -> WindowRecord:
        rec = win_map.get(w_id)
        if rec is None:
            c_id, s_bp, e_bp = decode_window_id(w_id, window_bp)
            rec = WindowRecord(
                window_id=w_id, chrom_id=c_id, start_bp=s_bp, end_bp=e_bp
            )
            win_map[w_id] = rec
        return rec

    if "common_window_ids" in payload:
        c_wins = payload["common_window_ids"].tolist()
        c_pos = payload["common_positions"].tolist()
        c_toks = payload["common_base_token_ids"].tolist()
        c_dos = payload["common_dosages"].float().tolist()

        for w_id, lin_p, tok_id, dos in zip(c_wins, c_pos, c_toks, c_dos, strict=True):
            rec = _get_win(int(w_id))
            intra_pos = int(lin_p) % CHROM_LINEAR_STRIDE
            rec.common_items.append(
                BaseVariantItem(
                    pos=intra_pos,
                    linear_pos=int(lin_p),
                    dosage=float(dos),
                    base_token_id=int(tok_id),
                    allele_hash=grammar.base_tok_to_hash.get(int(tok_id), 0),
                    ntv3_norm=grammar.base_ntv3_norms.get(int(tok_id), 0.0),
                )
            )

        r_wins_t = payload.get("rare_window_ids")
        if isinstance(r_wins_t, torch.Tensor) and r_wins_t.numel() > 0:
            r_wins = r_wins_t.tolist()
            r_pos = payload["rare_positions"].tolist()
            r_dos = payload["rare_dosages"].float().tolist()
            r_ntv3 = payload.get("rare_ntv3_delta")
            r_norms = (
                torch.linalg.vector_norm(r_ntv3.float(), ord=2, dim=-1).tolist()
                if isinstance(r_ntv3, torch.Tensor) and r_ntv3.shape[0] == len(r_wins)
                else [0.0] * len(r_wins)
            )
            if any(v > 0.0 for v in r_norms):
                grammar.has_ntv3 = True
            for w_id, lin_p, dos, n_norm in zip(
                r_wins, r_pos, r_dos, r_norms, strict=True
            ):
                rec = _get_win(int(w_id))
                rec.rare_items.append(
                    BaseVariantItem(
                        pos=int(lin_p) % CHROM_LINEAR_STRIDE,
                        linear_pos=int(lin_p),
                        dosage=float(dos),
                        base_token_id=0,
                        ntv3_norm=float(n_norm),
                    )
                )
    elif "positions" in payload and "dosages" in payload:
        # Legacy 1D fallback tensor
        pos_l = payload["positions"].tolist()
        dos_l = payload["dosages"].float().tolist()
        toks_l = (
            payload["macro_token_ids"].tolist()
            if "macro_token_ids" in payload
            and payload["macro_token_ids"].shape == payload["positions"].shape
            else [1] * len(pos_l)
        )
        for lin_p, dos, tok_id in zip(pos_l, dos_l, toks_l, strict=True):
            if dos <= 0.0:
                continue
            c_id = max(1, int(lin_p) // CHROM_LINEAR_STRIDE)
            intra_p = int(lin_p) % CHROM_LINEAR_STRIDE
            w_id = c_id * wins_per_chrom + (intra_p // window_bp)
            _get_win(w_id).common_items.append(
                BaseVariantItem(
                    pos=intra_p,
                    linear_pos=int(lin_p),
                    dosage=float(dos),
                    base_token_id=int(tok_id),
                )
            )
    else:
        raise ValueError(
            f"Unrecognized Tier-3 genomic tensor keys in {pt_path}: {list(payload.keys())}"
        )

    sid_title = (
        pt_path.parent.parent.name if pt_path.parent.name == "gen" else pt_path.stem
    )
    ordered_windows = [win_map[k] for k in sorted(win_map.keys())]
    return SubjectGenomeBundle(
        title=sid_title,
        tier_label=f"Tier-3 Tensor ({pt_path.name})",
        window_bp=window_bp,
        windows=ordered_windows,
        grammar=grammar,
        catalog_path=catalog_path,
    )


def load_tier2_npz(
    npz_path: Path,
    grammar: CompiledGrammarBundle,
    catalog_path: Path | None,
) -> SubjectGenomeBundle:
    window_bp = grammar.window_bp or DEFAULT_WINDOW_BP
    wins_per_chrom = CHROM_LINEAR_STRIDE // window_bp
    win_map: dict[int, WindowRecord] = {}

    with np.load(npz_path) as data:
        chroms = data["chrom_id"].tolist()
        positions = data["pos"].tolist()
        hashes = data["allele_hash"].tolist()
        dosages = data["dosage"].tolist()

    has_tok_map = bool(grammar.hash_to_base_tok)
    for c_id, pos_v, vh, dos in zip(chroms, positions, hashes, dosages, strict=True):
        c_i, p_i, vh_i = int(c_id), int(pos_v), int(vh)
        w_id = c_i * wins_per_chrom + (p_i // window_bp)
        rec = win_map.get(w_id)
        if rec is None:
            rec = WindowRecord(
                window_id=w_id,
                chrom_id=c_i,
                start_bp=(p_i // window_bp) * window_bp,
                end_bp=((p_i // window_bp) + 1) * window_bp,
            )
            win_map[w_id] = rec

        lin_p = c_i * CHROM_LINEAR_STRIDE + p_i
        tok_id = grammar.hash_to_base_tok.get(vh_i, 0) if has_tok_map else 0
        item = BaseVariantItem(
            pos=p_i,
            linear_pos=lin_p,
            dosage=float(dos),
            base_token_id=tok_id,
            allele_hash=vh_i,
            ntv3_norm=grammar.base_ntv3_norms.get(tok_id, 0.0),
        )
        if tok_id > 0 or not has_tok_map:
            rec.common_items.append(item)
        else:
            rec.rare_items.append(item)

    sid_title = (
        npz_path.parent.parent.name if npz_path.parent.name == "gen" else npz_path.stem
    )
    return SubjectGenomeBundle(
        title=sid_title,
        tier_label=f"Tier-2 NPZ ({npz_path.name})",
        window_bp=window_bp,
        windows=[win_map[k] for k in sorted(win_map.keys())],
        grammar=grammar,
        catalog_path=catalog_path,
    )


def _peek_vcf_header_samples(vcf_path: Path) -> list[str]:
    for lines in _open_lines(vcf_path):
        for line in lines:
            if line.startswith("#CHROM"):
                cols = line.rstrip("\r\n").split("\t")
                return cols[9:] if len(cols) > 9 else []
            if not line.startswith("#"):
                break
    return []


def load_raw_vcf(
    vcf_path: Path,
    grammar: CompiledGrammarBundle,
    sample_name: str | None = None,
    sample_idx: int = 0,
    region: str | None = None,
    max_sites: int = 500_000,
) -> SubjectGenomeBundle:
    samples = _peek_vcf_header_samples(vcf_path)
    if samples:
        if sample_name and sample_name in samples:
            active_idx = samples.index(sample_name)
        else:
            active_idx = max(0, min(sample_idx, len(samples) - 1))
        chosen_sample = samples[active_idx]
    else:
        active_idx = 0
        chosen_sample = vcf_path.stem.replace(".vcf", "")

    reg_chrom, reg_lo, reg_hi = parse_region_spec(region)
    window_bp = grammar.window_bp or DEFAULT_WINDOW_BP
    wins_per_chrom = CHROM_LINEAR_STRIDE // window_bp
    win_map: dict[int, WindowRecord] = {}
    has_tok_map = bool(grammar.hash_to_base_tok)
    kept = 0

    for lines in _open_lines(vcf_path):
        target_col = 9 + active_idx
        for line in lines:
            if line.startswith("#"):
                if line.startswith("#CHROM") and samples:
                    cols = line.rstrip("\r\n").split("\t")
                    if chosen_sample in cols[9:]:
                        target_col = cols.index(chosen_sample)
                continue

            # Fast 9-tab scan before full row split on wide 2,504-sample lines
            cursor = 0
            ok = True
            for _ in range(9):
                nxt = line.find("\t", cursor)
                if nxt < 0:
                    ok = False
                    break
                cursor = nxt + 1
            if not ok:
                continue

            fixed = line[: cursor - 1].split("\t")
            if fixed[6] not in ("PASS", "."):
                continue
            c_id = CHROM_TO_ID.get(fixed[0])
            if c_id is None:
                continue
            if reg_chrom is not None and c_id != reg_chrom:
                continue
            pos_v = int(fixed[1])
            if reg_lo is not None and pos_v < reg_lo:
                continue
            if reg_hi is not None and pos_v > reg_hi:
                continue

            parts = line.rstrip("\r\n").split("\t")
            if target_col >= len(parts):
                continue
            gt_raw = parts[target_col].split(":", 1)[0]
            if gt_raw in ("0|0", "0/0", "./.", ".|.", "0", ".") or "." in gt_raw:
                continue

            sep = "|" if "|" in gt_raw else ("/" if "/" in gt_raw else None)
            alleles = gt_raw.split(sep) if sep else [gt_raw]
            alt_list = [
                a.upper() for a in fixed[4].split(",") if a and not a.startswith("<")
            ]
            if not alt_list:
                continue

            counts: dict[int, int] = {}
            for a in alleles:
                if a.isdigit() and 1 <= int(a) <= len(alt_list):
                    counts[int(a)] = counts.get(int(a), 0) + 1
            if not counts:
                continue

            ref = fixed[3].upper()
            for alt_1b, dos in counts.items():
                alt = alt_list[alt_1b - 1]
                vh_i = _hash_variant(c_id, pos_v, ref, alt)
                tok_id = grammar.hash_to_base_tok.get(vh_i, 0) if has_tok_map else 0
                w_id = c_id * wins_per_chrom + (pos_v // window_bp)
                rec = win_map.get(w_id)
                if rec is None:
                    rec = WindowRecord(
                        window_id=w_id,
                        chrom_id=c_id,
                        start_bp=(pos_v // window_bp) * window_bp,
                        end_bp=((pos_v // window_bp) + 1) * window_bp,
                    )
                    win_map[w_id] = rec

                lbl = (
                    f"{ref}>{alt}"
                    if len(ref) + len(alt) <= 10
                    else f"{ref[:4]}..>{alt[:4]}.."
                )
                item = BaseVariantItem(
                    pos=pos_v,
                    linear_pos=c_id * CHROM_LINEAR_STRIDE + pos_v,
                    dosage=float(min(2, dos)),
                    base_token_id=tok_id,
                    allele_hash=vh_i,
                    allele_label=lbl,
                    ntv3_norm=grammar.base_ntv3_norms.get(tok_id, 0.0),
                )
                if tok_id > 0 or not has_tok_map:
                    rec.common_items.append(item)
                else:
                    rec.rare_items.append(item)
                kept += 1

            if kept >= max_sites:
                break

    sample_tag = (
        f"{chosen_sample} ({active_idx + 1}/{len(samples)})"
        if samples
        else chosen_sample
    )
    cap_tag = f" [capped at {max_sites:,}]" if kept >= max_sites else ""
    return SubjectGenomeBundle(
        title=sample_tag,
        tier_label=f"Raw VCF ({vcf_path.name}){cap_tag}",
        window_bp=window_bp,
        windows=[win_map[k] for k in sorted(win_map.keys())],
        grammar=grammar,
        vcf_path=vcf_path,
        vcf_samples=samples,
        active_sample_idx=active_idx,
    )


def resolve_input_bundle(
    path_str: str,
    grammar_arg: Path | None,
    catalog_arg: Path | None,
    sample_name: str | None,
    region: str | None,
    max_vcf_sites: int,
    cadd_arg: Path | None = None,
) -> SubjectGenomeBundle:
    p = Path(path_str).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Input path not found: {p}")

    # Allow passing a subject directory directly (e.g. `data/1000_genomes/3_tensor/HG00096`)
    if p.is_dir():
        for candidate in (
            p / "gen" / "static_gen.pt",
            p / "static_gen.pt",
            p / "gen" / "static_variants.npz",
            p / "static_variants.npz",
        ):
            if candidate.is_file():
                p = candidate
                break
        else:
            vcfs = sorted(list(p.glob("*.vcf.gz")) + list(p.glob("*.vcf")))
            if vcfs:
                p = vcfs[0]
            else:
                raise FileNotFoundError(
                    f"No static_gen.pt, static_variants.npz, or .vcf(.gz) found inside {p}"
                )

    auto_pt, auto_json, auto_cat = discover_companion_artifacts(p)
    comp_pt = grammar_arg if (grammar_arg and grammar_arg.suffix == ".pt") else auto_pt
    comp_json = (
        grammar_arg if (grammar_arg and grammar_arg.suffix == ".json") else auto_json
    )
    cat_path = catalog_arg or auto_cat

    grammar = load_grammar_bundle(comp_pt, comp_json)
    lower = p.name.lower()

    if lower.endswith(".pt"):
        bundle = load_tier3_pt(p, grammar=grammar, catalog_path=cat_path)
    elif lower.endswith(".npz"):
        bundle = load_tier2_npz(p, grammar=grammar, catalog_path=cat_path)
    elif lower.endswith((".vcf", ".vcf.gz")):
        bundle = load_raw_vcf(
            p,
            grammar=grammar,
            sample_name=sample_name,
            region=region,
            max_sites=max_vcf_sites,
        )
    else:
        raise ValueError(f"Unsupported genomic file extension: {p.name}")

    # Apply optional `--region` filter to Tier-2 / Tier-3 windows as well
    reg_c, reg_lo, reg_hi = parse_region_spec(region)
    if reg_c is not None:
        filtered = []
        for w in bundle.windows:
            if w.chrom_id != reg_c:
                continue
            if reg_lo is not None and w.end_bp < reg_lo:
                continue
            if reg_hi is not None and w.start_bp > reg_hi:
                continue
            filtered.append(w)
        bundle.windows = filtered

    deltas_pt = discover_ntv3_deltas_path(p)
    bundle.ntv3_deltas_path = deltas_pt
    bundle.cadd_tsv_paths = discover_cadd_subset_tsvs(cadd_arg, deltas_pt)
    return bundle


# ---------------------------------------------------------------------------
# Live Window Set-BPE + NTv3 View Compiler (Single-Window Introspection)
# ---------------------------------------------------------------------------
def compile_window_view_introspect(
    win: WindowRecord,
    grammar: CompiledGrammarBundle,
    p_split: float,
    p_ntv3: float,
    simulate_ntv3_when_unscored: bool,
    rng: random.Random,
) -> tuple[list[CompiledViewToken], int, int]:
    """
    Compile one 50 kb window into `CompiledViewToken` items using `p_split` and
    `p_ntv3`, returning `(tokens, merges_fired, merges_dropped)`.
    """
    eff_p_ntv3 = p_ntv3 if (grammar.has_ntv3 or simulate_ntv3_when_unscored) else 0.0

    # tok_id -> (intra_pos_bp, dosage, member_count, ntv3_norm, detail_str)
    active_id: dict[int, tuple[int, float, int, float, str]] = {}
    oneoff_tokens: list[CompiledViewToken] = []
    unindexed_common: list[CompiledViewToken] = []

    for item in win.common_items:
        if item.base_token_id <= 0:
            c_tag = f" CADD={item.cadd_phred:.1f}" if item.cadd_phred is not None else ""
            lbl = (f" {item.allele_label}" if item.allele_label else "") + c_tag
            unindexed_common.append(
                CompiledViewToken(
                    kind="UNINDEXED",
                    token_id=0,
                    pos_bp=item.pos,
                    dosage=item.dosage,
                    member_count=1,
                    ntv3_norm=item.ntv3_norm,
                    detail=f"bp={item.pos:,}{lbl}",
                )
            )
            continue

        if eff_p_ntv3 > 0.0 and rng.random() < eff_p_ntv3:
            c_tag = f" CADD={item.cadd_phred:.1f}" if item.cadd_phred is not None else ""
            lbl = (f" {item.allele_label}" if item.allele_label else "") + c_tag
            oneoff_tokens.append(
                CompiledViewToken(
                    kind="NTv3-DEMOTED",
                    token_id=0,
                    pos_bp=item.pos,
                    dosage=item.dosage,
                    member_count=1,
                    ntv3_norm=item.ntv3_norm,
                    detail=f"demoted tok#{item.base_token_id}@{item.pos:,}{lbl}",
                )
            )
        else:
            c_tag = f" CADD={item.cadd_phred:.1f}" if item.cadd_phred is not None else ""
            lbl = (f" ({item.allele_label}{c_tag})" if item.allele_label else (f" ({c_tag.strip()})" if c_tag else ""))
            active_id[item.base_token_id] = (
                item.pos,
                item.dosage,
                1,
                item.ntv3_norm,
                f"bp={item.pos:,}{lbl}",
            )

    for r_item in win.rare_items:
        c_tag = f" CADD={r_item.cadd_phred:.1f}" if r_item.cadd_phred is not None else ""
        lbl = (f" {r_item.allele_label}" if r_item.allele_label else "") + c_tag
        oneoff_tokens.append(
            CompiledViewToken(
                kind="RARE-NTv3",
                token_id=0,
                pos_bp=r_item.pos,
                dosage=r_item.dosage,
                member_count=1,
                ntv3_norm=r_item.ntv3_norm,
                detail=f"rare@{r_item.pos:,}{lbl}",
            )
        )

    merges_fired = 0
    merges_dropped = 0
    rules = grammar.rules_by_window.get(win.window_id, [])
    if rules and len(active_id) >= 2:
        for tok_a, tok_b, new_tok, mid_lin_pos in rules:
            if tok_a in active_id and tok_b in active_id:
                if p_split > 0.0 and rng.random() < p_split:
                    merges_dropped += 1
                    continue
                pos_a, d_a, cnt_a, norm_a, _ = active_id.pop(tok_a)
                pos_b, d_b, cnt_b, norm_b, _ = active_id.pop(tok_b)
                mid_bp = int(mid_lin_pos) % CHROM_LINEAR_STRIDE
                merged_cnt = cnt_a + cnt_b
                active_id[new_tok] = (
                    mid_bp,
                    0.5 * (d_a + d_b),
                    merged_cnt,
                    norm_a + norm_b,
                    f"{merged_cnt} vars ({min(pos_a, pos_b):,}..{max(pos_a, pos_b):,})",
                )
                merges_fired += 1

    compiled: list[CompiledViewToken] = []
    for tok_id, (pos_bp, dos, m_cnt, n_norm, det) in active_id.items():
        compiled.append(
            CompiledViewToken(
                kind="MACRO" if m_cnt > 1 else "BASE",
                token_id=tok_id,
                pos_bp=pos_bp,
                dosage=dos,
                member_count=m_cnt,
                ntv3_norm=n_norm,
                detail=det,
            )
        )
    compiled.extend(unindexed_common)
    compiled.extend(oneoff_tokens)
    compiled.sort(key=lambda t: (t.pos_bp, t.token_id))
    return compiled, merges_fired, merges_dropped


# ---------------------------------------------------------------------------
# Chromosome Density & TUI State
# ---------------------------------------------------------------------------
class GenomicsExplorerState:
    def __init__(
        self,
        bundle: SubjectGenomeBundle,
        student_p_split: float = 0.25,
        student_p_ntv3: float = 0.15,
        teacher_p_split: float = 0.05,
        teacher_p_ntv3: float = 0.0,
    ) -> None:
        self.bundle = bundle
        self.student_p_split = student_p_split
        self.student_p_ntv3 = student_p_ntv3
        self.teacher_p_split = teacher_p_split
        self.teacher_p_ntv3 = teacher_p_ntv3
        self.simulate_ntv3 = bundle.grammar.has_ntv3

        self.win_idx = 0
        self.roll_seed = 1
        self.status_msg = ""
        self.variant_table_mode = False
        self.variant_query = ""
        self.variant_cursor = 0

        # Lazy per-chromosome allele label & CADD PHRED caches
        self._loaded_cat_chroms: set[int] = set()
        self._pos_allele_cache: dict[tuple[int, int], str] = {}
        self._pos_hash_cache: dict[tuple[int, int], int] = {}
        self._hash_cadd_cache: dict[int, float] = load_cadd_phred_from_deltas(
            bundle.ntv3_deltas_path
        )
        self._pos_cadd_cache: dict[tuple[int, int], float] = {}
        self.cadd_source_label: str = (
            "ntv3_deltas.pt"
            if self._hash_cadd_cache
            else (bundle.cadd_tsv_paths[0].name if bundle.cadd_tsv_paths else "none")
        )

        self._rebuild_chrom_indexes()

    def _rebuild_chrom_indexes(self) -> None:
        self.chrom_counts: dict[int, int] = defaultdict(int)
        self.chrom_first_win: dict[int, int] = {}
        self.chrom_win_indices: dict[int, list[int]] = defaultdict(list)

        for idx, w in enumerate(self.bundle.windows):
            self.chrom_counts[w.chrom_id] += w.total_variants
            self.chrom_win_indices[w.chrom_id].append(idx)
            if w.chrom_id not in self.chrom_first_win:
                self.chrom_first_win[w.chrom_id] = idx

        self.present_chroms = sorted(self.chrom_counts.keys())
        self.total_common = sum(len(w.common_items) for w in self.bundle.windows)
        self.total_rare = sum(len(w.rare_items) for w in self.bundle.windows)
        self.total_het = sum(w.het_count for w in self.bundle.windows)
        self.total_hom = sum(w.hom_count for w in self.bundle.windows)
        self.win_idx = min(self.win_idx, max(0, len(self.bundle.windows) - 1))

    @property
    def current_window(self) -> WindowRecord | None:
        if not self.bundle.windows:
            return None
        return self.bundle.windows[self.win_idx]

    def enrich_current_window_alleles(self) -> None:
        """Lazily attach `REF>ALT (GENE:HGVSp)` and cached CADD PHRED scores once per chromosome."""
        win = self.current_window
        if win is None or win.chrom_id in self._loaded_cat_chroms:
            return
        self._loaded_cat_chroms.add(win.chrom_id)
        c_id = win.chrom_id
        target_chr_str = ID_TO_CHROM.get(c_id, f"chr{c_id}")
        alt_chr_str = target_chr_str.replace("chr", "")
        chr_aliases = {target_chr_str, alt_chr_str, target_chr_str.upper(), alt_chr_str.upper()}
        if alt_chr_str in ("M", "MT"):
            chr_aliases.update({"M", "MT", "chrM", "chrMT"})

        needed_positions: set[int] = set()
        for w_i in self.chrom_win_indices.get(c_id, []):
            w_rec = self.bundle.windows[w_i]
            for it in (*w_rec.common_items, *w_rec.rare_items):
                needed_positions.add(it.pos)
        if not needed_positions:
            return

        cat = self.bundle.catalog_path
        if cat is not None and cat.is_file():
            try:
                for lines in _open_lines(cat):
                    for line in lines:
                        if line.startswith("allele_hash"):
                            continue
                        cols = line.rstrip("\n").split("\t")
                        if len(cols) < 5 or cols[1] not in chr_aliases:
                            continue
                        pos_v = int(cols[2])
                        if pos_v in needed_positions:
                            vh_cat = int(cols[0])
                            ref, alt = cols[3], cols[4]
                            lbl = (
                                f"{ref}>{alt}"
                                if len(ref) + len(alt) <= 10
                                else f"{ref[:4]}..>{alt[:4]}.."
                            )
                            gene_s = cols[6].strip() if len(cols) >= 7 else ""
                            prot_s = cols[7].strip() if len(cols) >= 8 else ""
                            if gene_s:
                                tag = f"{gene_s}:{prot_s}" if prot_s else gene_s
                                lbl = f"{lbl} ({tag[:18]})"
                            self._pos_allele_cache[(c_id, pos_v)] = lbl
                            self._pos_hash_cache.setdefault((c_id, pos_v), vh_cat)
                            if vh_cat in self._hash_cadd_cache:
                                self._pos_cadd_cache[(c_id, pos_v)] = self._hash_cadd_cache[vh_cat]
            except Exception:
                pass

        missing_cadd_pos = {
            it.pos
            for w_i in self.chrom_win_indices.get(c_id, [])
            for it in (*self.bundle.windows[w_i].common_items, *self.bundle.windows[w_i].rare_items)
            if it.cadd_phred is None
            and (it.allele_hash not in self._hash_cadd_cache)
            and ((c_id, it.pos) not in self._pos_cadd_cache)
        }
        if missing_cadd_pos and self.bundle.cadd_tsv_paths:
            for cadd_tsv in self.bundle.cadd_tsv_paths:
                if not cadd_tsv.is_file():
                    continue
                try:
                    if (
                        cadd_tsv.name == "whole_genome_SNVs.tsv.gz"
                        and cadd_tsv.stat().st_size > 2 * (1024**3)
                    ):
                        continue
                except OSError:
                    continue
                try:
                    for lines in _open_lines(cadd_tsv):
                        for line in lines:
                            if not line or line.startswith("#"):
                                continue
                            cols = line.rstrip("\r\n").split("\t")
                            if len(cols) < 6 or cols[0] not in chr_aliases:
                                continue
                            pos_v = int(cols[1])
                            if pos_v not in missing_cadd_pos:
                                continue
                            ref_u, alt_u = cols[2].strip().upper(), cols[3].strip().upper()
                            try:
                                phred_f = round(float(cols[5]), 2)
                            except ValueError:
                                continue
                            vh_c = _hash_variant(c_id, pos_v, ref_u, alt_u)
                            self._hash_cadd_cache[vh_c] = phred_f
                            if (
                                self._pos_hash_cache.get((c_id, pos_v)) == vh_c
                                or (c_id, pos_v) not in self._pos_hash_cache
                            ):
                                self._pos_cadd_cache.setdefault((c_id, pos_v), phred_f)
                except Exception:
                    continue

        def _resolve_item(it: BaseVariantItem) -> BaseVariantItem:
            vh_eff = it.allele_hash or self._pos_hash_cache.get((c_id, it.pos), 0)
            cadd_val = (
                it.cadd_phred
                if it.cadd_phred is not None
                else (
                    self._hash_cadd_cache.get(vh_eff)
                    if vh_eff in self._hash_cadd_cache
                    else self._pos_cadd_cache.get((c_id, it.pos))
                )
            )
            return BaseVariantItem(
                pos=it.pos,
                linear_pos=it.linear_pos,
                dosage=it.dosage,
                base_token_id=it.base_token_id,
                allele_hash=vh_eff,
                allele_label=it.allele_label or self._pos_allele_cache.get((c_id, it.pos), ""),
                ntv3_norm=it.ntv3_norm,
                cadd_phred=cadd_val,
            )

        for w_i in self.chrom_win_indices.get(c_id, []):
            w_rec = self.bundle.windows[w_i]
            w_rec.common_items = [_resolve_item(it) for it in w_rec.common_items]
            w_rec.rare_items = [_resolve_item(it) for it in w_rec.rare_items]

    def step_window(self, delta: int) -> None:
        if self.bundle.windows:
            self.win_idx = max(
                0, min(len(self.bundle.windows) - 1, self.win_idx + delta)
            )
            self.status_msg = ""

    def step_chrom(self, delta: int) -> None:
        win = self.current_window
        if win is None or not self.present_chroms:
            return
        cur_c_pos = self.present_chroms.index(win.chrom_id)
        nxt_c = self.present_chroms[(cur_c_pos + delta) % len(self.present_chroms)]
        self.win_idx = self.chrom_first_win[nxt_c]
        self.status_msg = f"Jumped to {ID_TO_CHROM.get(nxt_c, f'chr{nxt_c}')}"

    def jump_to_locus(self, query: str) -> None:
        try:
            c_id, lo_bp, _ = parse_region_spec(query)
        except ValueError as err:
            self.status_msg = f"Invalid locus: {err}"
            return
        if c_id is None or c_id not in self.chrom_win_indices:
            self.status_msg = f"No variants loaded on {query}"
            return
        target_bp = lo_bp or 0
        best_i = min(
            self.chrom_win_indices[c_id],
            key=lambda idx: abs(self.bundle.windows[idx].start_bp - target_bp),
        )
        self.win_idx = best_i
        w = self.bundle.windows[best_i]
        self.status_msg = (
            f"Nearest window: {ID_TO_CHROM.get(c_id)}:{w.start_bp:,}-{w.end_bp:,}"
        )

    def cycle_vcf_sample(self) -> None:
        b = self.bundle
        if b.vcf_path is None or len(b.vcf_samples) <= 1:
            self.status_msg = "Single-sample input (no other VCF samples to switch)."
            return
        nxt_idx = (b.active_sample_idx + 1) % len(b.vcf_samples)
        self.bundle = load_raw_vcf(
            b.vcf_path,
            grammar=b.grammar,
            sample_idx=nxt_idx,
        )
        self._rebuild_chrom_indexes()
        self.roll_seed += 1
        self.status_msg = f"Loaded VCF sample {self.bundle.title}"

    def compile_current_pair(
        self,
    ) -> tuple[list[CompiledViewToken], int, int, list[CompiledViewToken], int, int]:
        win = self.current_window
        if win is None:
            return [], 0, 0, [], 0, 0
        self.enrich_current_window_alleles()
        rng_t = random.Random(self.roll_seed * 100_003 + win.window_id * 7 + 1)
        rng_s = random.Random(self.roll_seed * 100_003 + win.window_id * 7 + 2)

        teacher_toks, t_fired, t_drop = compile_window_view_introspect(
            win=win,
            grammar=self.bundle.grammar,
            p_split=self.teacher_p_split,
            p_ntv3=self.teacher_p_ntv3,
            simulate_ntv3_when_unscored=False,
            rng=rng_t,
        )
        student_toks, s_fired, s_drop = compile_window_view_introspect(
            win=win,
            grammar=self.bundle.grammar,
            p_split=self.student_p_split,
            p_ntv3=self.student_p_ntv3,
            simulate_ntv3_when_unscored=self.simulate_ntv3,
            rng=rng_s,
        )
        return teacher_toks, t_fired, t_drop, student_toks, s_fired, s_drop


# ---------------------------------------------------------------------------
# Rendering Helpers (Sparklines + Curses TUI + Non-Interactive Summary)
# ---------------------------------------------------------------------------
def build_chrom_sparkline_rows(
    chrom_counts: dict[int, int], active_chrom: int | None
) -> tuple[str, str]:
    """Build a compact 2-row Unicode density bar chart across chr1..22, X, Y."""
    chrom_order = [i for i in range(1, 25) if i in chrom_counts] or list(range(1, 23))
    max_cnt = max((chrom_counts.get(c, 0) for c in chrom_order), default=1) or 1

    bars: list[str] = []
    labels: list[str] = []
    for c_id in chrom_order:
        cnt = chrom_counts.get(c_id, 0)
        level = int(round((cnt / max_cnt) * (len(SPARK_CHARS) - 1))) if cnt > 0 else 0
        ch = SPARK_CHARS[max(1 if cnt > 0 else 0, min(len(SPARK_CHARS) - 1, level))]
        short = ID_TO_SHORT.get(c_id, str(c_id))
        cell_w = max(2, len(short))
        mark = "*" if c_id == active_chrom else " "
        bars.append((ch * cell_w) + mark)
        labels.append(short.ljust(cell_w) + " ")

    return "Chr Density: " + "".join(bars), "Chromosome : " + "".join(labels)


def build_intra_chrom_minimap(state: GenomicsExplorerState, width: int) -> str:
    win = state.current_window
    if win is None or width < 20:
        return ""
    indices = state.chrom_win_indices.get(win.chrom_id, [])
    if not indices:
        return ""
    bins = max(10, width - 26)
    bin_totals = [0] * bins
    cur_pos_in_chr = indices.index(state.win_idx)
    cursor_bin = min(bins - 1, int((cur_pos_in_chr / max(1, len(indices))) * bins))

    for rank, w_idx in enumerate(indices):
        b = min(bins - 1, int((rank / max(1, len(indices))) * bins))
        bin_totals[b] += state.bundle.windows[w_idx].total_variants

    peak = max(bin_totals) or 1
    chars = []
    for b_i, val in enumerate(bin_totals):
        if b_i == cursor_bin:
            chars.append("▲")
        elif val == 0:
            chars.append("·")
        else:
            lvl = max(
                1,
                min(
                    len(SPARK_CHARS) - 1,
                    int(round((val / peak) * (len(SPARK_CHARS) - 1))),
                ),
            )
            chars.append(SPARK_CHARS[lvl])

    c_label = ID_TO_CHROM.get(win.chrom_id, f"chr{win.chrom_id}")
    return (
        f"{c_label:<5} Map  : ["
        + "".join(chars)
        + f"] ({cur_pos_in_chr + 1}/{len(indices)})"
    )


def _safe_addstr(
    stdscr: Any, y: int, x: int, text: str, max_w: int, attr: int = 0
) -> None:
    max_y, max_x = stdscr.getmaxyx()
    if y < 0 or y >= max_y or x >= max_x or max_w <= 0:
        return
    avail = min(max_w, max_x - x - 1)
    if avail <= 0:
        return
    try:
        stdscr.addnstr(y, x, text, avail, attr)
    except curses.error:
        pass


def _prompt_bottom_line(stdscr: Any, prompt: str) -> str:
    max_y, max_x = stdscr.getmaxyx()
    curses.echo()
    try:
        curses.curs_set(1)
    except curses.error:
        pass
    _safe_addstr(stdscr, max_y - 1, 0, " " * (max_x - 1), max_x - 1)
    _safe_addstr(stdscr, max_y - 1, 1, prompt, max_x - 4, curses.A_BOLD)
    stdscr.refresh()
    try:
        raw = stdscr.getstr(max_y - 1, min(max_x - 2, len(prompt) + 2), 40)
        return raw.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""
    finally:
        curses.noecho()
        try:
            curses.curs_set(0)
        except curses.error:
            pass


def run_genomics_tui(state: GenomicsExplorerState) -> None:
    def _loop(stdscr: Any) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        stdscr.keypad(True)

        has_colors = False
        if curses.has_colors():
            curses.start_color()
            try:
                curses.use_default_colors()
                curses.init_pair(1, curses.COLOR_CYAN, -1)  # Headers
                curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)  # Active row
                curses.init_pair(
                    3, curses.COLOR_YELLOW, -1
                )  # Subheaders / Macro tokens
                curses.init_pair(4, curses.COLOR_GREEN, -1)  # Teacher / Merged
                curses.init_pair(5, curses.COLOR_MAGENTA, -1)  # NTv3 demoted / Rare
                has_colors = True
            except curses.error:
                has_colors = False

        c_hdr = (curses.color_pair(1) | curses.A_BOLD) if has_colors else curses.A_BOLD
        c_sel = (
            (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE
        )
        c_yel = curses.color_pair(3) if has_colors else curses.A_BOLD
        c_grn = curses.color_pair(4) if has_colors else curses.A_NORMAL
        c_mag = curses.color_pair(5) if has_colors else curses.A_UNDERLINE

        while True:
            stdscr.erase()
            max_y, max_x = stdscr.getmaxyx()
            w_usable = max(20, max_x - 2)
            b = state.bundle
            g = b.grammar
            cur_w = state.current_window

            # 1. Top Metadata Banner
            total_vars = state.total_common + state.total_rare
            ntv3_state = (
                "scored"
                if g.has_ntv3
                else (
                    "SIMULATED ('n'=off)"
                    if state.simulate_ntv3
                    else "unscored ('n'=simulate)"
                )
            )
            hdr1 = (
                f" MulBio Genomics Explorer | Subject: {b.title} | {b.tier_label} | "
                f"Variants={total_vars:,} (Common={state.total_common:,}, Rare={state.total_rare:,} | "
                f"Het={state.total_het:,}, Hom={state.total_hom:,})"
            )
            hdr2 = (
                f" 50kb Windows={len(b.windows):,} | Grammar={g.source_path} "
                f"(vocab={g.vocab_size:,}, rules={sum(len(v) for v in g.rules_by_window.values()):,}, NTv3={ntv3_state}) | "
                f"CADD={state.cadd_source_label} | Roll #{state.roll_seed} | Student(p_split={state.student_p_split:.2f}, p_ntv3={state.student_p_ntv3:.2f})"
            )
            _safe_addstr(stdscr, 0, 0, hdr1.ljust(w_usable), w_usable, c_hdr)
            _safe_addstr(stdscr, 1, 0, hdr2.ljust(w_usable), w_usable, c_yel)

            # 2. Chromosome Density Sparkline + Intra-Chromosome Minimap
            active_c = cur_w.chrom_id if cur_w else None
            spark_bars, spark_lbls = build_chrom_sparkline_rows(
                state.chrom_counts, active_c
            )
            _safe_addstr(stdscr, 3, 1, spark_bars, w_usable, c_grn)
            _safe_addstr(stdscr, 4, 1, spark_lbls, w_usable, curses.A_DIM)
            minimap = build_intra_chrom_minimap(state, w_usable)
            if minimap:
                _safe_addstr(stdscr, 5, 1, minimap, w_usable, c_hdr)

            if cur_w is None:
                _safe_addstr(
                    stdscr,
                    8,
                    2,
                    "No non-reference variants found for current filter/region.",
                    w_usable,
                )
            else:
                t_toks, t_fired, _, s_toks, s_fired, s_drop = (
                    state.compile_current_pair()
                )

                # Split below row 7: Left column = 50 kb Window List, Right columns = Teacher vs Student Views
                body_top = 7
                footer_h = 2
                raw_pane_h = min(7, max(4, (max_y - body_top - footer_h) // 4))
                main_pane_h = max(4, max_y - body_top - footer_h - raw_pane_h - 1)

                left_w = min(40, max(30, w_usable // 3))
                right_x = left_w + 3
                right_w = max(20, w_usable - right_x)
                col_w = max(10, (right_w - 3) // 2)

                # --- Left Pane: 50 kb Window Navigator ---
                _safe_addstr(
                    stdscr,
                    body_top,
                    1,
                    f"50 kb LD Windows ({state.win_idx + 1}/{len(b.windows)})",
                    left_w,
                    c_hdr,
                )
                list_rows = max(1, main_pane_h - 1)
                half = list_rows // 2
                start_i = max(
                    0, min(state.win_idx - half, max(0, len(b.windows) - list_rows))
                )
                for r_off in range(min(list_rows, len(b.windows) - start_i)):
                    idx = start_i + r_off
                    w_item = b.windows[idx]
                    c_str = ID_TO_CHROM.get(w_item.chrom_id, f"chr{w_item.chrom_id}")
                    n_rules = len(g.rules_by_window.get(w_item.window_id, []))
                    rule_tag = f"r={n_rules}" if n_rules > 0 else "   "
                    row_txt = (
                        f"{'▶' if idx == state.win_idx else ' '} "
                        f"{c_str:<5}:{w_item.start_bp // 1000:>6,}k "
                        f"v={w_item.total_variants:>3} {rule_tag}"
                    )
                    attr = c_sel if idx == state.win_idx else curses.A_NORMAL
                    _safe_addstr(
                        stdscr,
                        body_top + 1 + r_off,
                        1,
                        row_txt.ljust(left_w),
                        left_w,
                        attr,
                    )

                # --- Right Pane: Side-by-Side EMA Teacher vs Online Student ---
                c_name = ID_TO_CHROM.get(cur_w.chrom_id, f"chr{cur_w.chrom_id}")
                t_ratio = cur_w.total_variants / float(max(1, len(t_toks)))
                s_ratio = cur_w.total_variants / float(max(1, len(s_toks)))

                t_hdr = (
                    f"EMA Teacher: {len(t_toks)} tok ({t_ratio:.1f}x, +{t_fired} mrg)"
                )
                s_hdr = f"Online Student: {len(s_toks)} tok ({s_ratio:.1f}x, +{s_fired}/-{s_drop} mrg)"
                _safe_addstr(
                    stdscr, body_top, right_x, t_hdr, col_w, c_grn | curses.A_BOLD
                )
                _safe_addstr(
                    stdscr,
                    body_top,
                    right_x + col_w + 2,
                    s_hdr,
                    col_w,
                    c_yel | curses.A_BOLD,
                )

                max_tok_rows = max(1, main_pane_h - 1)
                for r_i in range(max_tok_rows):
                    y_pos = body_top + 1 + r_i
                    if r_i < len(t_toks):
                        tk = t_toks[r_i]
                        lbl = (
                            f"[{tk.kind}:{tk.token_id}] d={tk.dosage:.1f} ({tk.detail})"
                            if tk.token_id > 0
                            else f"[{tk.kind}] d={tk.dosage:.1f} {tk.detail}"
                        )
                        t_attr = (
                            c_grn
                            if tk.kind == "MACRO"
                            else (c_mag if "NTv3" in tk.kind else curses.A_NORMAL)
                        )
                        _safe_addstr(stdscr, y_pos, right_x, lbl, col_w, t_attr)

                    if r_i < len(s_toks):
                        sk = s_toks[r_i]
                        norm_s = f" |Δf|={sk.ntv3_norm:.2f}" if sk.ntv3_norm > 0 else ""
                        lbl_s = (
                            f"[{sk.kind}:{sk.token_id}] d={sk.dosage:.1f}{norm_s} ({sk.detail})"
                            if sk.token_id > 0
                            else f"[{sk.kind}] d={sk.dosage:.1f}{norm_s} {sk.detail}"
                        )
                        s_attr = (
                            c_mag
                            if "NTv3" in sk.kind
                            else (c_grn if sk.kind == "MACRO" else curses.A_NORMAL)
                        )
                        _safe_addstr(
                            stdscr, y_pos, right_x + col_w + 2, lbl_s, col_w, s_attr
                        )

                # --- Bottom Pane: Underlying Unmerged Variants in Active 50 kb Window ---
                raw_top = body_top + main_pane_h + 1
                all_raw = sorted(
                    [(it, "COMMON") for it in cur_w.common_items]
                    + [(it, "RARE") for it in cur_w.rare_items],
                    key=lambda pair: pair[0].pos,
                )
                raw_hdr = (
                    f" Active Window {c_name}:{cur_w.start_bp:,}-{cur_w.end_bp:,} — "
                    f"Underlying Calls ({len(all_raw)} total: {len(cur_w.common_items)} common, "
                    f"{len(cur_w.rare_items)} rare, {cur_w.het_count} het, {cur_w.hom_count} hom-alt)"
                )
                _safe_addstr(stdscr, raw_top, 1, raw_hdr, w_usable, c_hdr)

                avail_raw_rows = max(1, raw_pane_h - 1)
                # Render in 2 horizontal columns so up to ~12 variants are visible simultaneously
                half_col = max(20, (w_usable - 2) // 2)
                for idx_v, (v_it, tier_kind) in enumerate(
                    all_raw[: avail_raw_rows * 2]
                ):
                    r_y = raw_top + 1 + (idx_v % avail_raw_rows)
                    r_x = 2 + (idx_v // avail_raw_rows) * (half_col + 2)
                    zyg = "1/1 Hom" if v_it.dosage >= 1.5 else "0/1 Het"
                    al_str = f" {v_it.allele_label:<7}" if v_it.allele_label else ""
                    tok_str = (
                        f"tok#{v_it.base_token_id:<6}"
                        if v_it.base_token_id > 0
                        else "ID-free   "
                    )
                    cadd_str = (
                        f" CADD={v_it.cadd_phred:.1f}" if v_it.cadd_phred is not None else ""
                    )
                    norm_str = (
                        f" |Δf|={v_it.ntv3_norm:.2f}" if v_it.ntv3_norm > 0 else ""
                    )
                    entry = f"{c_name}:{v_it.pos:>11,}{al_str}  {zyg}  [{tier_kind:<6} {tok_str}]{cadd_str}{norm_str}"
                    v_attr = (
                        (c_yel | curses.A_BOLD)
                        if (v_it.cadd_phred is not None and v_it.cadd_phred >= 20.0)
                        else (c_mag if tier_kind == "RARE" else curses.A_NORMAL)
                    )
                    _safe_addstr(stdscr, r_y, r_x, entry, half_col, v_attr)

            # 3. Controls & Status Footer
            if state.variant_table_mode:
                flat_vars = collect_flat_variants(state, state.variant_query)
                state.variant_cursor = max(0, min(state.variant_cursor, max(0, len(flat_vars) - 1)))
                for r_clear in range(7, max_y - 2):
                    _safe_addstr(stdscr, r_clear, 0, " " * w_usable, w_usable)
                vt_hdr = (
                    f" Individual Variant Explorer ({len(flat_vars):,} matching"
                    + (f' query={state.variant_query!r}' if state.variant_query else '')
                    + ") — Press [Enter] to jump Set-BPE view to variant, [v] to return"
                )
                _safe_addstr(stdscr, 7, 1, vt_hdr, w_usable, c_hdr)
                col_h = f" {'Locus':<18} {'Allele / Gene Annotation':<28} {'CADD':>7}  {'Zygosity':<9} {'Tier':<7} {'Token'}"
                _safe_addstr(stdscr, 8, 1, col_h, w_usable, c_yel)
                v_rows = max(1, max_y - 11)
                v_start = max(0, min(state.variant_cursor - v_rows // 2, max(0, len(flat_vars) - v_rows)))
                for off_v in range(min(v_rows, len(flat_vars) - v_start)):
                    vi = v_start + off_v
                    _, vc_name, vit, vkind = flat_vars[vi]
                    vzyg = '1/1 Hom' if vit.dosage >= 1.5 else '0/1 Het'
                    vtok = f'tok#{vit.base_token_id}' if vit.base_token_id > 0 else 'ID-free'
                    vcadd = format_cadd_phred(vit.cadd_phred)
                    vline = f" {vc_name + ':' + format(vit.pos, ','):<18} {(vit.allele_label or '—')[:28]:<28} {vcadd:>7}  {vzyg:<9} {vkind:<7} {vtok}"
                    vattr = (
                        c_sel
                        if vi == state.variant_cursor
                        else (
                            (c_yel | curses.A_BOLD)
                            if (vit.cadd_phred is not None and vit.cadd_phred >= 20.0)
                            else (c_mag if vkind == 'RARE' else curses.A_NORMAL)
                        )
                    )
                    _safe_addstr(stdscr, 9 + off_v, 1, vline.ljust(w_usable - 1), w_usable - 1, vattr)
            help_bar = (
                " [↑/↓] Select  [Enter] Open Window  [/] Filter Gene/Allele/Pos  [c] Clear  [v] Window View  [q] Quit"
                if state.variant_table_mode
                else " [↑/↓] Window  [←/→] Chrom  [v] Variants  [/] Search  [g] Goto  [Space] Re-roll  [q] Quit"
            )
            if state.status_msg:
                _safe_addstr(
                    stdscr, max_y - 2, 1, f"Status: {state.status_msg}", w_usable, c_yel
                )
            _safe_addstr(
                stdscr,
                max_y - 1,
                0,
                help_bar.ljust(w_usable),
                w_usable,
                curses.A_REVERSE,
            )

            stdscr.refresh()
            key = stdscr.getch()

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("v"), ord("V")):
                state.variant_table_mode = not state.variant_table_mode
                state.status_msg = (
                    "Switched to Individual Variant Table"
                    if state.variant_table_mode
                    else "Switched to 50 kb Window Set-BPE View"
                )
            elif state.variant_table_mode and key in (10, 13, curses.KEY_ENTER):
                flat_vars = collect_flat_variants(state, state.variant_query)
                if flat_vars:
                    state.win_idx = flat_vars[state.variant_cursor][0]
                    state.variant_table_mode = False
            elif state.variant_table_mode and key in (ord("c"), ord("C")):
                state.variant_query = ""
                state.variant_cursor = 0
            elif key == ord("/"):
                q = _prompt_bottom_line(stdscr, "Search variant (gene e.g. TP53, T>C, pos, or Enter=all):")
                state.variant_query = q.strip()
                state.variant_cursor = 0
                state.variant_table_mode = True
            elif key in (curses.KEY_UP, ord("k")):
                if state.variant_table_mode:
                    state.variant_cursor = max(0, state.variant_cursor - 1)
                else:
                    state.step_window(-1)
            elif key in (curses.KEY_DOWN, ord("j")):
                if state.variant_table_mode:
                    state.variant_cursor += 1
                else:
                    state.step_window(+1)
            elif key in (curses.KEY_PPAGE, ord("K")):
                if state.variant_table_mode:
                    state.variant_cursor = max(0, state.variant_cursor - 15)
                else:
                    state.step_window(-10)
            elif key in (curses.KEY_NPAGE, ord("J")):
                if state.variant_table_mode:
                    state.variant_cursor += 15
                else:
                    state.step_window(+10)
            elif key in (curses.KEY_LEFT, ord("h")):
                state.step_chrom(-1)
            elif key in (curses.KEY_RIGHT, ord("l")):
                state.step_chrom(+1)
            elif key in (ord(" "), ord("r"), ord("R")):
                state.roll_seed += 1
                state.status_msg = f"Re-rolled stochastic Student/Teacher views (Roll #{state.roll_seed})"
            elif key == ord("["):
                state.student_p_split = round(max(0.0, state.student_p_split - 0.05), 2)
                state.roll_seed += 1
            elif key == ord("]"):
                state.student_p_split = round(min(1.0, state.student_p_split + 0.05), 2)
                state.roll_seed += 1
            elif key in (ord("-"), ord("_")):
                state.student_p_ntv3 = round(max(0.0, state.student_p_ntv3 - 0.05), 2)
                state.roll_seed += 1
            elif key in (ord("="), ord("+")):
                state.student_p_ntv3 = round(min(1.0, state.student_p_ntv3 + 0.05), 2)
                state.roll_seed += 1
            elif key in (ord("n"), ord("N")):
                state.simulate_ntv3 = not state.simulate_ntv3
                state.roll_seed += 1
                state.status_msg = f"Simulated NTv3 shattering: {'ON' if state.simulate_ntv3 else 'OFF'}"
            elif key in (ord("g"), ord("G")):
                q = _prompt_bottom_line(
                    stdscr, "Goto locus (e.g. chr19:44908684 or chr22):"
                )
                if q:
                    state.jump_to_locus(q)
            elif key in (ord("s"), ord("S")):
                state.cycle_vcf_sample()

    curses.wrapper(_loop)



def enrich_all_chromosomes(state: GenomicsExplorerState) -> None:
    """Load `REF>ALT`, `GENE:HGVSp`, and cached CADD scores across every present chromosome."""
    cat = state.bundle.catalog_path
    has_cat = cat is not None and cat.is_file()
    if not has_cat and not state._hash_cadd_cache and not state.bundle.cadd_tsv_paths:
        return
    unloaded = [c for c in state.present_chroms if c not in state._loaded_cat_chroms]
    if not unloaded:
        return
    saved_idx = state.win_idx
    for c_id in unloaded:
        state.win_idx = state.chrom_first_win[c_id]
        state.enrich_current_window_alleles()
    state.win_idx = saved_idx


def collect_flat_variants(
    state: GenomicsExplorerState, query: str = ""
) -> list[tuple[int, str, BaseVariantItem, str]]:
    """Flatten `(win_idx, chrom_name, item, tier_kind)` across the genome, filtered by `query`."""
    enrich_all_chromosomes(state)
    q = query.strip().lower()
    rows: list[tuple[int, str, BaseVariantItem, str]] = []
    for w_idx, w in enumerate(state.bundle.windows):
        c_name = ID_TO_CHROM.get(w.chrom_id, f"chr{w.chrom_id}")
        merged = sorted(
            [(it, "COMMON") for it in w.common_items] + [(it, "RARE") for it in w.rare_items],
            key=lambda pair: pair[0].pos,
        )
        for it, kind in merged:
            if q:
                is_cadd_q, cadd_ok = matches_cadd_filter(it.cadd_phred, q)
                if is_cadd_q:
                    if not cadd_ok:
                        continue
                else:
                    cadd_tok = f"cadd={it.cadd_phred:.1f}" if it.cadd_phred is not None else ""
                    hay = (
                        f"{c_name}:{it.pos} {c_name}:{it.pos:,} {it.allele_label} "
                        f"{cadd_tok} tok#{it.base_token_id} {kind}"
                    ).lower()
                    if q not in hay:
                        continue
            rows.append((w_idx, c_name, it, kind))
    return rows


def print_variant_search_results(state: GenomicsExplorerState, query: str) -> None:
    """Print all matching variants across the subject's genome to stdout (including CADD PHRED)."""
    matches = collect_flat_variants(state, query="" if query.strip() in ("*", "all") else query)
    print("=" * 102)
    print(
        f"Subject : {state.bundle.title}  |  Variant Query: {query!r}  |  "
        f"Matches: {len(matches):,} / {state.total_common + state.total_rare:,}  |  "
        f"CADD: {state.cadd_source_label}"
    )
    print("-" * 102)
    print(f"{'Locus':<20} {'Allele / Gene':<28} {'CADD':>7}  {'Zygosity':<10} {'Tier':<8} {'Token'}")
    print("-" * 102)
    for _, c_name, it, kind in matches[:200]:
        locus = f"{c_name}:{it.pos:,}"
        zyg = "1/1 Hom" if it.dosage >= 1.5 else "0/1 Het"
        tok = f"tok#{it.base_token_id}" if it.base_token_id > 0 else "ID-free"
        lbl = it.allele_label or "—"
        cadd_s = format_cadd_phred(it.cadd_phred)
        print(f"{locus:<20} {lbl:<28} {cadd_s:>7}  {zyg:<10} {kind:<8} {tok}")
    if len(matches) > 200:
        print(f"  ... ({len(matches) - 200:,} more matching variants; refine --variant or use --region)")
    print("=" * 102)


def print_stdout_summary(state: GenomicsExplorerState) -> None:
    """Print non-interactive summary + one dual-view window inspection to stdout."""
    b = state.bundle
    g = b.grammar
    print("=" * 80)
    print(f"Subject : {b.title}  |  Source: {b.tier_label}")
    print(
        f"Variants: {state.total_common + state.total_rare:,} "
        f"(Common={state.total_common:,}, Rare={state.total_rare:,} | "
        f"Het={state.total_het:,}, Hom-Alt={state.total_hom:,})"
    )
    print(
        f"Windows : {len(b.windows):,} occupied ({b.window_bp // 1000} kb)  |  "
        f"Grammar: {g.source_path} (vocab={g.vocab_size:,}, NTv3={'yes' if g.has_ntv3 else 'unscored'})"
    )
    print("-" * 80)
    cur_w = state.current_window
    bars, lbls = build_chrom_sparkline_rows(
        state.chrom_counts, cur_w.chrom_id if cur_w else None
    )
    print(bars)
    print(lbls)

    if cur_w is not None:
        # Pick the densest window in the loaded genome for an informative snapshot
        best_idx = max(range(len(b.windows)), key=lambda i: b.windows[i].total_variants)
        state.win_idx = best_idx
        state.simulate_ntv3 = True
        w = state.current_window
        assert w is not None
        t_toks, t_fired, _, s_toks, s_fired, s_drop = state.compile_current_pair()
        c_name = ID_TO_CHROM.get(w.chrom_id, f"chr{w.chrom_id}")
        print("-" * 80)
        print(
            f"Sample Densest Window: {c_name}:{w.start_bp:,}-{w.end_bp:,} "
            f"({w.total_variants} raw variants -> Teacher={len(t_toks)} tokens [+{t_fired} merges] vs "
            f"Student={len(s_toks)} tokens [+{s_fired}/-{s_drop} merges])"
        )
        print("  EMA Teacher Tokens (top 6):")
        for tk in t_toks[:6]:
            print(
                f"    - [{tk.kind:<12} id={tk.token_id:<6}] dosage={tk.dosage:.1f} | {tk.detail}"
            )
        print("  Online Student Tokens (top 6):")
        for sk in s_toks[:6]:
            print(
                f"    - [{sk.kind:<12} id={sk.token_id:<6}] dosage={sk.dosage:.1f} | {sk.detail}"
            )
    print("=" * 80)


def build_parser(prog: str = "mulbio-view gen") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="In-shell TUI browser for raw VCFs, Tier-2 static_variants.npz, and Tier-3 static_gen.pt.",
    )
    parser.add_argument(
        "target",
        type=str,
        help="Path to subject folder, static_gen.pt, static_variants.npz, or .vcf/.vcf.gz.",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="Sample ID to inspect in a multi-sample VCF.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Search/list variants by gene (e.g. TP53), CADD threshold (e.g. 'cadd>=20'), allele (T>C), pos, or 'all'.",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=None,
        help="Optional region filter (e.g. chr19:44800000-45000000).",
    )
    parser.add_argument(
        "--grammar",
        type=Path,
        default=None,
        help="Optional path to gen_grammar_compiled.pt or .json.",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional path to unique_variants.tsv.gz.",
    )
    parser.add_argument(
        "--cadd",
        type=Path,
        default=None,
        help="Optional path to cached CADD TSV (auto-discovers ntv3_deltas.pt and ~/.cache/mulbio/cadd/).",
    )
    parser.add_argument("--student-p-split", type=float, default=0.25)
    parser.add_argument("--student-p-ntv3", type=float, default=0.15)
    parser.add_argument("--max-vcf-sites", type=int, default=500_000)
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print non-interactive summary to stdout and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None, prog: str = "mulbio-view gen") -> int:
    args = build_parser(prog=prog).parse_args(list(argv) if argv is not None else None)
    bundle = resolve_input_bundle(
        path_str=args.target,
        grammar_arg=args.grammar,
        catalog_arg=args.catalog,
        sample_name=args.sample,
        region=args.region,
        max_vcf_sites=args.max_vcf_sites,
        cadd_arg=args.cadd,
    )
    state = GenomicsExplorerState(
        bundle=bundle,
        student_p_split=args.student_p_split,
        student_p_ntv3=args.student_p_ntv3,
    )

    if args.variant:
        print_variant_search_results(state, args.variant)
        return 0
    if args.summary or not (sys.stdin.isatty() and sys.stdout.isatty()):
        print_stdout_summary(state)
    else:
        run_genomics_tui(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
