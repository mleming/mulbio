#!/usr/bin/env python3
"""
datasets/hgdp/2_preprocess.py

Step 2 (`1_raw` -> `2_preprocessed`) strictly for `hgdp`:
  - Streams `.vcf.gz` / `.vcf` files from `datasets/hgdp/1_raw/` into Tier-2
    `datasets/hgdp/2_preprocessed/<subject_id>/gen/static_variants.npz` +
    `datasets/hgdp/2_preprocessed/unique_variants.tsv.gz`.
  - Parses `hgdp_wgs.20190516.metadata.txt` (or any HGDP sample TSV/panel in `1_raw/`)
    to enrich `subject_timeline.json` `static_covariates` with `population`,
    `region` (7 continental superpopulations), `sex`, `latitude`, and `longitude`.
  - Filters out non-HGDP (`HG0*` / `NA*` 1000 Genomes) IDs by default when a joint
    gnomAD HGDP+1KG VCF is staged in `1_raw/` (override with `--allow-non-hgdp`).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
for _p in (SRC_DIR, REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mulbio.data.genomics_utils import run_genomics_preprocess  # noqa: E402
from mulbio.data.utils import (  # noqa: E402
    DiskSpaceError,
    get_tier_dir,
    normalize_subject_id,
    upsert_subject_timeline,
)

DATASET_NAME = "hgdp"
DEFAULT_RAW_SOURCE = get_tier_dir(DATASET_NAME, "1_raw")

REGION_ALIASES: dict[str, str] = {
    "AFRICA": "AFR",
    "AFR": "AFR",
    "AMERICA": "AMR",
    "AMERICAS": "AMR",
    "AMR": "AMR",
    "CENTRAL_SOUTH_ASIA": "CSA",
    "CSA": "CSA",
    "EAST_ASIA": "EAS",
    "EAS": "EAS",
    "EUROPE": "EUR",
    "EUR": "EUR",
    "MIDDLE_EAST": "MID",
    "MID": "MID",
    "OCEANIA": "OCE",
    "OCE": "OCE",
}


def load_hgdp_metadata(raw_dir: Path) -> dict[str, dict[str, Any]]:
    candidates = [
        raw_dir / "hgdp_wgs.20190516.metadata.txt",
        *sorted(raw_dir.glob("*metadata*.txt*")),
        *sorted(raw_dir.glob("*metadata*.tsv*")),
        *sorted(raw_dir.glob("*sample_meta*.tsv*")),
        *sorted(raw_dir.glob("*sample_info*.tsv*")),
        *sorted(raw_dir.glob("*.panel")),
    ]
    meta_path = next(
        (p for p in candidates if p.is_file() and not p.name.endswith(".tbi")), None
    )
    if meta_path is None:
        return {}

    if meta_path.name.lower().endswith((".gz", ".bgz")):
        with gzip.open(meta_path, "rt", encoding="utf-8", errors="ignore") as gz:
            raw_text = gz.read()
    else:
        raw_text = meta_path.read_text(encoding="utf-8", errors="ignore")

    lines = [
        ln
        for ln in raw_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("##")
    ]
    if not lines:
        return {}

    first = lines[0].lstrip("#")
    delim = "\t" if "\t" in first else ("," if "," in first else None)
    if delim is not None:
        rows = list(csv.DictReader([first, *lines[1:]], delimiter=delim))
    else:
        hdr = first.split()
        # Not strict: a metadata row with fewer fields than the header is common
        # in the wild, and truncating it is the long-standing behaviour here.
        # A short row therefore yields a partial dict rather than raising.
        rows = [dict(zip(hdr, ln.split(), strict=False)) for ln in lines[1:]]

    by_sample: dict[str, dict[str, Any]] = {}
    for row in rows:
        norm = {
            str(k).strip().lower(): str(v).strip()
            for k, v in row.items()
            if k and v is not None
        }
        sid = (
            norm.get("sample")
            or norm.get("s")
            or norm.get("sample_id")
            or norm.get("id")
            or norm.get("ind")
            or ""
        )
        if not sid:
            continue

        # Unpack nested JSON columns when using gnomAD v3.1.2 `hgdp_1kg_subset_sample_meta.tsv.gz`
        for json_col in ("hgdp_tgp_meta", "project_meta", "sex_imputation"):
            raw_j = norm.get(json_col)
            if raw_j and raw_j.startswith("{"):
                try:
                    parsed_j = json.loads(raw_j)
                    if isinstance(parsed_j, dict):
                        for jk, jv in parsed_j.items():
                            if jv is not None and str(jk).lower() not in norm:
                                norm[str(jk).lower()] = str(jv).strip()
                except Exception:
                    pass

        cov: dict[str, Any] = {}
        proj = (
            norm.get("project") or norm.get("source") or norm.get("library_type") or ""
        )
        if proj:
            cov["project"] = proj

        pop = norm.get("population") or norm.get("pop") or ""
        if pop:
            cov["population"] = pop

        reg_raw = (
            norm.get("region")
            or norm.get("genetic_region")
            or norm.get("super_pop")
            or norm.get("continental_region")
            or ""
        ).upper()
        reg_key = reg_raw.replace(" ", "_").replace("-", "_").replace("/", "_")
        if reg_raw:
            cov["region"] = REGION_ALIASES.get(reg_key, reg_raw)
            cov["region_raw"] = reg_raw

        sex_raw = (
            norm.get("sex") or norm.get("gender") or norm.get("sex_karyotype") or ""
        ).upper()
        if sex_raw in ("M", "MALE", "1", "XY"):
            cov["sex"] = "M"
        elif sex_raw in ("F", "FEMALE", "2", "XX"):
            cov["sex"] = "F"

        for key_src, key_dst in (
            ("latitude", "latitude"),
            ("lat", "latitude"),
            ("longitude", "longitude"),
            ("long", "longitude"),
        ):
            if key_src in norm and norm[key_src]:
                try:
                    cov[key_dst] = round(float(norm[key_src]), 4)
                except ValueError:
                    pass

        by_sample[sid] = cov
        by_sample[normalize_subject_id(sid, DATASET_NAME)] = cov

    return by_sample


def is_hgdp_sample_id(sid: str, meta_by_sid: dict[str, dict[str, Any]]) -> bool:
    cov = meta_by_sid.get(sid) or {}
    proj = str(cov.get("project", "")).lower()
    if "1000" in proj or proj in ("1kg", "tgp"):
        return False
    if "hgdp" in proj:
        return True
    up = sid.upper()
    if up.startswith("HGDP"):
        return True
    if up.startswith(("HG0", "NA1", "NA2")):
        return False
    return True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="HGDP Step 2 (1_raw VCFs + population metadata -> 2_preprocessed/<sid>/gen/static_variants.npz)."
    )
    p.add_argument("--source", type=Path, default=DEFAULT_RAW_SOURCE)
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument(
        "--regions",
        nargs="+",
        default=None,
        help="Continental region filter (AFR AMR CSA EAS EUR MID OCE).",
    )
    p.add_argument(
        "--populations",
        nargs="+",
        default=None,
        help="HGDP population filter (e.g. Yoruba Han).",
    )
    p.add_argument(
        "--allow-non-hgdp",
        action="store_true",
        help="Keep non-HGDP samples in joint HGDP+1KG VCFs.",
    )
    p.add_argument(
        "--max-subjects", type=int, default=0, help="Max subjects (default: 0 = ALL)."
    )
    p.add_argument("--num-buckets", type=int, default=64)
    p.add_argument("--log-every-rows", type=int, default=1_000_000)
    p.add_argument("--max-variants-per-file", type=int, default=None)
    p.add_argument("--snps-only", action="store_true")
    p.add_argument("--min-free-gb", type=float, default=20.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = args.source.expanduser().resolve()
    if not source.is_dir():
        sys.exit(f"Error: HGDP raw source directory not found: {source}")

    meta_by_sid = load_hgdp_metadata(source)
    subjects = list(args.subjects) if args.subjects is not None else None

    if (args.regions or args.populations) and meta_by_sid:
        reg_set = {
            REGION_ALIASES.get(r.upper(), r.upper()) for r in (args.regions or [])
        }
        pop_set = {p.lower() for p in (args.populations or [])}
        matched_meta = [
            sid
            for sid, cov in meta_by_sid.items()
            if (not reg_set or str(cov.get("region", "")).upper() in reg_set)
            and (not pop_set or str(cov.get("population", "")).lower() in pop_set)
        ]
        subjects = (
            [s for s in subjects if s in set(matched_meta)]
            if subjects is not None
            else sorted(set(matched_meta))
        )
        print(f"[2_preprocess] Metadata filter matched {len(subjects)} HGDP sample(s).")

    valid_fn = (
        None if args.allow_non_hgdp else (lambda s: is_hgdp_sample_id(s, meta_by_sid))
    )

    try:
        written = run_genomics_preprocess(
            dataset=DATASET_NAME,
            raw_source=source,
            subjects=subjects,
            max_subjects=args.max_subjects,
            num_buckets=args.num_buckets,
            log_every_rows=args.log_every_rows,
            max_variants_per_file=args.max_variants_per_file,
            snps_only=args.snps_only,
            include_tar=False,
            include_snp_zips=False,
            valid_subject_id_fn=valid_fn,
            min_free_gb=args.min_free_gb,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
    except DiskSpaceError as err:
        print(f"\n[DISK GUARDRAIL] {err}", file=sys.stderr)
        return 2

    if not args.dry_run and meta_by_sid:
        tier2_root = get_tier_dir(DATASET_NAME, "2_preprocessed")
        enriched = 0
        if tier2_root.is_dir():
            for subj_dir in sorted(tier2_root.iterdir()):
                if not subj_dir.is_dir() or subj_dir.name.startswith("."):
                    continue
                cov = meta_by_sid.get(subj_dir.name)
                if cov:
                    upsert_subject_timeline(
                        dataset=DATASET_NAME,
                        tier="2_preprocessed",
                        subject_id=subj_dir.name,
                        modality="gen",
                        static_covariates=cov,
                        is_static_placeholder=True,
                    )
                    enriched += 1
        print(
            f"[METADATA] Enriched {enriched} HGDP Tier-2 subject timeline(s) "
            f"with population/region covariates (newly written={written})."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
