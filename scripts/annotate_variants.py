#!/usr/bin/env python3
"""Fill the per-variant functional slot from precomputed annotation tables.

Reads `datasets/<cohort>/2_preprocessed/unique_variants.tsv.gz` and writes
`datasets/<cohort>/2_preprocessed/ntv3_deltas.pt`, the `{allele_hash: vector}`
mapping `run_genomics_tensorize` attaches to the compiled grammar. Everything
downstream is unchanged: the trunk reads the same tensor whether its numbers come
from annotation tables or from model inference over a reference genome.

Without this file every rare variant in a cohort shares one embedding, because
the trunk's ID-free stream is `rare_set_token + ntv3_proj(delta)` and a zero
delta makes that constant. See `mulbio.data.variant_annotation`.

Sources are coordinate-sorted TSVs. CADD has a shorthand; anything else is
described in a small JSON spec:

    [
      {"name": "phylop", "path": "/data/phyloP100way.tsv.gz",
       "chrom_column": "chrom", "pos_column": "pos",
       "numeric": [{"name": "score", "column": "phyloP"}]},
      {"name": "vep", "path": "/data/vep.tsv.gz",
       "chrom_column": "CHROM", "pos_column": "POS",
       "ref_column": "REF", "alt_column": "ALT",
       "categorical": [{"name": "consequence", "column": "Consequence",
                        "categories": ["missense_variant", "stop_gained",
                                       "synonymous_variant", "frameshift_variant"]}]}
    ]

Examples
--------
    python3 scripts/annotate_variants.py --dataset adni \
        --build GRCh38 --cadd /refs/whole_genome_SNVs.tsv.gz

    python3 scripts/annotate_variants.py --dataset 1000_genomes \
        --build GRCh38 --spec configs/variant_sources.json --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from mulbio.data.genomics_utils import get_tier_dir
from mulbio.data.variant_annotation import (
    DEFAULT_MIN_HIT_RATE,
    AnnotationSource,
    CategoricalColumn,
    NumericColumn,
    annotate_catalog,
    build_variant_feature_lookup,
    cadd_source,
    check_hit_rates,
    load_variant_catalog,
    standardize_features,
    write_sidecar,
)

KNOWN_BUILDS = ("GRCh38", "GRCh37")


def source_from_dict(raw: dict) -> AnnotationSource:
    """Build one source from its JSON description, naming what is missing."""
    for required in ("name", "path", "chrom_column", "pos_column"):
        if required not in raw:
            raise ValueError(f"source spec is missing {required!r}: {raw}")
    return AnnotationSource(
        name=str(raw["name"]),
        path=Path(str(raw["path"])),
        chrom_column=str(raw["chrom_column"]),
        pos_column=str(raw["pos_column"]),
        ref_column=raw.get("ref_column"),
        alt_column=raw.get("alt_column"),
        numeric=tuple(
            NumericColumn(name=str(c["name"]), column=str(c["column"]))
            for c in raw.get("numeric", [])
        ),
        categorical=tuple(
            CategoricalColumn(
                name=str(c["name"]),
                column=str(c["column"]),
                categories=tuple(str(v) for v in c["categories"]),
            )
            for c in raw.get("categorical", [])
        ),
        snv_only=bool(raw.get("snv_only", False)),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dataset", required=True, help="Cohort name under datasets/.")
    p.add_argument(
        "--build",
        required=True,
        help=(
            "Genome build the cohort VCFs were called against, e.g. GRCh38. "
            "Recorded in the sidecar; annotation tables are build-specific and "
            "a mismatch produces plausible, wrong scores rather than an error."
        ),
    )
    p.add_argument("--cadd", type=Path, help="Path to CADD whole_genome_SNVs.tsv.gz.")
    p.add_argument("--spec", type=Path, help="JSON file describing further sources.")
    p.add_argument(
        "--catalog",
        type=Path,
        help="Override the Tier-2 unique_variants.tsv.gz path.",
    )
    p.add_argument("--out", type=Path, help="Override the output .pt path.")
    p.add_argument(
        "--min-hit-rate",
        type=float,
        default=DEFAULT_MIN_HIT_RATE,
        help=(
            "Refuse to write if a source matched a smaller share of the catalog "
            # argparse runs its own %-formatting over help text, so a literal
            # percent sign has to survive as %%.
            f"than this (default {DEFAULT_MIN_HIT_RATE * 100:.0f}%%). The usual "
            "cause is the wrong genome build."
        ),
    )
    p.add_argument(
        "--allow-low-hit-rate",
        action="store_true",
        help="Report a low hit rate but write the file anyway.",
    )
    p.add_argument(
        "--no-verify-hashes",
        action="store_true",
        help="Skip recomputing each catalog row's allele_hash.",
    )
    p.add_argument(
        "--no-standardize",
        action="store_true",
        help="Write raw annotation values instead of robustly scaled ones.",
    )
    p.add_argument("--dry-run", action="store_true", help="Report, write nothing.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.build not in KNOWN_BUILDS:
        print(
            f"[WARN] --build {args.build!r} is not one of {KNOWN_BUILDS}; "
            "recording it as given.",
            file=sys.stderr,
        )

    sources: list[AnnotationSource] = []
    if args.cadd:
        sources.append(cadd_source(args.cadd))
    if args.spec:
        raw = json.loads(args.spec.read_text(encoding="utf-8"))
        sources.extend(source_from_dict(d) for d in raw)
    if not sources:
        print("[ERROR] no sources given; pass --cadd and/or --spec.", file=sys.stderr)
        return 2

    for s in sources:
        if not s.path.is_file():
            print(f"[ERROR] source {s.name!r}: no such file {s.path}", file=sys.stderr)
            return 2

    tier2 = get_tier_dir(args.dataset, "2_preprocessed")
    catalog_path = args.catalog or (tier2 / "unique_variants.tsv.gz")
    if not catalog_path.is_file():
        print(
            f"[ERROR] no variant catalog at {catalog_path}. Run the genomics "
            "preprocess for this cohort first.",
            file=sys.stderr,
        )
        return 2
    out_path = args.out or (tier2 / "ntv3_deltas.pt")

    print(f"[CATALOG:{args.dataset}] reading {catalog_path}")
    catalog = load_variant_catalog(
        catalog_path, verify_hashes=not args.no_verify_hashes
    )
    print(f"[CATALOG:{args.dataset}] {len(catalog):,} unique variants")

    result = annotate_catalog(catalog, sources)
    for rep in result.reports:
        print(
            f"[SOURCE:{rep.name}] read {rep.rows_read:,} rows, matched "
            f"{rep.variants_hit:,} variants ({result.hit_rate(rep.name):.2%}); "
            f"skipped {rep.skipped_unknown_chrom:,} unknown-chrom, "
            f"{rep.skipped_indel:,} indel, {rep.skipped_allele_mismatch:,} allele-mismatch"
        )

    problems = check_hit_rates(result, min_hit_rate=args.min_hit_rate)
    for msg in problems:
        print(f"[WARN] {msg}", file=sys.stderr)
    if problems and not args.allow_low_hit_rate:
        print(
            "[ERROR] refusing to write. Writing a near-empty table would look "
            "exactly like a cohort with no annotations, which is the failure this "
            "check exists to prevent. Pass --allow-low-hit-rate to override.",
            file=sys.stderr,
        )
        return 1

    features = result.features
    stats: dict = {}
    if not args.no_standardize:
        features, stats = standardize_features(features, result.feature_names)

    lookup = build_variant_feature_lookup(catalog, features)
    print(
        f"[FEATURES:{args.dataset}] {len(result.feature_names)} dims "
        f"({', '.join(result.feature_names[:6])}"
        f"{', ...' if len(result.feature_names) > 6 else ''})"
    )

    if args.dry_run:
        print(
            f"[DRY-RUN:{args.dataset}] would write {len(lookup):,} variant vectors "
            f"-> {out_path}"
        )
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".tmp_{out_path.name}"
    torch.save(lookup, tmp)
    tmp.replace(out_path)
    write_sidecar(
        out_path.with_suffix(".json"),
        dataset=args.dataset,
        build=args.build,
        result=result,
        stats=stats,
        sources=sources,
        written=len(lookup),
    )
    print(
        f"[DONE:{args.dataset}] wrote {len(lookup):,} variant vectors "
        f"({len(result.feature_names)} dims) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
