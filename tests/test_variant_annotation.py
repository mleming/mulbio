"""Filling the per-variant functional slot from annotation tables.

The failure this code exists to prevent is not a crash. A mis-specified source
produces a file that loads, attaches to the grammar, and leaves every rare
variant carrying somebody else's score or nothing at all -- and the training run
proceeds and reports a number either way. So the tests here are mostly about
refusing to match rather than about matching.

Three of them are load-bearing beyond the module itself: that a wrong-allele row
is not assigned, that a genuinely-zero annotation is still distinguishable from
an absent one, and that the result actually survives the trip through
`_save_compiled_grammar_pt` into the trunk.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
import torch

from mulbio.data.genomics_utils import hash_variant_id
from mulbio.data.variant_annotation import (
    AnnotationSource,
    CategoricalColumn,
    NumericColumn,
    annotate_catalog,
    build_variant_feature_lookup,
    cadd_source,
    check_hit_rates,
    load_variant_catalog,
    normalize_chrom,
    standardize_features,
)

CATALOG_HEADER = "allele_hash\tchrom\tpos\tref\talt\tcarrier_count\n"


def _catalog(
    tmp_path: Path, rows: list[tuple[int, int, str, str]], *, bad_hash: bool = False
) -> Path:
    """`rows` are `(chrom_id, pos, ref, alt)`; hashes are computed as the ETL does."""
    path = tmp_path / "unique_variants.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(CATALOG_HEADER)
        for chrom, pos, ref, alt in rows:
            vh = hash_variant_id(chrom, pos, ref, alt)
            if bad_hash:
                vh += 1
            fh.write(f"{vh}\t{chrom}\t{pos}\t{ref}\t{alt}\t3\n")
    return path


def _cadd_file(
    tmp_path: Path, rows: list[tuple[str, int, str, str, float, float]]
) -> Path:
    """CADD's real layout: two `##` lines, then a `#`-prefixed header."""
    path = tmp_path / "cadd.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("## CADD GRCh38-v1.6\n## any second metadata line\n")
        fh.write("#Chrom\tPos\tRef\tAlt\tRawScore\tPHRED\n")
        for chrom, pos, ref, alt, raw, phred in rows:
            fh.write(f"{chrom}\t{pos}\t{ref}\t{alt}\t{raw}\t{phred}\n")
    return path


# --- chromosome labels ------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("1", 1),
        ("chr1", 1),
        ("CHR1", 1),
        ("22", 22),
        ("X", 23),
        ("chrX", 23),
        ("Y", 24),
        ("chrY", 24),
        ("MT", 25),
        ("chrM", 25),
        ("M", 25),
    ],
)
def test_chromosome_labels_normalise_to_the_catalog_space(
    label: str, expected: int
) -> None:
    """Sources disagree on naming, and a mismatch yields zero hits rather than an
    error -- which reads as 'this cohort has no annotations'."""
    assert normalize_chrom(label) == expected


@pytest.mark.parametrize("label", ["", "   ", "chrUn_KI270302v1", "HLA-A*01:01"])
def test_an_unrecognised_contig_is_refused_not_guessed(label: str) -> None:
    assert normalize_chrom(label) is None


# --- the matching rules -----------------------------------------------------


def test_a_variant_gets_the_score_of_its_own_allele(tmp_path: Path) -> None:
    """The decisive test. A coordinate query returns every allele at the site;
    taking the wrong row assigns another variant's pathogenicity score."""
    cat = _catalog(tmp_path, [(1, 1000, "A", "G"), (1, 1000, "A", "T")])
    src = cadd_source(
        _cadd_file(
            tmp_path,
            [
                ("1", 1000, "A", "G", 1.0, 25.0),
                ("1", 1000, "A", "T", 2.0, 5.0),
            ],
        )
    )
    catalog = load_variant_catalog(cat)
    result = annotate_catalog(catalog, [src])
    phred = result.feature_names.index("cadd.phred")

    by_alt = {catalog.alt[i]: result.features[i, phred] for i in range(len(catalog))}
    assert by_alt["G"] == pytest.approx(25.0), f"A>G took the wrong row: {by_alt}"
    assert by_alt["T"] == pytest.approx(5.0), f"A>T took the wrong row: {by_alt}"


def test_a_row_for_a_different_allele_is_not_assigned(tmp_path: Path) -> None:
    """The catalog variant is A>C; the source only knows A>G at that position."""
    cat = _catalog(tmp_path, [(1, 1000, "A", "C")])
    src = cadd_source(_cadd_file(tmp_path, [("1", 1000, "A", "G", 1.0, 25.0)]))
    result = annotate_catalog(load_variant_catalog(cat), [src])
    assert not result.features.any(), "a different allele's score was assigned"
    assert result.reports[0].skipped_allele_mismatch == 1


def test_an_indel_does_not_take_a_neighbouring_snv_score(tmp_path: Path) -> None:
    """CADD's whole-genome file holds SNVs only. An indel sharing a coordinate
    with an SNV row would otherwise inherit a score describing a different event."""
    cat = _catalog(tmp_path, [(1, 1000, "AT", "A")])
    src = cadd_source(_cadd_file(tmp_path, [("1", 1000, "A", "T", 1.0, 25.0)]))
    result = annotate_catalog(load_variant_catalog(cat), [src])
    assert not result.features.any(), "an indel was scored from an SNV table"
    assert result.reports[0].skipped_indel == 1


def test_a_position_only_track_applies_to_every_allele_there(tmp_path: Path) -> None:
    """Conservation is a property of the base, not of the substitution."""
    cat = _catalog(tmp_path, [(1, 1000, "A", "G"), (1, 1000, "A", "T")])
    path = tmp_path / "phylop.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("#chrom\tpos\tphyloP\n1\t1000\t4.5\n")
    src = AnnotationSource(
        name="phylop",
        path=path,
        chrom_column="chrom",
        pos_column="pos",
        numeric=(NumericColumn("score", "phyloP"),),
    )
    result = annotate_catalog(load_variant_catalog(cat), [src])
    col = result.feature_names.index("phylop.score")
    assert result.features[:, col].tolist() == pytest.approx([4.5, 4.5])


def test_chromosome_naming_differences_still_match(tmp_path: Path) -> None:
    """The catalog holds integer ids; CADD writes bare numbers, VEP often `chrN`."""
    cat = _catalog(tmp_path, [(1, 1000, "A", "G"), (23, 2000, "C", "T")])
    src = cadd_source(
        _cadd_file(
            tmp_path,
            [
                ("chr1", 1000, "A", "G", 1.0, 25.0),
                ("chrX", 2000, "C", "T", 2.0, 30.0),
            ],
        )
    )
    result = annotate_catalog(load_variant_catalog(cat), [src])
    assert result.reports[0].variants_hit == 2, "chr-prefixed labels did not match"


# --- presence versus zero ---------------------------------------------------


def test_a_zero_score_is_still_distinguishable_from_no_annotation(
    tmp_path: Path,
) -> None:
    """The trunk decides a variant has a functional vector with
    `deltas.abs().amax() > 1e-6`. A synonymous, unconserved SNV can score ~0 on
    every feature; without an explicit presence dimension it would be read as
    unannotated and collapse back to the shared rare-variant embedding.
    """
    cat = _catalog(tmp_path, [(1, 1000, "A", "G"), (1, 2000, "C", "T")])
    src = cadd_source(_cadd_file(tmp_path, [("1", 1000, "A", "G", 0.0, 0.0)]))
    catalog = load_variant_catalog(cat)
    result = annotate_catalog(catalog, [src])
    lookup = build_variant_feature_lookup(catalog, result.features)

    scored = hash_variant_id(1, 1000, "A", "G")
    unscored = hash_variant_id(1, 2000, "C", "T")
    assert scored in lookup, "a zero-scoring variant was dropped"
    assert unscored not in lookup, "an unmatched variant was written as zeros"
    assert (
        float(lookup[scored].abs().amax()) > 1e-6
    ), "a genuinely-zero annotation reads as absent to the trunk"


def test_an_unmatched_variant_is_left_out_of_the_table(tmp_path: Path) -> None:
    cat = _catalog(tmp_path, [(1, 1000, "A", "G"), (1, 9999, "C", "T")])
    src = cadd_source(_cadd_file(tmp_path, [("1", 1000, "A", "G", 1.0, 25.0)]))
    catalog = load_variant_catalog(cat)
    lookup = build_variant_feature_lookup(
        catalog, annotate_catalog(catalog, [src]).features
    )
    assert len(lookup) == 1


# --- categorical features ---------------------------------------------------


def test_a_consequence_becomes_a_one_hot_block_with_an_other_slot(
    tmp_path: Path,
) -> None:
    cat = _catalog(tmp_path, [(1, 1000, "A", "G"), (1, 2000, "C", "T")])
    path = tmp_path / "vep.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("#CHROM\tPOS\tREF\tALT\tConsequence\n")
        fh.write("1\t1000\tA\tG\tmissense_variant\n")
        fh.write("1\t2000\tC\tT\tTF_binding_site_variant\n")
    src = AnnotationSource(
        name="vep",
        path=path,
        chrom_column="CHROM",
        pos_column="POS",
        ref_column="REF",
        alt_column="ALT",
        categorical=(
            CategoricalColumn(
                "csq", "Consequence", ("missense_variant", "stop_gained")
            ),
        ),
    )
    catalog = load_variant_catalog(cat)
    result = annotate_catalog(catalog, [src])
    mis = result.feature_names.index("vep.csq=missense_variant")
    other = result.feature_names.index("vep.csq=other")
    assert result.features[0, mis] == 1.0
    assert result.features[0, other] == 0.0
    assert result.features[1, other] == 1.0, "an unlisted consequence lost its slot"


# --- scaling ----------------------------------------------------------------


def test_features_are_put_on_a_comparable_scale(tmp_path: Path) -> None:
    """CADD phred runs to 99 and allele frequency to 1. Left raw, the LayerNorm
    opening `ntv3_proj` normalises across dimensions within one variant, so the
    larger-magnitude feature sets the scale and the other becomes noise."""
    names = ["s.present", "s.phred", "s.af"]
    feats = np.zeros((50, 3), dtype=np.float32)
    feats[:, 0] = 1.0
    rng = np.random.default_rng(0)
    feats[:, 1] = rng.normal(20.0, 8.0, 50)
    feats[:, 2] = rng.normal(0.01, 0.004, 50)
    scaled, stats = standardize_features(feats, names)

    spread = [float(np.std(scaled[:, j])) for j in (1, 2)]
    assert max(spread) / min(spread) < 3.0, f"scales still differ widely: {spread}"
    assert scaled[:, 0].tolist() == [1.0] * 50, "the presence dim was rescaled"
    assert stats["s.phred"]["median"] == pytest.approx(
        float(np.median(feats[:, 1])), rel=1e-5
    )


def test_a_handful_of_outliers_does_not_set_the_scale(tmp_path: Path) -> None:
    """CADD exists to make a few variants extreme; mean and standard deviation
    would let those few compress everything else toward zero."""
    names = ["s.present", "s.phred"]
    feats = np.zeros((100, 2), dtype=np.float32)
    feats[:, 0] = 1.0
    feats[:, 1] = np.concatenate([np.full(97, 10.0), np.array([900.0, 950.0, 990.0])])
    scaled, _ = standardize_features(feats, names)
    assert (
        abs(float(np.median(scaled[:97, 1]))) < 0.5
    ), "the bulk was crushed by outliers"


def test_an_absent_value_is_not_given_a_fabricated_median(tmp_path: Path) -> None:
    """Absent must stay 0 after centring, or 'no annotation' becomes 'typical'."""
    names = ["s.present", "s.phred"]
    feats = np.zeros((10, 2), dtype=np.float32)
    feats[:5, 0] = 1.0
    feats[:5, 1] = 20.0
    scaled, _ = standardize_features(feats, names)
    assert scaled[5:, 1].tolist() == [0.0] * 5, "absent values were shifted off zero"


# --- the guards -------------------------------------------------------------


def test_a_catalog_whose_hashes_do_not_match_is_refused(tmp_path: Path) -> None:
    """The hash is the only key tying this table to the tensors the trunk reads.
    A catalog written by a different convention would produce a file that loads,
    matches nothing, and looks exactly like a cohort with no annotations."""
    cat = _catalog(tmp_path, [(1, 1000, "A", "G")], bad_hash=True)
    with pytest.raises(ValueError, match="hash_variant_id"):
        load_variant_catalog(cat)
    assert load_variant_catalog(cat, verify_hashes=False) is not None


def test_a_build_mismatch_shows_up_as_a_near_zero_hit_rate(tmp_path: Path) -> None:
    """A whole-genome SNV table should match nearly every SNV in the catalog.
    Coordinates from the wrong build miss instead -- silently, without this."""
    cat = _catalog(tmp_path, [(1, 1000 + i, "A", "G") for i in range(50)])
    src = cadd_source(_cadd_file(tmp_path, [("1", 7_000_000, "A", "G", 1.0, 25.0)]))
    result = annotate_catalog(load_variant_catalog(cat), [src])
    problems = check_hit_rates(result, min_hit_rate=0.05)
    assert problems, "a 0% hit rate passed the guard"
    assert "genome build" in problems[0]


def test_a_healthy_hit_rate_raises_nothing(tmp_path: Path) -> None:
    rows = [(1, 1000 + i, "A", "G") for i in range(20)]
    cat = _catalog(tmp_path, rows)
    src = cadd_source(
        _cadd_file(tmp_path, [("1", 1000 + i, "A", "G", 1.0, 20.0) for i in range(20)])
    )
    result = annotate_catalog(load_variant_catalog(cat), [src])
    assert check_hit_rates(result) == []


def test_a_mis_specified_column_names_itself(tmp_path: Path) -> None:
    cat = _catalog(tmp_path, [(1, 1000, "A", "G")])
    src = AnnotationSource(
        name="cadd",
        path=_cadd_file(tmp_path, [("1", 1000, "A", "G", 1.0, 25.0)]),
        chrom_column="Chromosome",
        pos_column="Pos",
    )
    with pytest.raises(ValueError, match="Chromosome"):
        annotate_catalog(load_variant_catalog(cat), [src])


# --- the contract the trunk actually consumes -------------------------------


def test_the_written_table_is_what_the_grammar_compiler_expects(tmp_path: Path) -> None:
    """`torch.load(..., weights_only=True)` and `dict[int, Tensor]`, and the
    compiler reads `k_dim` off the first value -- so no metadata may share the
    mapping."""
    cat = _catalog(tmp_path, [(1, 1000, "A", "G"), (1, 2000, "C", "T")])
    src = cadd_source(
        _cadd_file(
            tmp_path,
            [
                ("1", 1000, "A", "G", 1.0, 25.0),
                ("1", 2000, "C", "T", 2.0, 9.0),
            ],
        )
    )
    catalog = load_variant_catalog(cat)
    lookup = build_variant_feature_lookup(
        catalog, annotate_catalog(catalog, [src]).features
    )
    out = tmp_path / "ntv3_deltas.pt"
    torch.save(lookup, out)

    reloaded = torch.load(out, map_location="cpu", weights_only=True)
    assert isinstance(reloaded, dict)
    assert all(isinstance(k, int) for k in reloaded), "non-integer key in the mapping"
    assert all(isinstance(v, torch.Tensor) for v in reloaded.values())
    widths = {int(v.shape[-1]) for v in reloaded.values()}
    assert len(widths) == 1, f"ragged feature widths would break k_dim: {widths}"


def test_the_table_reaches_the_trunk_and_separates_rare_variants(
    tmp_path: Path,
) -> None:
    """End to end, and the whole point.

    Build a catalog, annotate it, push the result through the real grammar
    compiler, and feed the resulting `base_ntv3_deltas` rows to the real trunk
    embedder. Without annotations every rare variant is the same vector; with
    them they must be distinct.
    """
    from mulbio.data.genomics_utils import _save_compiled_grammar_pt
    from mulbio.models.genomic_jepa import TypedSetTokenEmbedder

    rows = [(1, 1000 + 10 * i, "A", "G") for i in range(4)]
    cat = _catalog(tmp_path, rows)
    src = cadd_source(
        _cadd_file(
            tmp_path,
            [("1", 1000 + 10 * i, "A", "G", float(i), 5.0 * (i + 1)) for i in range(4)],
        )
    )
    catalog = load_variant_catalog(cat)
    result = annotate_catalog(catalog, [src])
    features, _ = standardize_features(result.features, result.feature_names)
    lookup = build_variant_feature_lookup(catalog, features)
    assert len(lookup) == 4

    grammar = {
        "window_bp": 50_000,
        "vocab_size": 8,
        "num_base_tokens": 4,
        "merge_rules": [],
        "observed_windows": [],
        "base_tokens": {
            str(int(catalog.allele_hash[i])): {"token_id": i} for i in range(4)
        },
    }
    out_pt = tmp_path / "gen_grammar_compiled.pt"
    _save_compiled_grammar_pt(
        grammar=grammar,
        out_pt_path=out_pt,
        ntv3_lookup=lookup,
        ntv3_dim=len(result.feature_names),
        min_free_gb=0.0,
    )
    compiled = torch.load(out_pt, map_location="cpu", weights_only=False)
    assert compiled["has_ntv3"] is True, "the compiler did not pick the table up"
    deltas = compiled["base_ntv3_deltas"]
    assert deltas.shape == (4, len(result.feature_names))

    torch.manual_seed(0)
    emb = TypedSetTokenEmbedder(
        vocab_size=8, ntv3_dim=len(result.feature_names), embed_dim=16
    ).eval()
    ids = torch.zeros(1, 1, 4, dtype=torch.long)
    dos = torch.ones(1, 1, 4)
    mask = torch.ones(1, 1, 4, dtype=torch.bool)
    only = torch.ones(1, 1, 4, dtype=torch.bool)
    with torch.no_grad():
        with_ann, _ = emb(
            ids, dos, deltas.float().unsqueeze(0).unsqueeze(0), only, mask
        )
        without, _ = emb(ids, dos, torch.zeros(1, 1, 4, deltas.shape[-1]), only, mask)

    def sep(e: torch.Tensor) -> float:
        """Widest gap between the four rare variants' embeddings."""
        return float(torch.cdist(e[0, 0], e[0, 0]).max())
    assert sep(without) == pytest.approx(
        0.0, abs=1e-7
    ), "the no-annotation baseline should collapse; this test proves nothing otherwise"
    assert (
        sep(with_ann) > 1e-3
    ), f"rare variants still collapse with annotations attached: {sep(with_ann):.3e}"


# --- the command-line entry point -------------------------------------------


def _load_cli():
    """`scripts/` is not a package, so the entry point is loaded by path."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "annotate_variants.py"
    spec = importlib.util.spec_from_file_location("annotate_variants", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_parser_builds() -> None:
    """Regression: argparse runs %-formatting over help text, so a percent sign
    written into an f-string help message raised on every invocation -- before
    any argument was read, and invisibly to tests that only call the library.
    """
    parser = _load_cli().build_parser()
    args = parser.parse_args(["--dataset", "demo", "--build", "GRCh38"])
    assert args.dataset == "demo"
    assert args.min_hit_rate > 0


def test_running_without_a_source_is_refused() -> None:
    assert _load_cli().main(["--dataset", "demo", "--build", "GRCh38"]) == 2


def test_a_source_spec_round_trips_from_json(tmp_path: Path) -> None:
    cli = _load_cli()
    spec = {
        "name": "phylop",
        "path": str(tmp_path / "x.tsv.gz"),
        "chrom_column": "chrom",
        "pos_column": "pos",
        "numeric": [{"name": "score", "column": "phyloP"}],
    }
    source = cli.source_from_dict(spec)
    assert source.name == "phylop"
    assert source.allele_aware is False
    assert source.feature_names == ["phylop.present", "phylop.score"]


def test_an_incomplete_source_spec_names_what_is_missing(tmp_path: Path) -> None:
    cli = _load_cli()
    with pytest.raises(ValueError, match="pos_column"):
        cli.source_from_dict({"name": "x", "path": "p", "chrom_column": "c"})
