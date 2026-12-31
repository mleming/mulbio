"""Acquiring the CADD lookup table, without touching the network.

CADD's whole-genome SNV file is ~81.5 GB, so `ensure_cadd_table` offers several
ways to avoid downloading it: a local path, a cohort-scoped subset fetched by
remote `tabix` range queries, the CADD REST API, and a pre-cached table on the
Hugging Face Hub. Picking between them is string parsing, and every branch ends
in a filesystem path that the annotator then trusts.

None of that needs a network to test, and the parts that do are isolated behind
`subprocess` and `urllib`, so a fake `tabix` on PATH exercises the parsing.
What is *not* covered here, and cannot be from an offline sandbox, is whether
the upstream URLs resolve, whether the published md5s match, or whether the
default Hugging Face repository exists.

The failures these guard against are quiet ones: a spec that stops being
recognised as "automatic" is treated as a literal filename, and a build that
normalises wrongly downloads real scores for the wrong coordinates.
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from mulbio.data.variant_annotation import (
    CADD_AUTO_SPECS,
    CADD_UPSTREAM_FILES,
    _md5_file_stream,
    _normalize_cadd_build,
    _read_cached_subset_tsv,
    _write_cached_subset_tsv,
    cadd_source,
    default_cadd_cache_dir,
    ensure_cadd_table,
    is_cadd_auto_spec,
)
from mulbio.hub import (
    DEFAULT_CADD_HF_FILENAME,
    DEFAULT_CADD_HF_REPO,
    parse_cadd_hf_spec,
)

# --- choosing a mode --------------------------------------------------------


@pytest.mark.parametrize(
    "spec", ["auto", "auto:snv", "auto:indel", "auto:subset", "auto:api", "hf", "hf:org/repo"]
)
def test_an_automatic_spec_is_recognised(spec: str) -> None:
    """A spec not recognised here is taken as a literal filename, so the run fails
    with 'no such file: auto' rather than fetching anything."""
    assert is_cadd_auto_spec(spec) is True


@pytest.mark.parametrize(
    "spec",
    [None, "", "   ", "/refs/whole_genome_SNVs.tsv.gz", "cadd.tsv.gz", "autobahn", "hfs:org/repo"],
)
def test_a_literal_path_is_not_mistaken_for_a_mode(spec: str | None) -> None:
    """The inverse error is worse: a user's real file treated as a magic word."""
    assert is_cadd_auto_spec(spec) is False


def test_every_declared_mode_is_recognised() -> None:
    """`CADD_AUTO_SPECS` and `is_cadd_auto_spec` must not drift apart."""
    for spec in CADD_AUTO_SPECS:
        assert is_cadd_auto_spec(spec), f"{spec!r} is declared but not recognised"


# --- the Hugging Face spec --------------------------------------------------


def test_bare_hf_uses_the_published_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MULBIO_CADD_HF_REPO", raising=False)
    monkeypatch.delenv("MULBIO_CADD_HF_FILENAME", raising=False)
    assert parse_cadd_hf_spec("hf") == (DEFAULT_CADD_HF_REPO, DEFAULT_CADD_HF_FILENAME)


def test_the_environment_can_redirect_the_default_repository(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sites that mirror the table internally set this rather than editing code."""
    monkeypatch.setenv("MULBIO_CADD_HF_REPO", "myorg/private-cadd")
    monkeypatch.setenv("MULBIO_CADD_HF_FILENAME", "subset.tsv.gz")
    assert parse_cadd_hf_spec("hf") == ("myorg/private-cadd", "subset.tsv.gz")


@pytest.mark.parametrize(
    ("spec", "expected_repo"),
    [("hf:org/repo", "org/repo"), ("HF:Org/Repo", "Org/Repo"), ("hf: org/repo ", "org/repo")],
)
def test_an_explicit_repository_overrides_the_default(
    spec: str, expected_repo: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MULBIO_CADD_HF_FILENAME", raising=False)
    repo, fname = parse_cadd_hf_spec(spec)
    assert repo == expected_repo
    assert fname == DEFAULT_CADD_HF_FILENAME


def test_a_repository_and_filename_parse_apart() -> None:
    assert parse_cadd_hf_spec("hf:org/repo:custom.tsv.gz") == ("org/repo", "custom.tsv.gz")


def test_a_non_hugging_face_spec_is_refused() -> None:
    with pytest.raises(ValueError, match="Not a Hugging Face"):
        parse_cadd_hf_spec("auto:subset")


# --- the genome build -------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("GRCh38", "GRCh38"),
        ("grch38", "GRCh38"),
        ("hg38", "GRCh38"),
        ("GRCh37", "GRCh37"),
        ("hg19", "GRCh37"),
        ("  HG19  ", "GRCh37"),
    ],
)
def test_build_spellings_normalise(given: str, expected: str) -> None:
    assert _normalize_cadd_build(given) == expected


@pytest.mark.parametrize("given", ["hg18", "T2T", "CHM13", "", "GRCh36"])
def test_an_unsupported_build_is_refused_rather_than_guessed(given: str) -> None:
    """Guessing here downloads real scores for the wrong coordinates, which
    annotates a cohort with plausible, wrong numbers instead of failing."""
    with pytest.raises(ValueError, match="[Uu]nsupported genome build"):
        _normalize_cadd_build(given)


def test_every_supported_build_has_a_registry_entry() -> None:
    for build in ("GRCh38", "GRCh37"):
        for kind in ("snv", "indel"):
            assert (build, kind) in CADD_UPSTREAM_FILES, f"no {kind} file for {build}"


def test_the_registry_entries_are_well_formed() -> None:
    """A blank filename or a zero size would make the disk guardrail wave through
    an 81.5 GB download."""
    for (build, kind), (fname, md5, size_gb) in CADD_UPSTREAM_FILES.items():
        assert fname.endswith(".tsv.gz"), f"{build}/{kind}: {fname!r}"
        assert size_gb > 0, f"{build}/{kind} declares size {size_gb}"
        if md5 is not None:
            assert len(md5) == 32 and set(md5) <= set("0123456789abcdef"), (
                f"{build}/{kind} has a malformed md5: {md5!r}"
            )


def test_the_grch38_files_carry_checksums() -> None:
    """GRCh38 is the documented default, so its downloads are verifiable.

    GRCh37's entries have no published md5 here, so those downloads are accepted
    unverified -- recorded rather than asserted away.
    """
    for kind in ("snv", "indel"):
        assert CADD_UPSTREAM_FILES[("GRCh38", kind)][1] is not None


# --- the subset cache -------------------------------------------------------


def test_the_subset_cache_round_trips(tmp_path: Path) -> None:
    """This file is what a cohort-scoped run rebuilds across sessions. If the
    format drifts, scores are silently lost and re-fetched, or worse, mis-keyed."""
    entries = {
        ("1", 10_000, "A", "G"): ("0.512", "12.34"),
        ("1", 10_001, "C", "T"): ("-0.11", "0.98"),
        ("X", 500, "G", "A"): ("3.7", "25.1"),
    }
    cache = tmp_path / "cached_lookup_SNVs.tsv.gz"
    _write_cached_subset_tsv(cache, "GRCh38", "v1.7", entries)
    assert cache.is_file()
    assert _read_cached_subset_tsv(cache) == entries


def test_the_subset_cache_is_sorted_by_coordinate(tmp_path: Path) -> None:
    """Written in coordinate order so it can be appended to and scanned cheaply."""
    entries = {
        ("X", 500, "G", "A"): ("1", "1"),
        ("1", 20_000, "A", "G"): ("2", "2"),
        ("1", 10_000, "A", "G"): ("3", "3"),
    }
    cache = tmp_path / "c.tsv.gz"
    _write_cached_subset_tsv(cache, "GRCh38", "v1.7", entries)
    with gzip.open(cache, "rt", encoding="utf-8") as fh:
        rows = [ln.split("\t")[:2] for ln in fh if not ln.startswith("#")]
    coords = [(r[0], int(r[1])) for r in rows]
    assert coords == [("1", 10_000), ("1", 20_000), ("X", 500)]


def test_alleles_are_upper_cased_on_the_way_back(tmp_path: Path) -> None:
    """A VCF may write lowercase bases; the catalog is upper-cased, so a cache
    read that preserved case would never match."""
    cache = tmp_path / "c.tsv.gz"
    with gzip.open(cache, "wt", encoding="utf-8") as fh:
        fh.write("# CADD GRCh38 v1.7\n1\t10000\ta\tg\t0.5\t12.0\n")
    assert _read_cached_subset_tsv(cache) == {("1", 10_000, "A", "G"): ("0.5", "12.0")}


def test_an_absent_cache_reads_as_empty(tmp_path: Path) -> None:
    assert _read_cached_subset_tsv(tmp_path / "nothing.tsv.gz") == {}


def test_a_truncated_cache_line_is_skipped_not_fatal(tmp_path: Path) -> None:
    """A run interrupted mid-write leaves a partial final line."""
    cache = tmp_path / "c.tsv.gz"
    with gzip.open(cache, "wt", encoding="utf-8") as fh:
        fh.write("1\t10000\tA\tG\t0.5\t12.0\n1\t10001\tC\n")
    assert _read_cached_subset_tsv(cache) == {("1", 10_000, "A", "G"): ("0.5", "12.0")}


# --- checksums and cache location -------------------------------------------


def test_the_md5_helper_matches_hashlib(tmp_path: Path) -> None:
    """Downloads are accepted or rejected on this, so it has to be plain md5."""
    blob = tmp_path / "x.bin"
    blob.write_bytes(b"cadd" * 5000)
    assert _md5_file_stream(blob) == hashlib.md5(blob.read_bytes()).hexdigest()


def test_the_cache_directory_follows_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An 81.5 GB download must be redirectable off the home partition."""
    monkeypatch.delenv("MULBIO_CACHE_DIR", raising=False)
    monkeypatch.setenv("MULBIO_CADD_CACHE_DIR", str(tmp_path / "scratch"))
    assert default_cadd_cache_dir() == (tmp_path / "scratch" / "cadd").resolve()

    monkeypatch.delenv("MULBIO_CADD_CACHE_DIR", raising=False)
    monkeypatch.setenv("MULBIO_CACHE_DIR", str(tmp_path / "shared"))
    assert default_cadd_cache_dir() == (tmp_path / "shared" / "cadd").resolve()


def test_a_directory_already_named_cadd_is_not_nested_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MULBIO_CADD_CACHE_DIR", str(tmp_path / "cadd"))
    assert default_cadd_cache_dir() == (tmp_path / "cadd").resolve()


# --- the local-path branch, which needs no network --------------------------


def test_a_local_path_is_used_as_given(tmp_path: Path) -> None:
    local = tmp_path / "whole_genome_SNVs.tsv.gz"
    local.write_bytes(b"")
    source = ensure_cadd_table(local, genome_build="GRCh38")
    assert source.path == local
    assert source.name == "cadd"
    assert source.snv_only is True, "the whole-genome CADD table holds SNVs only"
    assert source.allele_aware is True, "scores must be matched on the full allele"


def test_the_local_source_declares_the_columns_cadd_publishes(tmp_path: Path) -> None:
    """`#Chrom Pos Ref Alt RawScore PHRED` is CADD's layout; a drift here matches
    nothing and looks exactly like a cohort with no annotations."""
    source = cadd_source(tmp_path / "x.tsv.gz")
    assert (source.chrom_column, source.pos_column) == ("Chrom", "Pos")
    assert (source.ref_column, source.alt_column) == ("Ref", "Alt")
    assert [c.column for c in source.numeric] == ["PHRED", "RawScore"]


def test_a_subset_run_without_a_catalog_is_refused(tmp_path: Path) -> None:
    """The cohort-scoped modes exist to fetch only the catalog's variants, so
    there is nothing to fetch without one."""
    with pytest.raises(ValueError, match="catalog_path"):
        ensure_cadd_table(
            "auto:subset", genome_build="GRCh38", cache_dir=tmp_path, catalog_path=None
        )


def test_the_disk_guardrail_refuses_an_impossible_download(tmp_path: Path) -> None:
    """81.5 GB onto a disk that cannot hold it should fail before the first byte,
    naming the subset mode rather than filling the partition.
    """
    with pytest.raises(RuntimeError, match="DISK GUARDRAIL") as excinfo:
        ensure_cadd_table(
            "auto", genome_build="GRCh38", cache_dir=tmp_path, min_free_gb=10_000_000.0
        )
    message = str(excinfo.value)
    assert "auto:subset" in message, "the error does not point at the cheap alternative"
    assert "81.5" in message, "the error does not say how large the download is"
