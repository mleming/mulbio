"""VCF genotype fields into allele dosages.

`_parse_gt_alt_dosages` is nineteen lines and every genomic feature in the
project passes through it. It turns the `GT` field of a VCF record into
`(alt_index, dosage)` pairs: `0/1` carries one copy of the first alternate,
`1/1` carries two, `./.` carries nothing, and a multi-allelic `1/2` carries one
copy each of two different alternates.

A defect here is as quiet as defects get. The output is still a list of plausible
integers, the Set-BPE grammar still fits, every tensor still has the right shape,
and the only consequence is that the cohort's genotypes are wrong -- by a factor
of two if dosage is miscounted, or silently absent if a separator is mishandled.
Nothing downstream can tell.

The cases below are the ones a real VCF contains: both separators, phased and
unphased, hemizygous calls from the sex chromosomes, missing calls, extra FORMAT
fields after the genotype, and multi-allelic sites.
"""

from __future__ import annotations

import pytest

from mulbio.data.genomics_utils import _parse_gt_alt_dosages

# --- the ordinary biallelic cases -------------------------------------------


@pytest.mark.parametrize("gt", ["0/1", "1/0", "0|1", "1|0"])
def test_a_heterozygote_carries_one_copy(gt: str) -> None:
    """Phasing changes the notation, not the dose."""
    assert _parse_gt_alt_dosages(gt, 1) == [(1, 1)]


@pytest.mark.parametrize("gt", ["1/1", "1|1"])
def test_a_homozygous_alternate_carries_two_copies(gt: str) -> None:
    """The difference between one and two copies is most of the genetic signal."""
    assert _parse_gt_alt_dosages(gt, 1) == [(1, 2)]


@pytest.mark.parametrize("gt", ["0/0", "0|0"])
def test_a_homozygous_reference_carries_nothing(gt: str) -> None:
    """A reference call is the absence of a variant, not a variant with dosage 0.

    Emitting `(0, 2)` here would put the reference allele into the grammar as a
    token carried by nearly every subject.
    """
    assert _parse_gt_alt_dosages(gt, 1) == []


def test_a_hemizygous_call_carries_one_copy() -> None:
    """A single-allele genotype is chrX or chrY in a male sample.

    Reading it as homozygous would double every sex-chromosome dosage.
    """
    assert _parse_gt_alt_dosages("1", 1) == [(1, 1)]


def test_a_hemizygous_reference_carries_nothing() -> None:
    assert _parse_gt_alt_dosages("0", 1) == []


# --- missing data -----------------------------------------------------------


@pytest.mark.parametrize("gt", ["./.", ".|.", ".", "0/.", "./1", ".|1"])
def test_any_missing_allele_drops_the_call(gt: str) -> None:
    """A half-called genotype is not half a measurement.

    Treating `./1` as a heterozygote would invent a reference allele that was
    never observed.
    """
    assert _parse_gt_alt_dosages(gt, 1) == []


def test_an_empty_genotype_drops_the_call() -> None:
    assert _parse_gt_alt_dosages("", 1) == []
    assert _parse_gt_alt_dosages(":0,30:30", 1) == []


# --- the rest of the FORMAT column ------------------------------------------


@pytest.mark.parametrize(
    "gt",
    ["0/1:35,35:70:99", "1|1:0,40:40:99:1200,120,0", "0/1:.:.:.", "1/1:255,0,255"],
)
def test_trailing_format_fields_are_ignored(gt: str) -> None:
    """`GT` is the first colon-separated field; depth and quality follow it.

    The `.` inside a later field must not be read as a missing genotype -- a
    `0/1:.:.:.` record is a called heterozygote with unknown depth.
    """
    expected = [(1, 2)] if gt.startswith("1") else [(1, 1)]
    assert _parse_gt_alt_dosages(gt, 1) == expected


# --- multi-allelic sites ----------------------------------------------------


def test_two_different_alternates_each_carry_one_copy() -> None:
    """A `1/2` call is one copy of each alternate, not two of the first."""
    assert sorted(_parse_gt_alt_dosages("1/2", 2)) == [(1, 1), (2, 1)]


def test_a_homozygous_second_alternate_carries_two_copies() -> None:
    assert _parse_gt_alt_dosages("2/2", 2) == [(2, 2)]


def test_the_second_alternate_alone_is_not_credited_to_the_first() -> None:
    """Collapsing alternate indices would merge two distinct variants into one."""
    assert _parse_gt_alt_dosages("0/2", 2) == [(2, 1)]


def test_an_allele_index_beyond_the_record_is_ignored() -> None:
    """A `3` where the record declares two alternates is a malformed line.

    Indexing past the ALT list would attribute the dose to a variant that does
    not exist at that site.
    """
    assert _parse_gt_alt_dosages("1/3", 2) == [(1, 1)]
    assert _parse_gt_alt_dosages("3/3", 2) == []


def test_a_biallelic_record_ignores_a_second_alternate_index() -> None:
    assert _parse_gt_alt_dosages("1/2", 1) == [(1, 1)]


# --- separators and shapes --------------------------------------------------


def test_both_separators_give_the_same_dosage_at_a_multi_allelic_site() -> None:
    """The fast biallelic path and the general path must not disagree."""
    assert sorted(_parse_gt_alt_dosages("1|2", 2)) == sorted(
        _parse_gt_alt_dosages("1/2", 2)
    )


def test_a_polyploid_call_counts_every_copy() -> None:
    """Some callers emit more than two alleles; each one is still a copy."""
    assert _parse_gt_alt_dosages("1/1/1", 1) == [(1, 3)]


def test_non_numeric_alleles_are_skipped_without_raising() -> None:
    """One malformed record must not abort a whole-genome stream."""
    assert _parse_gt_alt_dosages("A/1", 1) == [(1, 1)]
    assert _parse_gt_alt_dosages("A/B", 1) == []
