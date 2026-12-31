"""The cross-cohort EHR tabular vocabulary.

Each cohort names its tabular features its own way: MIMIC writes numeric itemids
with a separate label, eICU and HiRID write short names, and feature *order*
differs between them. Before this module the trunk indexed its embedding table
by position -- `f_idx + 1` -- so feature 3 of one cohort and feature 3 of another
shared an embedding while meaning different measurements. Training across
cohorts then averaged unrelated signals, and nothing failed.

The fix maps a cohort's feature name onto a canonical concept with a fixed id,
and hashes anything it does not recognise into a cohort-namespaced range. These
tests pin both halves, because the failure mode of each is silence: a concept
that stops resolving falls back to the hash and simply stops harmonising, and a
hash that stops being namespaced silently merges two cohorts' private features.

This module arrived uncallable -- `tensorize.py` used `resolve_ehr_feature_token_ids`
in four places without importing it -- which is what happens when nothing
executes the code. These are the tests that would have caught it.
"""

from __future__ import annotations

import pytest
import torch

from mulbio.data.ehr_tab_vocab import (
    CANONICAL_EHR_CONCEPTS,
    CANONICAL_ID_LIMIT,
    CONCEPT_TO_TOKEN_ID,
    DEFAULT_EHR_TAB_VOCAB_SIZE,
    MIMIC_KEY_TO_CONCEPT,
    resolve_ehr_concept_name,
    resolve_ehr_feature_token_id,
    resolve_ehr_feature_token_ids,
)

COHORTS = ("mimic_iv", "eicu", "hirid", "amsterdamumcdb")


# --- the property the module exists for -------------------------------------


@pytest.mark.parametrize(
    ("feature_key", "label"),
    [
        ("heart_rate", None),
        ("220045", "Heart Rate"),
        ("HR", "heart rate"),
        ("Heart Rate", None),
    ],
)
def test_one_concept_gets_one_id_whatever_the_cohort_calls_it(
    feature_key: str, label: str | None
) -> None:
    """The headline guarantee. Four spellings of heart rate, four cohorts, one id.

    If this breaks, cross-cohort training silently averages a vital sign with
    whatever else landed at the same embedding row.
    """
    ids = {ds: resolve_ehr_feature_token_id(feature_key, dataset=ds, label=label) for ds in COHORTS}
    assert len(set(ids.values())) == 1, f"{feature_key!r} disagreed across cohorts: {ids}"
    assert resolve_ehr_concept_name(feature_key, label=label) == "vital_heartrate"
    assert next(iter(ids.values())) < CANONICAL_ID_LIMIT


def test_a_canonical_concept_never_lands_in_the_hashed_range() -> None:
    """The two ranges must not overlap, or a curated concept could collide with
    some cohort's private feature."""
    for concept in CANONICAL_EHR_CONCEPTS:
        tid = CONCEPT_TO_TOKEN_ID[concept]
        assert 1 <= tid < CANONICAL_ID_LIMIT, (
            f"{concept} has id {tid} outside [1, {CANONICAL_ID_LIMIT})"
        )


def test_no_two_canonical_concepts_share_an_id() -> None:
    ids = [CONCEPT_TO_TOKEN_ID[c] for c in CANONICAL_EHR_CONCEPTS]
    assert len(set(ids)) == len(ids), "two canonical concepts collide"


@pytest.mark.parametrize(
    ("itemid", "expected"),
    [("lab:50912", "lab_creatinine"), ("lab:50931", "lab_glucose"), ("lab:50983", "lab_sodium")],
)
def test_a_mimic_itemid_resolves_without_a_label(itemid: str, expected: str) -> None:
    """MIMIC's own export does not always carry the human label alongside the
    itemid, so the itemid table has to stand on its own -- otherwise MIMIC
    silently stops harmonising whenever labels are absent."""
    assert resolve_ehr_concept_name(itemid) == expected
    ids = {ds: resolve_ehr_feature_token_id(itemid, dataset=ds) for ds in COHORTS}
    assert len(set(ids.values())) == 1, f"{itemid} disagreed across cohorts: {ids}"


def test_every_mimic_alias_points_at_a_real_concept() -> None:
    """A typo in the alias table would route a MIMIC itemid to a concept that has
    no id, and it would fall through to the hash without complaint."""
    for key, concept in MIMIC_KEY_TO_CONCEPT.items():
        assert concept in CONCEPT_TO_TOKEN_ID, f"{key!r} maps to unknown concept {concept!r}"


# --- cohort-specific features -----------------------------------------------


def test_an_unrecognised_feature_is_private_to_its_cohort() -> None:
    """Two cohorts' bespoke features must not be merged just because they share a
    name -- `local_score` means different things in different hospitals."""
    ids = {ds: resolve_ehr_feature_token_id("local_score", dataset=ds) for ds in COHORTS}
    assert len(set(ids.values())) == len(COHORTS), f"cohort namespacing collapsed: {ids}"

    # Checked over a population, not one feature: a single hashed id lands above
    # the limit about 86% of the time by chance even with the offset dropped, so
    # one sample would pass a broken implementation most runs.
    sample = [
        resolve_ehr_feature_token_id(f"local_feature_{i}", dataset="mimic_iv") for i in range(200)
    ]
    intruders = [t for t in sample if t < CANONICAL_ID_LIMIT]
    assert not intruders, (
        f"{len(intruders)} hashed ids fell inside the canonical range, where they "
        f"would collide with curated concepts: {sorted(intruders)[:5]}"
    )
    assert all(t < DEFAULT_EHR_TAB_VOCAB_SIZE for t in sample)


def test_an_unrecognised_feature_is_stable_across_runs() -> None:
    """Ids are baked into Tier-3 tensors, so they have to survive a re-run or a
    re-tensorized cohort stops matching an already-trained embedding table."""
    first = resolve_ehr_feature_token_id("local_score", dataset="eicu")
    assert all(
        resolve_ehr_feature_token_id("local_score", dataset="eicu") == first for _ in range(5)
    )


def test_an_already_namespaced_key_is_not_namespaced_twice() -> None:
    """A key that already carries its own prefix is taken as given."""
    a = resolve_ehr_feature_token_id("eicu:local_score", dataset="eicu")
    b = resolve_ehr_feature_token_id("eicu:local_score", dataset="mimic_iv")
    assert a == b, "an explicitly namespaced key changed meaning with the cohort"


@pytest.mark.parametrize("vocab_size", [32, 256, 1024])
def test_ids_stay_inside_a_smaller_vocabulary(vocab_size: int) -> None:
    """The trunk clamps out-of-range ids, so an id past `vocab_size` would be
    silently folded onto whatever sits at the boundary.

    The small sizes matter: canonical ids run past 32, so a vocabulary that tight
    is where an unclamped id escapes.
    """
    # Every curated concept, not a hand-picked few: ids run up to 77, so a
    # sample of low-numbered ones never reaches the clamp.
    keys = ["local_score", "another_local_one", *CANONICAL_EHR_CONCEPTS]
    for key in keys:
        tid = resolve_ehr_feature_token_id(key, dataset="eicu", vocab_size=vocab_size)
        assert 1 <= tid < vocab_size, (
            f"{key} resolved to {tid}, outside a {vocab_size}-token vocabulary"
        )


# --- label matching ---------------------------------------------------------


@pytest.mark.parametrize(
    "label", ["Heart Rate", "heart rate", "HEART  RATE", "Heart-Rate", " heart_rate "]
)
def test_label_matching_ignores_case_spacing_and_punctuation(label: str) -> None:
    """Cohorts punctuate labels differently; the concept is the same."""
    assert resolve_ehr_concept_name("999999", label=label) == "vital_heartrate"


def test_an_unknown_label_does_not_invent_a_concept() -> None:
    assert resolve_ehr_concept_name("999999", label="Some Bespoke Score") is None


def test_the_feature_key_wins_when_it_is_already_canonical() -> None:
    """A misleading label must not override a key that names its concept."""
    assert resolve_ehr_concept_name("vital_heartrate", label="Blood Pressure") == "vital_heartrate"


# --- the tensor the tensorizer writes ---------------------------------------


def test_the_batch_resolver_returns_one_long_id_per_feature() -> None:
    """`feature_token_ids` is indexed by the trainer with the per-event feature
    index, so its length and dtype are load-bearing."""
    names = ["heart_rate", "glucose", "local_score"]
    out = resolve_ehr_feature_token_ids(names, dataset="eicu")
    assert isinstance(out, torch.Tensor)
    assert out.dtype == torch.long
    assert out.shape == (len(names),)
    assert out[0].item() == resolve_ehr_feature_token_id("heart_rate", dataset="eicu")


def test_the_batch_resolver_passes_labels_through() -> None:
    """MIMIC resolves by itemid plus label, so dropping the label map would send
    every MIMIC feature to the hash."""
    names = ["220045", "999999"]
    labels = {"220045": "Heart Rate", "999999": "Bespoke Thing"}
    out = resolve_ehr_feature_token_ids(names, dataset="mimic_iv", labels=labels)
    assert out[0].item() < CANONICAL_ID_LIMIT, "a labelled MIMIC vital did not harmonise"
    assert out[1].item() >= CANONICAL_ID_LIMIT


def test_an_empty_feature_list_is_an_empty_tensor() -> None:
    out = resolve_ehr_feature_token_ids([], dataset="eicu")
    assert out.shape == (0,)
    assert out.dtype == torch.long


# --- known gaps -------------------------------------------------------------


@pytest.mark.xfail(
    reason=(
        "The canonical concepts exist but no alias reaches them from these short "
        "names: the alias table is built from MIMIC's long labels ('o2 saturation "
        "pulseoxymetry'), so a cohort writing 'spo2' or 'wbc' falls through to the "
        "cohort-private hash -- which is the exact merge this module exists to "
        "prevent. Adding the aliases turns this green."
    ),
    strict=True,
)
@pytest.mark.parametrize(
    ("feature_key", "expected_concept"),
    [
        ("spo2", "vital_sao2"),
        ("temperature", "vital_temperature_c"),
        ("wbc", "lab_wbc"),
    ],
)
def test_common_short_names_reach_their_canonical_concept(
    feature_key: str, expected_concept: str
) -> None:
    assert resolve_ehr_concept_name(feature_key) == expected_concept


def test_cohort_private_ids_are_spread_rather_than_clustered() -> None:
    """Hashed ids share 3,584 buckets, so collisions are expected at scale -- this
    pins that the hash is at least well spread, not that collisions never happen.
    Measured: about 1% of features collide at 100, 4% at 400.
    """
    names = [f"local_feature_{i}" for i in range(200)]
    ids = [resolve_ehr_feature_token_id(n, dataset="mimic_iv") for n in names]
    distinct = len(set(ids))
    assert distinct >= int(len(names) * 0.9), (
        f"only {distinct}/{len(names)} distinct ids; the hash is clustering"
    )
