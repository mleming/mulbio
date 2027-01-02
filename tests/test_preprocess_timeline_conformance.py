"""Every `2_preprocess.py` must write its timeline through the shared writer.

`test_tier2_contract.py` validates real output, which is the check that matters --
but it skips wherever a cohort has not been preprocessed, and that is every CI
runner. So a cohort could hand-roll `subject_timeline.json`, omit half the schema,
and GitHub would stay green.

This file closes that gap by reading the scripts rather than their output, so it
runs anywhere. It is a weaker check -- it proves the canonical writer is called,
not that the result is right -- but it is the one that fires on a pull request.

Three cohorts were hand-rolling the payload when this was written: `abide` omitted
`t0_source`, `date_shift_note`, `modalities_present` and `censoring`; `openneuro`
omitted the first, second and fourth; `ixi` happened to be complete but had no
guarantee of staying so.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = REPO_ROOT / "datasets"

# The standard is a class a cohort fills and writes once. `SubjectRecord.write`
# owns the schema, derives `modalities_present` from the events, validates every
# filename against the temporal convention, and refuses a null `t0_iso` -- so a
# cohort that uses it cannot produce the defects the older writers allowed.
RECORD_CLASS = "SubjectRecord"
RECORD_WRITE = "write"
# The lower-level writers, still correct but easy to call incompletely: they take
# `modalities_present` as an argument, which is how two cohorts got it wrong.
LEGACY_WRITERS = {"write_subject_timeline", "upsert_subject_timeline"}
CANONICAL_WRITERS = LEGACY_WRITERS | {RECORD_CLASS}

# Cohorts still on a legacy writer. This list may shrink and never grow: a new
# cohort has no reason to start on the old path.
NOT_YET_ON_SUBJECT_RECORD: frozenset[str] = frozenset(
    {"adni", "cptac", "eicu", "hgdp", "hirid", "mimic_iv", "oasis"}
)
TIMELINE_FILE = "subject_timeline.json"
# Fields that appear in a timeline and essentially nowhere else.
TIMELINE_ONLY_FIELDS = {
    "t0_source",
    "date_shift_note",
    "modalities_present",
    "static_covariates",
    "censoring",
}

PREPROCESSORS = sorted(DATASETS.glob("*/2_preprocess.py"))
COHORT_IDS = [p.parent.name for p in PREPROCESSORS]

# Cohorts that legitimately write no Tier-2 timeline, with the reason. An entry
# here is a claim that the cohort has no per-subject temporal record to anchor,
# not a licence to skip the schema -- and it is checked, so a cohort that starts
# writing one cannot keep hiding behind it.
#
# `hgdp` was listed here and should not have been: it calls
# `upsert_subject_timeline`, so the exemption was excusing a cohort that already
# conformed, and would have gone on excusing it if that stopped being true.
NO_TIMELINE_EXPECTED: dict[str, str] = {
    "1000_genomes": (
        "germline-only cohort: variants carry no acquisition time, so Tier-2 "
        "writes static_* payloads with no subject timeline to anchor."
    ),
}


def _calls(tree: ast.AST) -> set[str]:
    """Every function name called anywhere in the module."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def _mentions_timeline(source: str) -> bool:
    return TIMELINE_FILE in source


@pytest.mark.parametrize("script", PREPROCESSORS, ids=COHORT_IDS)
def test_the_timeline_goes_through_the_shared_writer(script: Path) -> None:
    """A cohort that writes a timeline must not assemble the payload itself.

    Hand-rolling is not a style preference here: the schema has eight fields and
    Tier-3 reads all of them, so every payload built by hand is a chance to omit
    one silently.
    """
    cohort = script.parent.name
    source = script.read_text(encoding="utf-8")
    calls = _calls(ast.parse(source))

    if cohort in NO_TIMELINE_EXPECTED:
        # The exemption has to stay true. A cohort that starts writing a timeline
        # while still listed here would skip the schema check silently, which is
        # the failure this whole file exists to prevent.
        assert not (calls & CANONICAL_WRITERS) and not _mentions_timeline(source), (
            f"{cohort} is exempted as writing no Tier-2 timeline, but it does. "
            "Remove its entry from NO_TIMELINE_EXPECTED so the schema is checked."
        )
        return

    # No escape hatch: mentioning the file is not evidence of writing it correctly,
    # and a cohort that writes none must say so by name above.
    assert calls & CANONICAL_WRITERS, (
        f"{cohort}/2_preprocess.py builds {TIMELINE_FILE} by hand. Call "
        f"{' or '.join(sorted(CANONICAL_WRITERS))} so the canonical fields cannot "
        "be omitted, then augment the file with any cohort-specific keys."
    )


@pytest.mark.parametrize("script", PREPROCESSORS, ids=COHORT_IDS)
def test_no_cohort_assembles_a_timeline_payload_literally(script: Path) -> None:
    """Catch the specific shape the three offenders shared.

    A dict literal carrying `subject_id` and `t0_iso` that is then dumped to JSON
    is a timeline payload whatever the variable is called.
    """
    cohort = script.parent.name
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        keys = {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        # `subject_id` + `t0_iso` alone is too loose: cptac stamps both onto every
        # note record. A timeline is identified by also carrying a field that only
        # a timeline has.
        if {"subject_id", "t0_iso"} <= keys and keys & TIMELINE_ONLY_FIELDS:
            raise AssertionError(
                f"{cohort}/2_preprocess.py:{node.lineno} assembles a timeline payload "
                f"as a dict literal ({sorted(keys)}). Use the shared writer; the "
                "canonical schema has eight fields and Tier-3 reads all of them."
            )


def test_the_exemptions_name_real_cohorts() -> None:
    """A stale exemption silently excuses a future cohort that reuses the name."""
    stale = sorted(set(NO_TIMELINE_EXPECTED) - set(COHORT_IDS))
    assert not stale, f"exemptions for cohorts with no 2_preprocess.py: {stale}"


def test_the_parametrization_is_not_empty() -> None:
    """Without this, deleting the glob would make every case above vanish silently."""
    assert len(PREPROCESSORS) >= 10, COHORT_IDS


@pytest.mark.parametrize("script", PREPROCESSORS, ids=COHORT_IDS)
def test_the_cohort_uses_the_subject_record_class(script: Path) -> None:
    """The standard is `SubjectRecord`; the legacy writers are a recorded debt.

    Checking for the class rather than for a set of function names is the point:
    a cohort can call `write_subject_timeline` with `modalities_present=["im"]`
    hardcoded and be wrong, which is exactly what `abide` and `openneuro` did.
    `SubjectRecord` derives that field, so using it is evidence, not a gesture.
    """
    cohort = script.parent.name
    if cohort in NO_TIMELINE_EXPECTED:
        pytest.skip(f"{cohort} writes no Tier-2 timeline")
    source = script.read_text(encoding="utf-8")
    uses_record = RECORD_CLASS in _calls(ast.parse(source))
    if cohort in NOT_YET_ON_SUBJECT_RECORD:
        assert not uses_record, (
            f"{cohort} now uses {RECORD_CLASS}; remove it from "
            "NOT_YET_ON_SUBJECT_RECORD so it cannot slip back."
        )
        return
    assert uses_record, (
        f"{cohort}/2_preprocess.py does not construct {RECORD_CLASS}. Fill one and "
        f"call .{RECORD_WRITE}() so the schema, modalities_present and the filename "
        "convention are enforced at the source rather than audited afterwards."
    )


def test_the_migration_debt_names_real_cohorts() -> None:
    """A stale entry would excuse a future cohort that reuses the name."""
    stale = sorted(NOT_YET_ON_SUBJECT_RECORD - set(COHORT_IDS))
    assert not stale, f"debt entries for cohorts with no 2_preprocess.py: {stale}"


def test_the_debt_does_not_overlap_the_timeline_exemptions() -> None:
    """A cohort cannot be both exempt from writing one and owing a migration."""
    both = sorted(NOT_YET_ON_SUBJECT_RECORD & set(NO_TIMELINE_EXPECTED))
    assert not both, f"listed in both NO_TIMELINE_EXPECTED and the debt: {both}"
