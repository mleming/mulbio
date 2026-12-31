"""The `gen` route from Tier-2 variant calls to `static_gen.pt`.

`run_genomics_tensorize` fits a Set-BPE grammar across the cohort and then
encodes each subject against it. Two things make it worth testing beyond the
usual:

The grammar is fitted on the training subjects alone. A vocabulary built over
every subject encodes which variants the held-out set happens to carry, which is
the same leak as a scaler fitted across the whole cohort and just as invisible
afterwards -- the tensors are well-formed either way.

And the common/rare split is the architecture's central decision. A variant seen
often enough earns a learned token id; a rarer one goes to the ID-free stream to
be carried by its functional delta instead. Put a variant on the wrong side and
it either gets an embedding it cannot support or loses its identity entirely.

`DATA_ROOT` is a module constant with no environment override, so these redirect
it rather than writing into the repository's own `datasets/` tree.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import mulbio.data.utils as data_utils
from mulbio.data.utils import deterministic_train_subset

DATASET = "gentensortest"
WINDOW_BP = 50_000
N_SUBJECTS = 8


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(data_utils, "DATA_ROOT", tmp_path)
    return tmp_path


def _write_variants(
    tier2: Path, sid: str, sites: list[tuple[int, int]], *, chrom: int = 1
) -> None:
    """`sites` are `(allele_hash, position)` pairs for one subject."""
    out = tier2 / sid / "gen"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "static_variants.npz",
        chrom_id=np.full(len(sites), chrom, dtype=np.int32),
        pos=np.asarray([p for _, p in sites], dtype=np.int64),
        allele_hash=np.asarray([h for h, _ in sites], dtype=np.int64),
        dosage=np.ones(len(sites), dtype=np.float32),
    )


def _run(**over: object) -> int:
    from mulbio.data.genomics_utils import run_genomics_tensorize

    kwargs: dict[str, object] = {
        "dataset": DATASET,
        "window_bp": WINDOW_BP,
        "min_common_count": 3,
        "max_merges_per_window": 8,
        "ntv3_dim": 4,
        "genomic_window_size": 64,
        "min_free_gb": 0.0,
    }
    kwargs.update(over)
    return int(run_genomics_tensorize(**kwargs))  # type: ignore[arg-type]


def _subject_ids() -> list[str]:
    return [f"S{i}" for i in range(N_SUBJECTS)]


def _split() -> tuple[set[str], list[str]]:
    sids = _subject_ids()
    train = deterministic_train_subset(sids, DATASET, seed=42, train_ratio=0.8)
    return train, sorted(set(sids) - train)


def _tier2() -> Path:
    return data_utils.get_tier_dir(DATASET, "2_preprocessed")


def _tier3() -> Path:
    return data_utils.get_tier_dir(DATASET, "3_tensor")


def _payload(sid: str) -> dict[str, torch.Tensor]:
    return torch.load(_tier3() / sid / "gen" / "static_gen.pt", weights_only=False)


# --- the common / rare decision ---------------------------------------------


def test_a_shared_variant_earns_a_token_and_a_singleton_does_not(data_root: Path) -> None:
    tier2 = _tier2()
    shared = [(h, 1_000 + h * 60_000) for h in range(4)]
    for i, sid in enumerate(_subject_ids()):
        _write_variants(tier2, sid, shared + [(500 + i, 3_000_000 + i)])

    assert _run() == N_SUBJECTS

    payload = _payload("S0")
    assert payload["common_base_token_ids"].numel() == 4, (
        "four variants carried by every subject should all have become base tokens"
    )
    assert payload["rare_positions"].numel() == 1, (
        "the per-subject singleton should have gone to the ID-free rare stream"
    )
    assert payload["is_static"] is True


def test_the_common_threshold_is_respected(data_root: Path) -> None:
    """`min_common_count` is the line between a learned id and a functional delta."""
    tier2 = _tier2()
    train, _ = _split()
    train_sorted = sorted(train)
    for sid in _subject_ids():
        sites = [(1, 1_000)]  # carried by everyone
        if sid in train_sorted[:2]:
            sites.append((2, 2_000_000))  # carried by exactly two training subjects
        _write_variants(tier2, sid, sites)

    _run(min_common_count=3)
    payload = _payload(train_sorted[0])
    assert payload["common_base_token_ids"].numel() == 1, (
        "a variant in 2 training subjects passed a threshold of 3"
    )
    assert payload["rare_positions"].numel() == 1


def test_the_grammar_ignores_subjects_outside_the_training_split(data_root: Path) -> None:
    """A vocabulary fitted across every subject encodes the held-out set.

    The leak is invisible afterwards: the tensors are well-formed, every stage
    runs, and the only trace is a trunk that has seen which variants its
    validation subjects carry. So this gives a variant to exactly three HELD-OUT
    subjects and requires it to stay rare.
    """
    tier2 = _tier2()
    train, held_out = _split()
    assert len(held_out) >= 2, f"fixture needs 2 held-out subjects, got {held_out}"

    # The threshold is 2 and exactly 2 HELD-OUT subjects carry the variant, so it
    # crosses the line if and only if the grammar counted outside the training split.
    for sid in _subject_ids():
        sites = [(1, 1_000)]
        if sid in held_out[:2]:
            sites.append((2, 2_000_000))
        _write_variants(tier2, sid, sites)

    _run(min_common_count=2)

    carrier = _payload(held_out[0])
    assert carrier["common_base_token_ids"].numel() == 1, (
        "a variant carried only by HELD-OUT subjects became a base token, so the "
        "grammar is fitted across the whole cohort and the split leaks"
    )
    assert carrier["rare_positions"].numel() == 1


def test_a_variant_in_enough_training_subjects_does_become_a_token(data_root: Path) -> None:
    """Control: the leakage test must be capable of failing."""
    tier2 = _tier2()
    train, _ = _split()
    train_sorted = sorted(train)

    for sid in _subject_ids():
        sites = [(1, 1_000)]
        if sid in train_sorted[:2]:
            sites.append((2, 2_000_000))
        _write_variants(tier2, sid, sites)

    _run(min_common_count=2)
    carrier = _payload(train_sorted[0])
    assert carrier["common_base_token_ids"].numel() == 2, (
        "a variant carried by two TRAINING subjects stayed rare, so the test above "
        "would pass even if the grammar counted nobody at all"
    )


# --- coordinates ------------------------------------------------------------


def test_variants_in_one_window_share_a_window_id(data_root: Path) -> None:
    """Window assignment is what makes a 50 kb block a set rather than a sequence."""
    tier2 = _tier2()
    # Three sites inside one 50 kb window, one in the next.
    sites = [(1, 1_000), (2, 20_000), (3, 40_000), (4, 60_000)]
    for sid in _subject_ids():
        _write_variants(tier2, sid, sites)

    _run()
    payload = _payload("S0")
    window_ids = payload["common_window_ids"].tolist()
    assert len(set(window_ids)) == 2, f"expected two distinct windows, got {set(window_ids)}"
    assert window_ids.count(window_ids[0]) == 3, "the first window should hold three variants"
    assert payload["window_bp"] == WINDOW_BP


def test_positions_are_sorted_within_a_window(data_root: Path) -> None:
    tier2 = _tier2()
    for sid in _subject_ids():
        _write_variants(tier2, sid, [(1, 40_000), (2, 1_000), (3, 20_000)])

    _run()
    positions = _payload("S0")["common_positions"].tolist()
    assert positions == sorted(positions), f"variant positions are unsorted: {positions}"


def test_merge_rules_form_when_variants_co_occur(data_root: Path) -> None:
    """Set-BPE is the point of the grammar; no merges means no haplotype tokens."""
    tier2 = _tier2()
    sites = [(h, 1_000 + h * 5_000) for h in range(6)]
    for sid in _subject_ids():
        _write_variants(tier2, sid, sites)

    _run(max_merges_per_window=8)
    grammar = torch.load(_tier3() / "gen_grammar_compiled.pt", weights_only=True)
    assert int(grammar["merge_rules"].shape[0]) > 0, (
        "six variants sharing one 50 kb window produced no merge rules, so every token "
        "stays a single variant and the grammar is doing nothing"
    )
    assert int(grammar["vocab_size"]) > 6, "merged tokens were not added to the vocabulary"


# --- the handoff to training ------------------------------------------------


def test_the_written_tensor_is_what_the_view_compiler_consumes(data_root: Path) -> None:
    """The tensorizer's output and the compiler's input are one contract.

    They live in different modules and nothing else checks that they still agree.
    """
    from mulbio.data.genomic_views import (
        GenomicWindowViewConfig,
        StochasticGenomicViewCompiler,
    )

    tier2 = _tier2()
    sites = [(h, 1_000 + h * 5_000) for h in range(6)]
    for i, sid in enumerate(_subject_ids()):
        _write_variants(tier2, sid, sites + [(900 + i, 2_000_000 + i)])
    _run(max_merges_per_window=8)

    compiler = StochasticGenomicViewCompiler(
        _tier3() / "gen_grammar_compiled.pt",
        cfg=GenomicWindowViewConfig(num_windows=4, max_tokens_per_window=8, ntv3_dim=4),
        is_train=False,
    )
    views = compiler.compile_subject_payload(_payload("S0"))

    assert views["student_token_mask"].any(), (
        "the compiler produced no tokens from a freshly written static_gen.pt, so the "
        "tensorizer's output and the compiler's expected input have drifted apart"
    )
    assert views["window_valid_mask"].any()
    assert views["student_token_ids"].shape == (4, 8)


def test_a_rerun_leaves_finished_subjects_alone(data_root: Path) -> None:
    tier2 = _tier2()
    for sid in _subject_ids():
        _write_variants(tier2, sid, [(1, 1_000), (2, 20_000)])

    assert _run() == N_SUBJECTS
    assert _run() == 0, "already-encoded subjects were re-encoded"
