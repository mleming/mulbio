"""`StochasticGenomicViewCompiler` builds the two views the genomic trunk trains on.

It runs inside DataLoader workers, turning a subject's `static_gen.pt` into an
aligned Student and Teacher pair of `[W, M]` window sets. Three of the trunk's
four loss terms are view-invariance objectives computed between those two views,
so what this class produces *is* the training signal -- and it had no test.

The property that matters most is alignment. Student and Teacher must cover the
same physical 50 kb windows, because `loss_decomp` matches the student's
shattered view against the teacher's intact view at the same loci. If the two
ever sampled different windows the objective would be comparing unrelated
genome, the loss would still fall, and the only evidence would be a trunk that
learns less than it should.

None of this needs a Tier-2 tree: a grammar tensor and a payload dict are the
whole input.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mulbio.data.genomic_views import (
    GenomicWindowViewConfig,
    StochasticGenomicViewCompiler,
)

K = 4
STREAMS = ("token_ids", "dosages", "ntv3_deltas", "is_ntv3_only", "token_mask")


def _grammar(
    path: Path,
    *,
    rules: list[tuple[int, int, int, int, int]] | None = None,
    has_ntv3: bool = False,
    vocab_size: int = 64,
) -> Path:
    """A Set-BPE grammar as `3_tensorize.py` writes one.

    `rules` rows are `(window_id, token_a, token_b, new_token, merged_position)`.
    """
    payload: dict[str, object] = {
        "vocab_size": vocab_size,
        "has_ntv3": has_ntv3,
        "ntv3_dim": K,
        "merge_rules": torch.tensor(rules or [], dtype=torch.long).reshape(-1, 5),
    }
    if has_ntv3:
        table = torch.arange(vocab_size * K, dtype=torch.float32).reshape(vocab_size, K)
        payload["base_ntv3_deltas"] = table / float(vocab_size * K)
    torch.save(payload, path)
    return path


def _payload(
    *,
    windows: list[int],
    positions: list[int],
    tokens: list[int],
    dosages: list[float],
    rare: tuple[list[int], list[int], list[float]] | None = None,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        "common_window_ids": torch.tensor(windows, dtype=torch.long),
        "common_positions": torch.tensor(positions, dtype=torch.long),
        "common_base_token_ids": torch.tensor(tokens, dtype=torch.long),
        "common_dosages": torch.tensor(dosages, dtype=torch.float32),
    }
    if rare is not None:
        r_win, r_pos, r_dos = rare
        out["rare_window_ids"] = torch.tensor(r_win, dtype=torch.long)
        out["rare_positions"] = torch.tensor(r_pos, dtype=torch.long)
        out["rare_dosages"] = torch.tensor(r_dos, dtype=torch.float32)
    return out


def _cfg(**over: object) -> GenomicWindowViewConfig:
    base: dict[str, object] = {"num_windows": 4, "max_tokens_per_window": 4, "ntv3_dim": K}
    base.update(over)
    return GenomicWindowViewConfig(**base)  # type: ignore[arg-type]


def _simple_payload(n_windows: int = 3, per_window: int = 2) -> dict[str, torch.Tensor]:
    windows, positions, tokens, dosages = [], [], [], []
    for w in range(n_windows):
        for j in range(per_window):
            windows.append(w)
            positions.append(w * 1000 + j * 10)
            tokens.append(1 + w * per_window + j)
            dosages.append(1.0 + j)
    return _payload(windows=windows, positions=positions, tokens=tokens, dosages=dosages)


# --- alignment --------------------------------------------------------------


def test_student_and_teacher_cover_the_same_windows(tmp_path: Path) -> None:
    """`loss_decomp` compares the two views at the same loci, or it compares noise."""
    comp = StochasticGenomicViewCompiler(
        _grammar(tmp_path / "g.pt"), cfg=_cfg(num_windows=3), is_train=True
    )
    torch.manual_seed(0)
    out = comp.compile_subject_payload(_simple_payload(n_windows=6))

    # Both views are compiled from one `chosen_windows` list, so the same window
    # rows must be occupied in each. If they ever sampled separately this is the
    # assertion that would catch it.
    assert torch.equal(
        out["student_token_mask"].any(dim=1), out["teacher_token_mask"].any(dim=1)
    ), "student and teacher occupy different window rows, so the views are misaligned"
    assert out["window_coords"].shape == (3,)
    assert out["window_valid_mask"].all(), "three windows requested, all should be valid here"
    for stream in STREAMS:
        s, t = out[f"student_{stream}"], out[f"teacher_{stream}"]
        assert s.shape == t.shape, f"{stream}: student and teacher disagree on shape"


def test_with_sampling_off_the_two_views_are_identical(tmp_path: Path) -> None:
    """The sharpest alignment check available.

    In train mode with every stochastic knob at zero the two views differ by
    nothing, so row `i` of each must describe the same window. Occupancy alone
    would not catch a teacher compiled against a different ordering of the same
    windows -- every row stays occupied either way.
    """
    g = _grammar(tmp_path / "g.pt", rules=[(w, 1 + w * 2, 2 + w * 2, 50 + w, 500) for w in range(4)])
    comp = StochasticGenomicViewCompiler(
        g,
        cfg=_cfg(
            num_windows=4, student_p_split=0.0, teacher_p_split=0.0,
            student_p_ntv3=0.0, teacher_p_ntv3=0.0,
        ),
        is_train=True,
    )
    torch.manual_seed(0)
    out = comp.compile_subject_payload(_simple_payload(n_windows=4, per_window=2))

    for stream in STREAMS:
        assert torch.equal(out[f"student_{stream}"], out[f"teacher_{stream}"]), (
            f"{stream} differs between the views with all sampling disabled, so the "
            "teacher is not being compiled against the student's windows"
        )


def test_a_window_is_never_listed_twice(tmp_path: Path) -> None:
    """Padding continues past the last real window rather than repeating it.

    Duplicated coordinates would make the cross-locus predictor see the same
    locus as both context and target.
    """
    comp = StochasticGenomicViewCompiler(
        _grammar(tmp_path / "g.pt"), cfg=_cfg(num_windows=6), is_train=False
    )
    out = comp.compile_subject_payload(_simple_payload(n_windows=2))

    coords = out["window_coords"].tolist()
    assert len(coords) == len(set(coords)), f"duplicate window coordinates: {coords}"
    assert out["window_valid_mask"].tolist() == [True, True, False, False, False, False]


# --- determinism ------------------------------------------------------------


def test_eval_mode_is_deterministic(tmp_path: Path) -> None:
    """An embedding must not depend on which epoch happened to produce it."""
    g = _grammar(tmp_path / "g.pt", rules=[(0, 1, 2, 40, 500)])
    comp = StochasticGenomicViewCompiler(g, cfg=_cfg(), is_train=False)
    payload = _simple_payload()

    first = comp.compile_subject_payload(payload)
    second = comp.compile_subject_payload(payload)
    for stream in STREAMS:
        for side in ("student", "teacher"):
            assert torch.equal(first[f"{side}_{stream}"], second[f"{side}_{stream}"]), (
                f"{side}_{stream} changed between two eval-mode compilations"
            )


def test_eval_mode_gives_the_teacher_the_student_view(tmp_path: Path) -> None:
    """With no sampling there is nothing to differ, so the views must coincide."""
    comp = StochasticGenomicViewCompiler(
        _grammar(tmp_path / "g.pt", rules=[(0, 1, 2, 40, 500)]), cfg=_cfg(), is_train=False
    )
    out = comp.compile_subject_payload(_simple_payload())
    for stream in STREAMS:
        assert torch.equal(out[f"student_{stream}"], out[f"teacher_{stream}"])


def test_train_mode_actually_produces_two_different_views(tmp_path: Path) -> None:
    """Identical views would make the invariance terms trivially zero."""
    g = _grammar(tmp_path / "g.pt", rules=[(w, 1 + w * 4, 2 + w * 4, 50 + w, 500) for w in range(4)])
    comp = StochasticGenomicViewCompiler(
        g, cfg=_cfg(num_windows=4, max_tokens_per_window=8, student_p_split=0.9, teacher_p_split=0.0),
        is_train=True,
    )
    payload = _simple_payload(n_windows=4, per_window=4)

    differed = False
    for seed in range(8):
        torch.manual_seed(seed)
        out = comp.compile_subject_payload(payload)
        if not torch.equal(out["student_token_ids"], out["teacher_token_ids"]):
            differed = True
            break
    assert differed, (
        "student and teacher token ids were identical across 8 seeds despite 0.9 merge "
        "dropout, so merge-rule dropout is not reaching the student view"
    )


# --- the grammar ------------------------------------------------------------


def test_a_merge_rule_combines_its_two_tokens(tmp_path: Path) -> None:
    """Set-BPE merges are what make a window a set of haplotype tokens, not variants."""
    g = _grammar(tmp_path / "g.pt", rules=[(0, 1, 2, 40, 500)])
    comp = StochasticGenomicViewCompiler(g, cfg=_cfg(), is_train=False)
    out = comp.compile_subject_payload(
        _payload(windows=[0, 0], positions=[100, 900], tokens=[1, 2], dosages=[2.0, 1.0])
    )

    ids = out["student_token_ids"][0]
    mask = out["student_token_mask"][0]
    kept = [int(i) for i, m in zip(ids.tolist(), mask.tolist(), strict=True) if m]
    assert kept == [40], f"expected tokens 1 and 2 merged into 40, got {kept}"
    assert float(out["student_dosages"][0, 0]) == pytest.approx(1.5), "dosage was not averaged"


def test_full_merge_dropout_leaves_the_tokens_unmerged(tmp_path: Path) -> None:
    g = _grammar(tmp_path / "g.pt", rules=[(0, 1, 2, 40, 500)])
    comp = StochasticGenomicViewCompiler(
        g, cfg=_cfg(student_p_split=1.0, teacher_p_split=1.0), is_train=True
    )
    torch.manual_seed(0)
    out = comp.compile_subject_payload(
        _payload(windows=[0, 0], positions=[100, 900], tokens=[1, 2], dosages=[2.0, 1.0])
    )

    ids = out["student_token_ids"][0]
    mask = out["student_token_mask"][0]
    kept = sorted(int(i) for i, m in zip(ids.tolist(), mask.tolist(), strict=True) if m)
    assert kept == [1, 2], f"p_split=1.0 should suppress every merge, got {kept}"


def test_tokens_are_ordered_by_position_within_a_window(tmp_path: Path) -> None:
    comp = StochasticGenomicViewCompiler(_grammar(tmp_path / "g.pt"), cfg=_cfg(), is_train=False)
    out = comp.compile_subject_payload(
        _payload(windows=[0, 0, 0], positions=[900, 100, 500], tokens=[3, 1, 2], dosages=[1.0, 1.0, 1.0])
    )
    ids = out["student_token_ids"][0]
    mask = out["student_token_mask"][0]
    kept = [int(i) for i, m in zip(ids.tolist(), mask.tolist(), strict=True) if m]
    assert kept == [1, 2, 3], f"tokens are not sorted by genomic position: {kept}"


# --- the NTv3 stream --------------------------------------------------------


def test_without_a_delta_table_nothing_is_demoted_to_the_id_free_stream(tmp_path: Path) -> None:
    """`p_ntv3` demotes a token to a prototype plus its functional delta.

    With no deltas loaded the delta is all zeros, so demoting would replace a
    learned token embedding with a constant and lose the variant entirely.
    `eff_p_ntv3` exists to stop that, and nothing downstream would have noticed.
    """
    comp = StochasticGenomicViewCompiler(
        _grammar(tmp_path / "g.pt", has_ntv3=False),
        cfg=_cfg(student_p_ntv3=1.0, teacher_p_ntv3=1.0),
        is_train=True,
    )
    torch.manual_seed(0)
    out = comp.compile_subject_payload(_simple_payload())

    assert not out["student_is_ntv3_only"].any(), (
        "tokens were demoted to the ID-free stream with no NTv3 table loaded, so they "
        "carry a constant-zero delta and their identity is gone"
    )
    assert out["student_ntv3_deltas"].abs().max() == 0.0


def test_with_a_delta_table_demotion_happens_and_carries_the_delta(tmp_path: Path) -> None:
    comp = StochasticGenomicViewCompiler(
        _grammar(tmp_path / "g.pt", has_ntv3=True),
        cfg=_cfg(student_p_ntv3=1.0, teacher_p_ntv3=0.0),
        is_train=True,
    )
    torch.manual_seed(0)
    out = comp.compile_subject_payload(_simple_payload())

    assert out["student_is_ntv3_only"].any(), "p_ntv3=1.0 demoted nothing"
    demoted = out["student_is_ntv3_only"]
    assert int((out["student_token_ids"][demoted] != 0).sum()) == 0, (
        "a demoted token kept its id; the ID-free stream must carry no token id"
    )
    assert not out["teacher_is_ntv3_only"].any(), "teacher p_ntv3=0.0 should demote nothing"


def test_a_rare_variant_arrives_on_the_id_free_stream(tmp_path: Path) -> None:
    """A variant too rare for a Set-BPE token has no id to carry."""
    comp = StochasticGenomicViewCompiler(_grammar(tmp_path / "g.pt"), cfg=_cfg(), is_train=False)
    out = comp.compile_subject_payload(
        _payload(
            windows=[0], positions=[100], tokens=[1], dosages=[1.0],
            rare=([0], [200], [2.0]),
        )
    )
    flags = out["student_is_ntv3_only"][0]
    mask = out["student_token_mask"][0]
    active = [bool(f) for f, m in zip(flags.tolist(), mask.tolist(), strict=True) if m]
    assert active == [False, True], f"expected one macro token then one rare one, got {active}"


# --- overflow and pass-through ----------------------------------------------


def test_a_window_is_truncated_to_its_token_budget(tmp_path: Path) -> None:
    comp = StochasticGenomicViewCompiler(
        _grammar(tmp_path / "g.pt"), cfg=_cfg(max_tokens_per_window=3), is_train=False
    )
    out = comp.compile_subject_payload(
        _payload(
            windows=[0] * 6, positions=list(range(6)), tokens=list(range(1, 7)),
            dosages=[1.0] * 6,
        )
    )
    assert int(out["student_token_mask"][0].sum()) == 3
    assert out["student_token_ids"].shape[1] == 3


def test_a_payload_without_common_variants_passes_through_untouched(tmp_path: Path) -> None:
    """Not every `gen` payload is a window set; the compiler must not mangle one."""
    comp = StochasticGenomicViewCompiler(_grammar(tmp_path / "g.pt"), cfg=_cfg(), is_train=False)
    raw = {"positions": torch.arange(4), "dosages": torch.ones(4)}
    assert comp.compile_subject_payload(dict(raw)) == raw


def test_the_transform_touches_only_genomic_events(tmp_path: Path) -> None:
    comp = StochasticGenomicViewCompiler(_grammar(tmp_path / "g.pt"), cfg=_cfg(), is_train=False)
    # The non-genomic payload deliberately carries the keys the compiler looks
    # for. A pass-through dict would survive either way, so it would not notice
    # the modality check going missing.
    decoy = _simple_payload()
    sample = {
        "events": [
            {"modality": "ehr_tab", "payload": decoy},
            {"modality": "gen", "payload": _simple_payload()},
        ]
    }
    out = comp(sample)
    assert "student_token_ids" not in out["events"][0]["payload"], (
        "a non-genomic event was compiled into window views; the modality check is gone"
    )
    assert out["events"][0]["payload"] is decoy
    assert "student_token_ids" in out["events"][1]["payload"]


def test_a_missing_grammar_file_is_not_fatal(tmp_path: Path) -> None:
    """A cohort can be tensorized before its grammar exists; that must degrade, not crash."""
    comp = StochasticGenomicViewCompiler(tmp_path / "absent.pt", cfg=_cfg(), is_train=False)
    out = comp.compile_subject_payload(_simple_payload())
    assert out["student_token_mask"].any(), "no tokens survived without a grammar"
    assert comp.rules_by_window == {}
