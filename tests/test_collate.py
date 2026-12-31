"""Batch assembly: every training batch in this repository passes through here.

`collate_longitudinal_subjects` packs a batch of subjects into sparse per-modality
buckets carrying `batch_idx` and `time_idx`, the encoders run over those buckets,
and `scatter_modality_latents` puts the results back onto a `[B, T_max, D]` grid.
The indices are the only thing tying a latent to the subject and visit it came
from, and nothing checked them.

A defect there is silent in the worst way: one patient's scan is attributed to
another patient's timeline, every shape still matches, the loss still falls, and
the model learns from a cohort that does not exist. `test_a_latent_returns_to_the
_subject_and_visit_it_came_from` is the round trip that catches it.

The padding rules matter for the same reason. `step_delta_days` must be zero at a
subject's first visit and across padding, because a nonzero gap at a padded slot
is a visit the subject never had.
"""
from __future__ import annotations

from typing import Any

import pytest
import torch

from mulbio.data.collate import (
    _collate_tensor_sequence,
    collate_longitudinal_pairs,
    collate_longitudinal_subjects,
    collate_payload_list,
    scatter_modality_latents,
)


def _event(modality: str, day: float, payload: Any, *, static: bool = False) -> dict[str, Any]:
    return {
        "modality": modality,
        "days_from_t0": day,
        "payload": payload,
        "is_static": static,
    }


def _subject(sid: str, events: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "subject_id": sid,
        "dataset": "collatetest",
        "t0_iso": "2015-01-01T00:00:00",
        "events": events,
    }
    sample.update(over)
    return sample


# --- padding ----------------------------------------------------------------


def test_equal_shapes_stack_without_a_mask() -> None:
    """Uniform volumes must not acquire a spurious sequence mask."""
    stacked, mask = _collate_tensor_sequence([torch.zeros(1, 4, 4, 4) for _ in range(3)])
    assert stacked.shape == (3, 1, 4, 4, 4)
    assert mask is None


def test_variable_length_sequences_are_right_padded_and_masked() -> None:
    stacked, mask = _collate_tensor_sequence(
        [torch.ones(2), torch.ones(5), torch.ones(3)], pad_value=-1.0
    )
    assert stacked.shape == (3, 5)
    assert mask is not None
    assert mask.tolist() == [
        [True, True, False, False, False],
        [True, True, True, True, True],
        [True, True, True, False, False],
    ]
    assert float(stacked[0, 2]) == -1.0, "padding did not use the requested fill value"
    assert float(stacked[0, 0]) == 1.0, "real data was overwritten by padding"


def test_two_dimensional_sequences_pad_along_time_only() -> None:
    stacked, mask = _collate_tensor_sequence([torch.ones(2, 7), torch.ones(4, 7)])
    assert stacked.shape == (2, 4, 7)
    assert mask is not None and mask[0].tolist() == [True, True, False, False]


def test_a_feature_dimension_mismatch_is_refused() -> None:
    """Padding a feature axis would invent measurements that were never taken."""
    with pytest.raises(ValueError, match="feature dimensions"):
        _collate_tensor_sequence([torch.ones(2, 7), torch.ones(2, 9)])


def test_volumes_of_different_shapes_are_refused_not_padded() -> None:
    """A 3D grid mismatch means the resampling step was skipped upstream."""
    with pytest.raises(ValueError, match="auto-pad"):
        _collate_tensor_sequence([torch.ones(1, 4, 4, 4), torch.ones(1, 8, 8, 8)])


# --- payload collation ------------------------------------------------------


def test_an_empty_payload_list_collates_to_nothing() -> None:
    assert collate_payload_list([]) == {}


def test_bare_tensors_collate_under_a_tensor_key() -> None:
    out = collate_payload_list([torch.ones(3), torch.ones(5)])
    assert out["tensor"].shape == (2, 5)
    assert out["seq_mask"].shape == (2, 5)


def test_a_padded_key_gets_its_own_mask() -> None:
    out = collate_payload_list(
        [{"input_ids": torch.ones(3)}, {"input_ids": torch.ones(6)}]
    )
    assert out["input_ids"].shape == (2, 6)
    assert out["input_ids_mask"].tolist()[0] == [True, True, True, False, False, False]


def test_a_key_missing_from_one_payload_is_dropped_not_fatal() -> None:
    """Optional debug fields appear on some tensors and not others.

    Intersecting the keys is what stops one stray field failing a whole batch.
    """
    out = collate_payload_list(
        [
            {"values": torch.ones(2), "debug_note": "written by an older run"},
            {"values": torch.ones(2)},
        ]
    )
    assert "values" in out
    assert "debug_note" not in out, "a key present in only one payload reached the batch"


def test_numeric_scalars_become_a_tensor_but_booleans_do_not() -> None:
    """A flag collapsed into a float column reads downstream as a measurement."""
    numeric = collate_payload_list([{"age": 61.0}, {"age": 72.0}])
    assert torch.is_tensor(numeric["age"])
    assert numeric["age"].tolist() == [61.0, 72.0]

    flags = collate_payload_list([{"ok": True}, {"ok": False}])
    assert not torch.is_tensor(flags["ok"]), "booleans were cast into a float tensor"
    assert flags["ok"] == [True, False]


def test_strings_pass_through_as_a_list() -> None:
    out = collate_payload_list([{"acq_date_iso": "2015-01-02"}, {"acq_date_iso": "2015-03-04"}])
    assert out["acq_date_iso"] == ["2015-01-02", "2015-03-04"]


# --- the subject batch ------------------------------------------------------


def test_an_empty_batch_is_refused() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        collate_longitudinal_subjects([])


def test_subjects_are_padded_to_the_longest_timeline() -> None:
    batch = collate_longitudinal_subjects(
        [
            _subject("A", [_event("im", 0.0, torch.zeros(1, 2, 2, 2))]),
            _subject(
                "B",
                [
                    _event("im", 0.0, torch.zeros(1, 2, 2, 2)),
                    _event("im", 10.0, torch.zeros(1, 2, 2, 2)),
                    _event("im", 25.0, torch.zeros(1, 2, 2, 2)),
                ],
            ),
        ]
    )
    assert batch["subject_ids"] == ["A", "B"]
    assert batch["lengths"].tolist() == [1, 3]
    assert batch["visit_mask"].tolist() == [
        [True, False, False],
        [True, True, True],
    ]
    assert batch["days_from_t0"][1].tolist() == [0.0, 10.0, 25.0]
    assert float(batch["days_from_t0"][0, 1]) == 0.0, "a padded slot carries a day value"


def test_the_step_gap_is_zero_at_the_first_visit_and_across_padding() -> None:
    """A nonzero gap on a padded slot is a visit the subject never had."""
    batch = collate_longitudinal_subjects(
        [
            _subject("A", [_event("im", 0.0, torch.zeros(1, 2, 2, 2))]),
            _subject(
                "B",
                [
                    _event("im", 5.0, torch.zeros(1, 2, 2, 2)),
                    _event("im", 12.0, torch.zeros(1, 2, 2, 2)),
                ],
            ),
        ]
    )
    assert batch["step_delta_days"][0].tolist() == [0.0, 0.0]
    assert batch["step_delta_days"][1].tolist() == [0.0, 7.0]


def test_the_pairwise_gap_matrix_is_antisymmetric_and_masked() -> None:
    batch = collate_longitudinal_subjects(
        [
            _subject(
                "A",
                [
                    _event("im", 0.0, torch.zeros(1, 2, 2, 2)),
                    _event("im", 4.0, torch.zeros(1, 2, 2, 2)),
                ],
            ),
            # A nonzero day here is what makes the padding check meaningful: with
            # day 0 the masked and unmasked results would both be zero.
            _subject("B", [_event("im", 7.0, torch.zeros(1, 2, 2, 2))]),
        ]
    )
    deltas = batch["delta_days_matrix"]
    assert float(deltas[0, 0, 1]) == 4.0, "delta[i, j] should be t_j - t_i"
    assert float(deltas[0, 1, 0]) == -4.0
    assert float(deltas[1, 0, 1]) == 0.0, (
        "a pair involving a padded slot carries a nonzero gap, so the mask is not "
        "being applied and the model sees a visit the subject never had"
    )
    assert float(deltas[1, 1, 0]) == 0.0
    assert batch["pair_mask"][1].tolist() == [[True, False], [False, False]]


def test_a_static_event_leaves_the_timeline(tmp_path: object) -> None:
    """Germline genomics has no visit; putting it on the timeline invents one."""
    batch = collate_longitudinal_subjects(
        [
            _subject(
                "A",
                [
                    _event("im", 0.0, torch.zeros(1, 2, 2, 2)),
                    _event("gen", 0.0, {"dosages": torch.ones(4)}, static=True),
                ],
            )
        ]
    )
    assert batch["lengths"].tolist() == [1], "a static event was counted as a visit"
    assert "gen" in batch["static"]
    assert batch["static"]["gen"]["batch_idx"].tolist() == [0]
    assert "gen" not in batch["modalities"]


def test_padded_slots_carry_no_modality() -> None:
    batch = collate_longitudinal_subjects(
        [
            _subject("A", [_event("im", 0.0, torch.zeros(1, 2, 2, 2))]),
            _subject(
                "B",
                [
                    _event("im", 0.0, torch.zeros(1, 2, 2, 2)),
                    _event("ehr_txt", 3.0, {"input_ids": torch.ones(4, dtype=torch.long)}),
                ],
            ),
        ]
    )
    assert int(batch["modality_ids"][0, 1]) == 0, "a padded slot was given a modality id"
    assert int(batch["modality_ids"][1, 0]) != 0


def test_covariates_and_censoring_stay_aligned_with_their_subjects() -> None:
    batch = collate_longitudinal_subjects(
        [
            _subject(
                "A", [_event("im", 0.0, torch.zeros(1, 2, 2, 2))],
                static_covariates={"anchor_age": 61.0},
                censoring={"event_observed": 1},
            ),
            _subject(
                "B", [_event("im", 0.0, torch.zeros(1, 2, 2, 2))],
                static_covariates={"anchor_age": 72.0},
                censoring={"event_observed": 0},
            ),
        ]
    )
    assert [c["anchor_age"] for c in batch["static_covariates"]] == [61.0, 72.0]
    assert [c["event_observed"] for c in batch["censoring"]] == [1, 0]


# --- the round trip ---------------------------------------------------------


def test_a_latent_returns_to_the_subject_and_visit_it_came_from() -> None:
    """The property the whole packing scheme exists to guarantee.

    `batch_idx` and `time_idx` are the only link between an encoder output and
    the subject-visit that produced it. Get them wrong and one patient's scan is
    attributed to another patient's timeline: every shape still matches, the loss
    still falls, and the cohort the model learns from does not exist.
    """
    batch = collate_longitudinal_subjects(
        [
            _subject("A", [_event("im", 0.0, torch.full((1, 2, 2, 2), 10.0))]),
            _subject(
                "B",
                [
                    _event("im", 1.0, torch.full((1, 2, 2, 2), 20.0)),
                    _event("im", 2.0, torch.full((1, 2, 2, 2), 30.0)),
                ],
            ),
        ]
    )
    packed = batch["modalities"]["im"]
    # Stand in for the encoder: each event's latent is its own constant value.
    volumes = packed["data"]["tensor"] if "tensor" in packed["data"] else packed["data"]["volume"]
    latents = volumes.flatten(1).mean(dim=1, keepdim=True).expand(-1, 3).contiguous()

    grid = scatter_modality_latents(
        {"im": latents}, batch["modalities"], batch_size=2, t_max=2, latent_dim=3
    )
    assert grid.shape == (2, 2, 3)
    assert float(grid[0, 0, 0]) == pytest.approx(10.0), "subject A's scan did not return to A"
    assert float(grid[1, 0, 0]) == pytest.approx(20.0)
    assert float(grid[1, 1, 0]) == pytest.approx(30.0), "B's two visits are in the wrong order"
    assert float(grid[0, 1, 0]) == 0.0, "a padded slot received a latent"


def test_scattering_an_absent_modality_leaves_the_grid_alone() -> None:
    batch = collate_longitudinal_subjects(
        [_subject("A", [_event("im", 0.0, torch.zeros(1, 2, 2, 2))])]
    )
    grid = scatter_modality_latents(
        {"gen": torch.ones(0, 3)}, batch["modalities"], batch_size=1, t_max=1, latent_dim=3
    )
    assert float(grid.abs().sum()) == 0.0


# --- the pair batch ---------------------------------------------------------


def test_an_empty_pair_batch_is_refused() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        collate_longitudinal_pairs([])


def _pair(sid: str, c_mod: str, t_mod: str, c_day: float, t_day: float) -> dict[str, Any]:
    return {
        "subject_id": sid,
        "dataset": "collatetest",
        "context_modality": c_mod,
        "target_modality": t_mod,
        "context": torch.full((1, 2, 2, 2), c_day),
        "target": torch.full((1, 2, 2, 2), t_day),
        "t_context_days": torch.tensor(c_day),
        "t_target_days": torch.tensor(t_day),
        "delta_days": torch.tensor(t_day - c_day),
    }


def test_a_pair_batch_keeps_context_and_target_apart() -> None:
    """Context and target are different points in time; merging them leaks the future."""
    batch = collate_longitudinal_pairs([_pair("A", "im", "im", 0.0, 90.0)])

    assert batch["subject_ids"] == ["A"]
    assert float(batch["delta_days"][0]) == pytest.approx(90.0)
    ctx = batch["context_by_modality"]["im"]["data"]["tensor"]
    tgt = batch["target_by_modality"]["im"]["data"]["tensor"]
    assert float(ctx.flatten()[0]) == 0.0
    assert float(tgt.flatten()[0]) == 90.0, "the target payload carries the context's data"


def test_pair_masks_mark_which_subjects_carry_which_modality() -> None:
    """A subject whose context is imaging has no entry in the EHR context pack.

    `mask_t1` is how a model knows which rows of a modality's batch are real,
    and a mask that marked everyone would train the imaging encoder on subjects
    who brought no scan.
    """
    batch = collate_longitudinal_pairs(
        [
            _pair("A", "im", "im", 0.0, 30.0),
            _pair("B", "ehr_txt", "im", 0.0, 60.0),
        ]
    )
    assert batch["mask_t1"]["im"].tolist() == [1.0, 0.0]
    assert batch["mask_t1"]["ehr_txt"].tolist() == [0.0, 1.0]
    # Both subjects have an imaging target, so the target mask covers both.
    assert batch["mask_t2"]["im"].tolist() == [1.0, 1.0]
    assert batch["context_by_modality"]["ehr_txt"]["batch_idx"].tolist() == [1]


def test_pair_context_payloads_stay_with_their_own_subject() -> None:
    batch = collate_longitudinal_pairs(
        [_pair("A", "im", "im", 1.0, 10.0), _pair("B", "im", "im", 2.0, 20.0)]
    )
    pack = batch["context_by_modality"]["im"]
    assert pack["batch_idx"].tolist() == [0, 1]
    values = pack["data"]["tensor"].flatten(1)[:, 0].tolist()
    assert values == [1.0, 2.0], f"context payloads were reordered across subjects: {values}"
