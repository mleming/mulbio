"""
mulbio/data/collate.py

Variable-length multimodal longitudinal batching for `LongitudinalSubjectDataset`
and `LongitudinalPairDataset`.

Design:
- Dynamic visits are aligned onto a `[B, T_max]` timeline grid with `visit_mask`,
  `days_from_t0`, `delta_days_matrix` (`t_j - t_i`), and integer `modality_ids`.
- Modality payloads are packed sparsely (`N_mod` active occurrences rather than
  `B * T_max` padded 3D volumes), accompanied by `(batch_idx, time_idx)` indices
  for scatter-routing encoder outputs back onto `[B, T_max, D]`.
- Static subject-level tensors (e.g., `gen` variants) are collated separately
  under `batch["static"][modality]` with `batch_idx` pointers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

MODALITY_TO_ID: dict[str, int] = {
    "pad": 0,
    "im": 1,
    "ehr_txt": 2,
    "ehr_tab": 3,
    "gen": 4,
}
ID_TO_MODALITY: dict[int, str] = {v: k for k, v in MODALITY_TO_ID.items()}


def _collate_tensor_sequence(
    tensors: Sequence[torch.Tensor], pad_value: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Stack equal-shaped tensors directly (e.g., `[1, 128, 128, 128]` MRI volumes),
    or right-pad 1D/2D variable-length token/tabular sequences and return
    `(padded_tensor, valid_length_mask)`.
    """
    first_shape = tensors[0].shape
    if all(t.shape == first_shape for t in tensors):
        return torch.stack(list(tensors), dim=0), None

    # Variable-length 1D sequences (e.g. token IDs `[L_i]`) or 2D sequences (`[L_i, F]`)
    ndims = tensors[0].ndim
    if not all(t.ndim == ndims for t in tensors) or ndims not in (1, 2):
        raise ValueError(
            f"Cannot auto-pad heterogeneous tensor shapes {[tuple(t.shape) for t in tensors]}; "
            "ensure 3D volumes are resampled to a uniform grid or 1D/2D sequences share rank."
        )

    if ndims == 2 and len({t.shape[1] for t in tensors}) != 1:
        raise ValueError(
            f"2D sequence feature dimensions must match across batch, got {[tuple(t.shape) for t in tensors]}."
        )

    lengths = [int(t.shape[0]) for t in tensors]
    max_len = max(lengths)
    batch_n = len(tensors)

    out_shape = (
        (batch_n, max_len)
        if ndims == 1
        else (batch_n, max_len, int(tensors[0].shape[1]))
    )
    padded = tensors[0].new_full(out_shape, fill_value=pad_value)
    seq_mask = torch.zeros((batch_n, max_len), dtype=torch.bool)

    for i, (t, length) in enumerate(zip(tensors, lengths, strict=True)):
        padded[i, :length] = t
        seq_mask[i, :length] = True

    return padded, seq_mask


def collate_payload_list(payloads: Sequence[Any]) -> dict[str, Any]:
    """
    Collate a list of homogeneous modality `.pt` payloads (either `dict[str, Tensor | Any]`
    from `3_tensorize.py` or bare `torch.Tensor` objects).
    """
    if not payloads:
        return {}

    first = payloads[0]
    if isinstance(first, torch.Tensor):
        stacked, seq_mask = _collate_tensor_sequence(payloads)
        out: dict[str, Any] = {"tensor": stacked}
        if seq_mask is not None:
            out["seq_mask"] = seq_mask
        return out

    if isinstance(first, Mapping):
        collated: dict[str, Any] = {}
        # Intersect keys across payloads so optional debug fields don't break batching
        common_keys = [
            k
            for k in first.keys()
            if all(isinstance(p, Mapping) and k in p for p in payloads)
        ]
        for key in common_keys:
            vals = [p[key] for p in payloads]
            if all(isinstance(v, torch.Tensor) for v in vals):
                pad_val = 0.0
                stacked, seq_mask = _collate_tensor_sequence(vals, pad_value=pad_val)
                collated[key] = stacked
                if seq_mask is not None:
                    collated[f"{key}_mask"] = seq_mask
            elif all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals
            ):
                collated[key] = torch.tensor(vals, dtype=torch.float32)
            else:
                collated[key] = vals
        return collated

    return {"items": list(payloads)}


def collate_longitudinal_subjects(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    PyTorch `collate_fn` for `LongitudinalSubjectDataset`.

    Returns a dictionary containing:
      - `subject_ids`: `list[str]` of length `B`
      - `datasets`: `list[str]` of length `B`
      - `t0_isos`: `list[str | None]` of length `B`
      - `visit_mask`: `BoolTensor[B, T_max]` (`True` for valid events, `False` for padding)
      - `lengths`: `LongTensor[B]` (number of dynamic events per subject)
      - `days_from_t0`: `FloatTensor[B, T_max]` (continuous days since subject `t0`)
      - `step_delta_days`: `FloatTensor[B, T_max]` (`t_k - t_{k-1}`, 0 at `k=0` and padded positions)
      - `delta_days_matrix`: `FloatTensor[B, T_max, T_max]` (`[b, i, j] = t_j - t_i` for causal/bidirectional Δt)
      - `pair_mask`: `BoolTensor[B, T_max, T_max]` (`visit_mask[b, i] & visit_mask[b, j]`)
      - `modality_ids`: `LongTensor[B, T_max]` (mapped via `MODALITY_TO_ID`, 0 at padded positions)
      - `modalities`: `dict[mod_name, dict]` where each entry holds:
            * `"batch_idx"`: `LongTensor[N_mod]` (`0 .. B-1`)
            * `"time_idx"`: `LongTensor[N_mod]` (`0 .. T_max-1`)
            * `"days_from_t0"`: `FloatTensor[N_mod]`
            * `"data"`: collated payload dict (e.g. `data["volume"] -> Tensor[N_im, 1, 128, 128, 128]`)
      - `static`: `dict[mod_name, dict]` with `"batch_idx"` and `"data"` for static tensors (e.g. `gen`)
      - `static_covariates`: `list[dict[str, Any]]`
      - `censoring`: `list[dict[str, Any]]`
    """
    if not samples:
        raise ValueError("collate_longitudinal_subjects received an empty batch.")

    batch_size = len(samples)

    # Split each subject's events into static (e.g., germline genomics) vs. dynamic timeline visits
    dynamic_per_subj: list[list[dict[str, Any]]] = []
    static_buckets: dict[str, list[tuple[int, Any]]] = {}

    for b_idx, sample in enumerate(samples):
        dyn_events: list[dict[str, Any]] = []
        for ev in sample.get("events", []):
            if ev.get("is_static", False):
                mod = str(ev["modality"])
                static_buckets.setdefault(mod, []).append((b_idx, ev["payload"]))
            else:
                dyn_events.append(ev)
        dynamic_per_subj.append(dyn_events)

    lengths_list = [len(evs) for evs in dynamic_per_subj]
    t_max = max(1, max(lengths_list))

    visit_mask = torch.zeros((batch_size, t_max), dtype=torch.bool)
    days_grid = torch.zeros((batch_size, t_max), dtype=torch.float32)
    step_delta = torch.zeros((batch_size, t_max), dtype=torch.float32)
    modality_ids = torch.zeros((batch_size, t_max), dtype=torch.long)

    # Sparse modality buckets: mod -> list of (batch_idx, time_idx, day_float, payload)
    mod_buckets: dict[str, list[tuple[int, int, float, Any]]] = {}

    for b_idx, evs in enumerate(dynamic_per_subj):
        prev_day: float | None = None
        for t_idx, ev in enumerate(evs):
            mod = str(ev["modality"])
            raw_day = ev["days_from_t0"]
            day_val = (
                float(raw_day.item())
                if isinstance(raw_day, torch.Tensor)
                else float(raw_day)
            )

            visit_mask[b_idx, t_idx] = True
            days_grid[b_idx, t_idx] = day_val
            step_delta[b_idx, t_idx] = 0.0 if prev_day is None else (day_val - prev_day)
            prev_day = day_val
            modality_ids[b_idx, t_idx] = MODALITY_TO_ID.get(mod, 0)

            mod_buckets.setdefault(mod, []).append(
                (b_idx, t_idx, day_val, ev["payload"])
            )

    # Pairwise Δt matrix: delta_days_matrix[b, i, j] = t_j - t_i (zeroed out on padded slots)
    pair_mask = visit_mask.unsqueeze(2) & visit_mask.unsqueeze(1)
    delta_days_matrix = torch.where(
        pair_mask,
        days_grid.unsqueeze(1) - days_grid.unsqueeze(2),
        torch.zeros((batch_size, t_max, t_max), dtype=torch.float32),
    )

    packed_modalities: dict[str, dict[str, Any]] = {}
    for mod, entries in mod_buckets.items():
        b_indices = torch.tensor([e[0] for e in entries], dtype=torch.long)
        t_indices = torch.tensor([e[1] for e in entries], dtype=torch.long)
        d_vals = torch.tensor([e[2] for e in entries], dtype=torch.float32)
        payloads = [e[3] for e in entries]
        packed_modalities[mod] = {
            "batch_idx": b_indices,
            "time_idx": t_indices,
            "days_from_t0": d_vals,
            "data": collate_payload_list(payloads),
        }

    packed_static: dict[str, dict[str, Any]] = {}
    for mod, st_entries in static_buckets.items():
        b_indices = torch.tensor([e[0] for e in st_entries], dtype=torch.long)
        payloads = [e[1] for e in st_entries]
        packed_static[mod] = {
            "batch_idx": b_indices,
            "data": collate_payload_list(payloads),
        }

    return {
        "datasets": [str(s["dataset"]) for s in samples],
        "subject_ids": [str(s["subject_id"]) for s in samples],
        "t0_isos": [s.get("t0_iso") for s in samples],
        "lengths": torch.tensor(lengths_list, dtype=torch.long),
        "visit_mask": visit_mask,
        "days_from_t0": days_grid,
        "step_delta_days": step_delta,
        "delta_days_matrix": delta_days_matrix,
        "pair_mask": pair_mask,
        "modality_ids": modality_ids,
        "modalities": packed_modalities,
        "static": packed_static,
        "static_covariates": [s.get("static_covariates", {}) for s in samples],
        "censoring": [s.get("censoring", {}) for s in samples],
    }


def scatter_modality_latents(
    encoded_modalities: Mapping[str, torch.Tensor],
    packed_modalities: Mapping[str, Mapping[str, Any]],
    batch_size: int,
    t_max: int,
    latent_dim: int,
) -> torch.Tensor:
    """Scatter sparse `[N_mod, D]` encoder outputs back onto `[B, T_max, D]`."""
    ref = next(iter(encoded_modalities.values()), None)
    grid = (
        ref.new_zeros((batch_size, t_max, latent_dim))
        if ref is not None
        else torch.zeros((batch_size, t_max, latent_dim), dtype=torch.float32)
    )
    for mod, z_mod in encoded_modalities.items():
        if mod not in packed_modalities or z_mod.numel() == 0:
            continue
        b_idx = packed_modalities[mod]["batch_idx"].to(z_mod.device)
        t_idx = packed_modalities[mod]["time_idx"].to(z_mod.device)
        grid = grid.index_put((b_idx, t_idx), z_mod.to(grid.dtype), accumulate=False)
    return grid


def collate_longitudinal_pairs(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate `LongitudinalPairDataset` items into `context_by_modality` / `target_by_modality` packs."""
    if not samples:
        raise ValueError("collate_longitudinal_pairs received an empty batch.")

    batch_size = len(samples)
    ctx_buckets: dict[str, list[tuple[int, Any]]] = {}
    tgt_buckets: dict[str, list[tuple[int, Any]]] = {}
    static_buckets: dict[str, list[tuple[int, Any]]] = {}
    mask_t1: dict[str, torch.Tensor] = {}
    mask_t2: dict[str, torch.Tensor] = {}

    for b_idx, s in enumerate(samples):
        c_mod = str(s["context_modality"])
        t_mod = str(s["target_modality"])

        ctx_buckets.setdefault(c_mod, []).append((b_idx, s["context"]))
        mask_t1.setdefault(c_mod, torch.zeros((batch_size,), dtype=torch.float32))[
            b_idx
        ] = 1.0

        tgt_buckets.setdefault(t_mod, []).append((b_idx, s["target"]))
        mask_t2.setdefault(t_mod, torch.zeros((batch_size,), dtype=torch.float32))[
            b_idx
        ] = 1.0

        for s_mod, s_payload in (s.get("static") or {}).items():
            static_buckets.setdefault(str(s_mod), []).append((b_idx, s_payload))

    def _pack(buckets: dict[str, list[tuple[int, Any]]]) -> dict[str, dict[str, Any]]:
        return {
            mod: {
                "batch_idx": torch.tensor([e[0] for e in entries], dtype=torch.long),
                "data": collate_payload_list([e[1] for e in entries]),
            }
            for mod, entries in buckets.items()
        }

    return {
        "datasets": [str(s["dataset"]) for s in samples],
        "subject_ids": [str(s["subject_id"]) for s in samples],
        "context_modalities": [str(s["context_modality"]) for s in samples],
        "target_modalities": [str(s["target_modality"]) for s in samples],
        "t_context_days": torch.stack([s["t_context_days"] for s in samples]),
        "t_target_days": torch.stack([s["t_target_days"] for s in samples]),
        "delta_days": torch.stack([s["delta_days"] for s in samples]),
        "context_by_modality": _pack(ctx_buckets),
        "target_by_modality": _pack(tgt_buckets),
        "mask_t1": mask_t1,
        "mask_t2": mask_t2,
        "static": _pack(static_buckets),
    }


def collate_visit_views(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate `VisitViewDataset` items into paired `view1_by_modality` / `view2_by_modality` packs."""
    if not samples:
        raise ValueError("collate_visit_views received an empty batch.")

    v1_buckets: dict[str, list[tuple[int, Any]]] = {}
    v2_buckets: dict[str, list[tuple[int, Any]]] = {}

    for b_idx, s in enumerate(samples):
        mod = str(s["modality"])
        v1_buckets.setdefault(mod, []).append((b_idx, s["view1"]))
        v2_buckets.setdefault(mod, []).append((b_idx, s["view2"]))

    def _pack(buckets: dict[str, list[tuple[int, Any]]]) -> dict[str, dict[str, Any]]:
        return {
            mod: {
                "batch_idx": torch.tensor([e[0] for e in entries], dtype=torch.long),
                "data": collate_payload_list([e[1] for e in entries]),
            }
            for mod, entries in buckets.items()
        }

    return {
        "datasets": [str(s["dataset"]) for s in samples],
        "subject_ids": [str(s["subject_id"]) for s in samples],
        "modalities": [str(s["modality"]) for s in samples],
        "visit_days": torch.stack([s["visit_day"] for s in samples]),
        "is_good_view": torch.stack([s["is_good_view"] for s in samples]),
        "view1_by_modality": _pack(v1_buckets),
        "view2_by_modality": _pack(v2_buckets),
    }
