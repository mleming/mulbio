"""
src/mulbio/data/genomic_views.py

Aligned 50 kb Window Set-Pooling multi-view compiler for `GenomicJEPA`.

For each subject, selects `num_windows` (`W`) physical 50 kb windows along the
genome and compiles two distinct stochastic views (Online Student vs. EMA Teacher)
over the EXACT same `W` physical windows:
  - Student view: Set-BPE merge dropout (`student_p_split`) + stochastic common
    variant demotion into the continuous NTv3 stream (`student_p_ntv3`).
  - Teacher view: Mostly intact haplotype macro-tokens (`teacher_p_split`, `p_ntv3=0`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class GenomicWindowViewConfig:
    """Configuration for aligned 50 kb window multi-view compilation."""

    num_windows: int = 256
    max_tokens_per_window: int = 16
    ntv3_dim: int = 64
    student_p_split: float = 0.25
    student_p_ntv3: float = 0.15
    teacher_p_split: float = 0.05
    teacher_p_ntv3: float = 0.0


_DEFAULT_VIEW_CONFIG = GenomicWindowViewConfig()


class StochasticGenomicViewCompiler:
    """
    Dataset `transform` callable that compiles `static_gen.pt` base variants into
    aligned `[W, M]` Student and Teacher 50 kb window sets inside DataLoader workers.
    """

    def __init__(
        self,
        grammar_pt_path: Path | None,
        cfg: GenomicWindowViewConfig = _DEFAULT_VIEW_CONFIG,
        is_train: bool = True,
    ) -> None:
        self.cfg = cfg
        self.is_train = is_train

        self.rules_by_window: dict[int, list[tuple[int, int, int, int]]] = {}
        self.ntv3_table: torch.Tensor | None = None
        self.has_ntv3: bool = False
        self.vocab_size: int = 4096
        self.k_dim: int = cfg.ntv3_dim

        if grammar_pt_path is not None and grammar_pt_path.is_file():
            g_data = torch.load(grammar_pt_path, map_location="cpu", weights_only=True)
            self.vocab_size = int(g_data.get("vocab_size", 4096))
            self.has_ntv3 = bool(g_data.get("has_ntv3", False))
            self.k_dim = int(g_data.get("ntv3_dim", cfg.ntv3_dim))
            rules_t: torch.Tensor = g_data["merge_rules"]
            for row in rules_t.tolist():
                w_id, ta, tb, t_new, m_pos = (
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    int(row[3]),
                    int(row[4]),
                )
                self.rules_by_window.setdefault(w_id, []).append((ta, tb, t_new, m_pos))
            if isinstance(g_data.get("base_ntv3_deltas"), torch.Tensor):
                self.ntv3_table = g_data["base_ntv3_deltas"]

    def _compile_window_grid(
        self,
        chosen_windows: list[int],
        common_by_win: dict[int, list[tuple[int, int, float]]],
        rare_by_win: dict[int, list[tuple[int, float, torch.Tensor]]],
        p_split: float,
        p_ntv3: float,
    ) -> dict[str, torch.Tensor]:
        """Compile token sets inside each of the `W` chosen 50 kb windows into `[W, M]` tensors."""
        w_max = self.cfg.num_windows
        m_max = self.cfg.max_tokens_per_window
        k_dim = self.k_dim
        zero_ntv3 = torch.zeros((k_dim,), dtype=torch.float32)

        # Only demote common tokens to ID-free NTv3 if real NTv3 deltas are loaded (or rare deltas exist)
        eff_p_ntv3 = p_ntv3 if self.has_ntv3 else 0.0

        tok_ids = torch.zeros((w_max, m_max), dtype=torch.long)
        dosages = torch.zeros((w_max, m_max), dtype=torch.float32)
        ntv3_deltas = torch.zeros((w_max, m_max, k_dim), dtype=torch.float32)
        is_ntv3_only = torch.zeros((w_max, m_max), dtype=torch.bool)
        token_mask = torch.zeros((w_max, m_max), dtype=torch.bool)

        for w_idx, w_id in enumerate(chosen_windows):
            c_items = common_by_win.get(w_id, [])
            r_items = rare_by_win.get(w_id, [])

            active_id_map: dict[int, tuple[int, float]] = (
                {}
            )  # tok_id -> (lin_pos, dosage)
            ntv3_accum: dict[int, torch.Tensor] = {}
            oneoff_list: list[tuple[int, float, torch.Tensor]] = (
                []
            )  # (lin_pos, dosage, ntv3_vec)

            for lin_pos, base_tok, dos in c_items:
                vec = (
                    self.ntv3_table[base_tok].float()
                    if (
                        self.ntv3_table is not None
                        and base_tok < self.ntv3_table.shape[0]
                    )
                    else zero_ntv3
                )
                if eff_p_ntv3 > 0.0 and float(torch.rand(1).item()) < eff_p_ntv3:
                    oneoff_list.append((lin_pos, dos, vec))
                else:
                    active_id_map[base_tok] = (lin_pos, dos)
                    if self.has_ntv3:
                        ntv3_accum[base_tok] = vec

            for r_pos, r_dos, r_vec in r_items:
                oneoff_list.append((r_pos, r_dos, r_vec))

            # Run Set-BPE merges for this 50 kb window with merge-rule dropout `p_split`
            rules = self.rules_by_window.get(w_id)
            if rules and len(active_id_map) >= 2:
                for tok_a, tok_b, new_tok, mid_pos in rules:
                    if tok_a in active_id_map and tok_b in active_id_map:
                        if p_split > 0.0 and float(torch.rand(1).item()) < p_split:
                            continue
                        _, d_a = active_id_map.pop(tok_a)
                        _, d_b = active_id_map.pop(tok_b)
                        active_id_map[new_tok] = (mid_pos, 0.5 * (d_a + d_b))
                        if self.has_ntv3:
                            ntv3_accum[new_tok] = ntv3_accum.get(
                                tok_a, zero_ntv3
                            ) + ntv3_accum.get(tok_b, zero_ntv3)
                            ntv3_accum.pop(tok_a, None)
                            ntv3_accum.pop(tok_b, None)

            # Combine kept macro-tokens and one-off NTv3/rare tokens inside window `w_idx`
            # Prioritize macro-tokens + highest-magnitude NTv3 perturbations if count > M
            window_entries: list[tuple[int, int, float, bool, torch.Tensor]] = [
                (p_val, t_id, d_val, False, ntv3_accum.get(t_id, zero_ntv3))
                for t_id, (p_val, d_val) in active_id_map.items()
            ] + [
                (p_val, 0, d_val, True, vec_v) for (p_val, d_val, vec_v) in oneoff_list
            ]

            if len(window_entries) > m_max:
                if self.is_train:
                    perm = torch.randperm(len(window_entries))[:m_max].tolist()
                    window_entries = [window_entries[i] for i in perm]
                else:
                    window_entries = window_entries[:m_max]

            window_entries.sort(key=lambda x: x[0])

            for m_i, (_, t_id, d_val, oneoff_flag, vec_v) in enumerate(window_entries):
                tok_ids[w_idx, m_i] = t_id
                dosages[w_idx, m_i] = d_val
                ntv3_deltas[w_idx, m_i] = vec_v
                is_ntv3_only[w_idx, m_i] = oneoff_flag
                token_mask[w_idx, m_i] = True

        return {
            "token_ids": tok_ids,
            "dosages": dosages,
            "ntv3_deltas": ntv3_deltas,
            "is_ntv3_only": is_ntv3_only,
            "token_mask": token_mask,
        }

    def compile_subject_payload(self, raw_payload: dict[str, Any]) -> dict[str, Any]:
        """Convert raw `static_gen.pt` dict into aligned Student + Teacher `[W, M]` window views."""
        if "common_window_ids" not in raw_payload:
            return raw_payload

        k_dim = self.k_dim
        zero_ntv3 = torch.zeros((k_dim,), dtype=torch.float32)

        common_by_win: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
        c_wins = raw_payload["common_window_ids"].tolist()
        c_pos = raw_payload["common_positions"].tolist()
        c_toks = raw_payload["common_base_token_ids"].tolist()
        c_dos = raw_payload["common_dosages"].float().tolist()
        for w_id, pos_v, tok_v, dos_v in zip(c_wins, c_pos, c_toks, c_dos, strict=True):
            common_by_win[int(w_id)].append((int(pos_v), int(tok_v), float(dos_v)))

        rare_by_win: dict[int, list[tuple[int, float, torch.Tensor]]] = defaultdict(
            list
        )
        r_wins_t = raw_payload.get("rare_window_ids")
        if isinstance(r_wins_t, torch.Tensor) and r_wins_t.numel() > 0:
            r_wins = r_wins_t.tolist()
            r_pos = raw_payload["rare_positions"].tolist()
            r_dos = raw_payload["rare_dosages"].float().tolist()
            r_ntv3 = raw_payload.get("rare_ntv3_delta")
            has_r_vec = isinstance(r_ntv3, torch.Tensor) and r_ntv3.shape[0] == len(
                r_wins
            )
            if has_r_vec:
                self.has_ntv3 = True
            for idx, (w_id, pos_v, dos_v) in enumerate(
                zip(r_wins, r_pos, r_dos, strict=True)
            ):
                vec = r_ntv3[idx].float() if (has_r_vec and r_ntv3.shape[-1] == k_dim) else zero_ntv3  # type: ignore[union-attr,index]
                rare_by_win[int(w_id)].append((int(pos_v), float(dos_v), vec))

        occupied_windows = sorted(set(common_by_win.keys()) | set(rare_by_win.keys()))
        w_target = self.cfg.num_windows
        n_occ = len(occupied_windows)

        # Select `W` physical 50 kb windows (stratified random jitter per epoch in train, uniform in eval)
        if n_occ >= w_target:
            if self.is_train and n_occ > w_target:
                edges = torch.linspace(0, n_occ, steps=w_target + 1).long()
                widths = (edges[1:] - edges[:-1]).clamp(min=1)
                picks = (
                    edges[:-1] + (torch.rand(w_target) * widths.float()).long()
                ).clamp(max=n_occ - 1)
                chosen_windows = [occupied_windows[i] for i in picks.tolist()]
            else:
                picks = torch.linspace(0, n_occ - 1, steps=w_target).long()
                chosen_windows = [occupied_windows[i] for i in picks.tolist()]
        else:
            chosen_windows = occupied_windows

        n_valid_win = len(chosen_windows)
        window_coords = torch.zeros((w_target,), dtype=torch.long)
        window_valid_mask = torch.zeros((w_target,), dtype=torch.bool)
        for i, w_id in enumerate(chosen_windows):
            window_coords[i] = w_id
            window_valid_mask[i] = True
        if n_valid_win < w_target:
            last_w = chosen_windows[-1] if chosen_windows else 0
            window_coords[n_valid_win:] = (
                torch.arange(1, w_target - n_valid_win + 1, dtype=torch.long) + last_w
            )

        if self.is_train:
            student = self._compile_window_grid(
                chosen_windows,
                common_by_win,
                rare_by_win,
                p_split=self.cfg.student_p_split,
                p_ntv3=self.cfg.student_p_ntv3,
            )
            teacher = self._compile_window_grid(
                chosen_windows,
                common_by_win,
                rare_by_win,
                p_split=self.cfg.teacher_p_split,
                p_ntv3=self.cfg.teacher_p_ntv3,
            )
        else:
            student = self._compile_window_grid(
                chosen_windows, common_by_win, rare_by_win, p_split=0.0, p_ntv3=0.0
            )
            teacher = student

        return {
            "is_static": True,
            "window_coords": window_coords,
            "window_valid_mask": window_valid_mask,
            **{f"student_{k}": v for k, v in student.items()},
            **{f"teacher_{k}": v for k, v in teacher.items()},
        }

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        for ev in sample.get("events", []):
            if ev.get("modality") == "gen" and isinstance(ev.get("payload"), dict):
                ev["payload"] = self.compile_subject_payload(ev["payload"])
        return sample
