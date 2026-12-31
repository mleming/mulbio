"""Interactive in-shell (`curses`) and `--summary` viewer for MulBio clinical notes (`ehr_txt`).

Supports MulBio clinical and pathology text formats across Tier 2 and Tier 3:
  - Tier-2 `ehr_txt/*.json` (`text`, `note_category`, `charttime_iso`, `note_id`)
  - Tier-3 `ehr_txt/*.pt` (`input_ids`, `attention_mask`, `tokenizer`, `age_prefix`, `days_from_t0`)
  - Plain `.txt` clinical/pathology report files
  - `ehr_txt/` folders or subject directories (`datasets/<cohort>/{2_preprocessed,3_tensor}/<sid>/`)
"""

from __future__ import annotations

import argparse
import curses
import json
import sys
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from mulbio.data.utils import BYTE_TOKENIZER_ID


@dataclass
class ClinicalNoteRecord:
    filename: str
    date_iso: str
    days_from_t0: float | None
    category: str
    age_prefix: str
    tokenizer: str
    token_count: int
    text: str


@dataclass
class ClinicalTextBundle:
    subject_id: str
    source_label: str
    notes: list[ClinicalNoteRecord] = field(default_factory=list)
    censoring: dict[str, Any] = field(default_factory=dict)
    covariates: dict[str, Any] = field(default_factory=dict)


def _find_upward_timeline(start: Path) -> tuple[str, dict[str, Any], dict[str, Any], str | None]:
    cur = start if start.is_dir() else start.parent
    for _ in range(4):
        tl = cur / "subject_timeline.json"
        if tl.is_file():
            try:
                raw = json.loads(tl.read_text(encoding="utf-8"))
                return (
                    str(raw.get("subject_id") or cur.name),
                    dict(raw.get("censoring") or {}),
                    dict(raw.get("static_covariates") or {}),
                    str(raw["t0_iso"]) if raw.get("t0_iso") else None,
                )
            except Exception:
                return cur.name, {}, {}, None
        if cur.parent == cur:
            break
        cur = cur.parent
    fallback_sid = start.parent.name if start.name == "ehr_txt" else start.stem
    return fallback_sid, {}, {}, None


def _decode_pt_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    tokenizer_id: str,
    tokenizer_cache: dict[str, Any],
) -> tuple[str, int]:
    ids_1d = torch.as_tensor(input_ids).long().flatten()
    if attention_mask is not None:
        mask_1d = torch.as_tensor(attention_mask).flatten() > 0
        if mask_1d.shape == ids_1d.shape:
            ids_1d = ids_1d[mask_1d]
    tok_list = ids_1d.tolist()
    n_tok = len(tok_list)

    if tokenizer_id == BYTE_TOKENIZER_ID or tokenizer_id.startswith("utf8-byte"):
        raw_bytes = bytes(
            t - 4 for t in tok_list if 4 <= t <= 259
        )
        return raw_bytes.decode("utf-8", errors="replace"), n_tok

    if tokenizer_id:
        tok_obj = tokenizer_cache.get(tokenizer_id)
        if tok_obj is None and tokenizer_id not in tokenizer_cache:
            try:
                from transformers import AutoTokenizer  # type: ignore[import-not-found]

                tok_obj = AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
            except Exception:
                tok_obj = False
            tokenizer_cache[tokenizer_id] = tok_obj
        if tok_obj:
            try:
                return str(tok_obj.decode(tok_list, skip_special_tokens=True)), n_tok
            except Exception:
                pass

    preview = " ".join(str(t) for t in tok_list[:160])
    suffix = " ..." if n_tok > 160 else ""
    return (
        f"[Tokenized Tier-3 payload ({n_tok} tokens, tokenizer={tokenizer_id!r}). "
        f"Cached HF vocabulary not present locally to detokenize; inspect Tier-2 ehr_txt/*.json "
        f"for raw prose.]\n\nToken IDs:\n{preview}{suffix}",
        n_tok,
    )


def _load_single_note(
    path: Path, t0_iso: str | None, tokenizer_cache: dict[str, Any]
) -> ClinicalNoteRecord:
    low = path.name.lower()
    if low.endswith(".json"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or ("text" not in raw and "note_category" not in raw):
            raise ValueError(f"{path} is not a MulBio `ehr_txt` note JSON")
        text = str(raw.get("text") or "").strip()
        acq = str(raw.get("charttime_iso") or raw.get("acq_date_iso") or "")
        cat = str(raw.get("note_category") or "clinical").lower()
        days_v: float | None = None
        if "days_from_t0" in raw and raw["days_from_t0"] is not None:
            days_v = float(raw["days_from_t0"])
        elif acq and (t0_iso or raw.get("t0_iso")):
            try:
                from mulbio.data.utils import compute_days_from_t0

                days_v = compute_days_from_t0(acq, str(t0_iso or raw["t0_iso"]))
            except Exception:
                days_v = None
        return ClinicalNoteRecord(
            filename=path.name,
            date_iso=acq[:16] if acq else path.stem[:10],
            days_from_t0=days_v,
            category=cat,
            age_prefix=str(raw.get("age_prefix") or ""),
            tokenizer="raw-json",
            token_count=len(text.split()),
            text=text,
        )

    if low.endswith((".pt", ".pth")):
        pay = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(pay, dict) or "input_ids" not in pay:
            raise ValueError(f"{path} does not contain an `ehr_txt` `input_ids` tensor dict")
        tok_id = str(pay.get("tokenizer") or BYTE_TOKENIZER_ID)
        decoded, n_tok = _decode_pt_tokens(
            pay["input_ids"], pay.get("attention_mask"), tok_id, tokenizer_cache
        )
        days_raw = pay.get("days_from_t0")
        days_v = float(torch.as_tensor(days_raw).item()) if days_raw is not None else None
        return ClinicalNoteRecord(
            filename=path.name,
            date_iso=str(pay.get("acq_date_iso") or "")[:16],
            days_from_t0=days_v,
            category=str(pay.get("note_category") or "note"),
            age_prefix=str(pay.get("age_prefix") or ""),
            tokenizer=tok_id,
            token_count=n_tok,
            text=decoded,
        )

    if low.endswith(".txt"):
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return ClinicalNoteRecord(
            filename=path.name,
            date_iso="",
            days_from_t0=None,
            category="text",
            age_prefix="",
            tokenizer="plain-text",
            token_count=len(text.split()),
            text=text,
        )

    raise ValueError(f"Unsupported `ehr_txt` file format: {path}")


def load_text_bundle(target_str: str) -> ClinicalTextBundle:
    target = Path(target_str).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Clinical text target not found: {target}")

    sid, censoring, covariates, t0_iso = _find_upward_timeline(target)
    tok_cache: dict[str, Any] = {}

    if target.is_file():
        rec = _load_single_note(target, t0_iso, tok_cache)
        return ClinicalTextBundle(
            subject_id=sid,
            source_label=f"Single Note ({target.name})",
            notes=[rec],
            censoring=censoring,
            covariates=covariates,
        )

    txt_dir = (target / "ehr_txt") if (target / "ehr_txt").is_dir() else target
    files = sorted(
        p
        for p in txt_dir.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.name != "subject_timeline.json"
        and p.suffix.lower() in {".json", ".pt", ".pth", ".txt"}
    )
    notes: list[ClinicalNoteRecord] = []
    for fp in files:
        try:
            notes.append(_load_single_note(fp, t0_iso, tok_cache))
        except Exception:
            continue

    if not notes:
        raise FileNotFoundError(f"No `ehr_txt` notes (.json, .pt, .txt) found under {target}")

    notes.sort(
        key=lambda n: (
            n.days_from_t0 if n.days_from_t0 is not None else float("inf"),
            n.date_iso,
            n.filename,
        )
    )
    tier_kind = "Tier-3 Tokenized PT" if all(n.filename.endswith(".pt") for n in notes) else "Tier-2 JSON/Text"
    return ClinicalTextBundle(
        subject_id=sid,
        source_label=f"{tier_kind} ({len(notes)} note(s))",
        notes=notes,
        censoring=censoring,
        covariates=covariates,
    )


def format_text_summary(bundle: ClinicalTextBundle, max_notes: int = 10, preview_chars: int = 600) -> str:
    lines = [
        "=" * 88,
        f"Subject : {bundle.subject_id}  |  Source: {bundle.source_label}",
    ]
    if bundle.covariates:
        cov_s = ", ".join(f"{k}={v}" for k, v in bundle.covariates.items() if v is not None)
        if cov_s:
            lines.append(f"Static  : {cov_s}")
    if bundle.censoring:
        cen_s = ", ".join(f"{k}={v}" for k, v in bundle.censoring.items() if v is not None)
        if cen_s:
            lines.append(f"Survival: {cen_s}")

    for idx, n in enumerate(bundle.notes[:max_notes], start=1):
        d_tag = f"d{n.days_from_t0:+.1f}" if n.days_from_t0 is not None else "d?"
        unit = "words" if n.tokenizer in ("raw-json", "plain-text") else f"tok ({n.tokenizer})"
        lines.append("-" * 88)
        lines.append(
            f"[{idx}/{len(bundle.notes)}] {n.category.upper()} | {n.date_iso or 'no-date'} ({d_tag}) | "
            f"{n.token_count:,} {unit} | {n.filename}"
        )
        snippet = " ".join(n.text.split())
        if len(snippet) > preview_chars:
            snippet = snippet[:preview_chars].rstrip() + " ..."
        for wrapped in textwrap.wrap(snippet, width=86) or ["(empty note)"]:
            lines.append(f"  {wrapped}")
    if len(bundle.notes) > max_notes:
        lines.append(f"\n  ... ({len(bundle.notes) - max_notes} more note(s); open TUI to read all)")
    lines.append("=" * 88)
    return "\n".join(lines)


def _safe_addstr(stdscr: Any, y: int, x: int, text: str, max_w: int, attr: int = 0) -> None:
    h, w = stdscr.getmaxyx()
    if y < 0 or y >= h or x >= w or max_w <= 0:
        return
    clipped = text[: max(0, min(max_w, w - x - 1))]
    if clipped:
        try:
            stdscr.addstr(y, x, clipped, attr)
        except curses.error:
            pass


def _prompt_line(stdscr: Any, prompt: str) -> str:
    h, w = stdscr.getmaxyx()
    curses.echo()
    try:
        curses.curs_set(1)
    except curses.error:
        pass
    stdscr.move(h - 1, 0)
    stdscr.clrtoeol()
    _safe_addstr(stdscr, h - 1, 0, prompt[: w - 2], w - 1, curses.A_BOLD)
    stdscr.refresh()
    try:
        raw = stdscr.getstr(h - 1, min(len(prompt) + 1, w - 2), 64)
        return raw.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""
    finally:
        curses.noecho()
        try:
            curses.curs_set(0)
        except curses.error:
            pass


def _wrap_note_lines(text: str, width: int) -> list[str]:
    w = max(20, width)
    out: list[str] = []
    for para in text.splitlines():
        s = para.rstrip()
        if not s:
            out.append("")
        else:
            out.extend(textwrap.wrap(s, width=w, replace_whitespace=False) or [""])
    return out or ["(empty note)"]


def run_text_tui(bundle: ClinicalTextBundle, initial_query: str = "") -> None:
    def _loop(stdscr: Any) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        stdscr.keypad(True)

        has_colors = False
        if curses.has_colors():
            curses.start_color()
            try:
                curses.use_default_colors()
                curses.init_pair(1, curses.COLOR_CYAN, -1)
                curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)
                curses.init_pair(3, curses.COLOR_YELLOW, -1)
                curses.init_pair(4, curses.COLOR_BLACK, curses.COLOR_YELLOW)
                has_colors = True
            except curses.error:
                has_colors = False

        c_hdr = (curses.color_pair(1) | curses.A_BOLD) if has_colors else curses.A_BOLD
        c_sel = (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE
        c_yel = curses.color_pair(3) if has_colors else curses.A_BOLD
        c_hit = (curses.color_pair(4) | curses.A_BOLD) if has_colors else curses.A_REVERSE

        note_idx = 0
        scroll_y = 0
        query = initial_query.strip()

        while True:
            filtered = [
                n
                for n in bundle.notes
                if not query
                or query.lower() in n.text.lower()
                or query.lower() in n.category.lower()
                or query.lower() in n.filename.lower()
            ]
            note_idx = max(0, min(note_idx, max(0, len(filtered) - 1)))

            stdscr.erase()
            max_y, max_x = stdscr.getmaxyx()
            w_usable = max(30, max_x - 2)

            hdr1 = (
                f" MulBio Clinical Notes Viewer (ehr_txt) | Subject: {bundle.subject_id} | "
                f"{bundle.source_label} | Matching={len(filtered)}/{len(bundle.notes)}"
            )
            cen_s = ", ".join(f"{k}={v}" for k, v in bundle.censoring.items() if v is not None)
            hdr2 = " " + " | ".join(
                p
                for p in (
                    f"Survival: {cen_s}" if cen_s else "",
                    f"Search={query!r}" if query else "Search=none ('/' to search text)",
                )
                if p
            )
            _safe_addstr(stdscr, 0, 0, hdr1.ljust(w_usable), w_usable, c_hdr)
            _safe_addstr(stdscr, 1, 0, hdr2.ljust(w_usable), w_usable, c_yel)

            body_top = 3
            body_h = max(3, max_y - body_top - 2)

            if not filtered:
                _safe_addstr(
                    stdscr,
                    body_top + 1,
                    2,
                    "No notes match search query. Press 'c' to clear filter.",
                    w_usable,
                )
                wrapped: list[str] = []
            else:
                left_w = min(36, max(24, w_usable // 3)) if len(bundle.notes) > 1 else 0
                right_x = (left_w + 2) if left_w > 0 else 1
                right_w = max(20, w_usable - right_x)

                if left_w > 0:
                    _safe_addstr(stdscr, body_top, 1, "Timeline Notes", left_w, c_hdr)
                    list_rows = max(1, body_h - 1)
                    l_start = max(
                        0, min(note_idx - list_rows // 2, max(0, len(filtered) - list_rows))
                    )
                    for off in range(min(list_rows, len(filtered) - l_start)):
                        ni = l_start + off
                        item = filtered[ni]
                        d_s = f"d{item.days_from_t0:+.0f}" if item.days_from_t0 is not None else "d?"
                        lbl = f"{'>' if ni == note_idx else ' '} {item.date_iso[:10]:<10} {d_s:>6} {item.category[:12]}"
                        attr = c_sel if ni == note_idx else curses.A_NORMAL
                        _safe_addstr(stdscr, body_top + 1 + off, 1, lbl.ljust(left_w), left_w, attr)

                cur = filtered[note_idx]
                d_full = f"d{cur.days_from_t0:+.1f}" if cur.days_from_t0 is not None else "d?"
                meta_hdr = (
                    f"{cur.category.upper()} | {cur.date_iso or 'no-date'} ({d_full}) | "
                    f"{cur.age_prefix.strip() or 'no-age-prefix'} | {cur.tokenizer} ({cur.token_count:,}) | {cur.filename}"
                )
                _safe_addstr(stdscr, body_top, right_x, meta_hdr, right_w, c_hdr)

                wrapped = _wrap_note_lines(cur.text, right_w - 1)
                text_rows = max(1, body_h - 1)
                scroll_y = max(0, min(scroll_y, max(0, len(wrapped) - text_rows)))
                q_low = query.lower()

                for r_i in range(min(text_rows, len(wrapped) - scroll_y)):
                    ln = wrapped[scroll_y + r_i]
                    y_pos = body_top + 1 + r_i
                    _safe_addstr(stdscr, y_pos, right_x, ln, right_w, curses.A_NORMAL)
                    if q_low and q_low in ln.lower():
                        pos_m = ln.lower().find(q_low)
                        _safe_addstr(
                            stdscr,
                            y_pos,
                            right_x + pos_m,
                            ln[pos_m : pos_m + len(query)],
                            max(1, right_w - pos_m),
                            c_hit,
                        )

            footer = (
                " [Up/Down] Scroll Text  [PgUp/PgDn] Page  [n/p or Left/Right] Next/Prev Note  "
                "[/] Search  [c] Clear  [q] Quit"
            )
            _safe_addstr(stdscr, max_y - 1, 0, footer.ljust(w_usable), w_usable, curses.A_REVERSE)
            stdscr.refresh()

            key = stdscr.getch()
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (curses.KEY_UP, ord("k")):
                scroll_y = max(0, scroll_y - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                scroll_y += 1
            elif key in (curses.KEY_PPAGE, ord("K")):
                scroll_y = max(0, scroll_y - 15)
            elif key in (curses.KEY_NPAGE, ord("J"), ord(" ")):
                scroll_y += 15
            elif key in (ord("n"), ord("N"), curses.KEY_RIGHT, ord("l")):
                if filtered:
                    note_idx = min(len(filtered) - 1, note_idx + 1)
                    scroll_y = 0
            elif key in (ord("p"), ord("P"), curses.KEY_LEFT, ord("h")):
                note_idx = max(0, note_idx - 1)
                scroll_y = 0
            elif key in (ord("c"), ord("C")):
                query = ""
                note_idx = 0
                scroll_y = 0
            elif key in (ord("/"), ord("f"), ord("F")):
                q = _prompt_line(stdscr, "Search notes (keyword, Enter=clear):")
                query = q
                note_idx = 0
                scroll_y = 0
                if query and filtered:
                    # Jump scroll_y to first matching line in the active note
                    for li, wl in enumerate(_wrap_note_lines(filtered[0].text, max(20, w_usable - 40))):
                        if query.lower() in wl.lower():
                            scroll_y = max(0, li - 2)
                            break

    curses.wrapper(_loop)


def build_parser(prog: str = "mulbio-view txt") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="In-shell TUI and summary reader for MulBio clinical & pathology notes (`ehr_txt`).",
    )
    parser.add_argument(
        "target",
        type=str,
        help="Path to ehr_txt/*.json, ehr_txt/*.pt, .txt, ehr_txt/ directory, or subject directory.",
    )
    parser.add_argument(
        "--search",
        type=str,
        default="",
        help="Filter/highlight notes containing this substring.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print formatted note previews to stdout and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None, prog: str = "mulbio-view txt") -> int:
    args = build_parser(prog=prog).parse_args(list(argv) if argv is not None else None)
    bundle = load_text_bundle(args.target)
    if args.search and (args.summary or not (sys.stdin.isatty() and sys.stdout.isatty())):
        q = args.search.strip().lower()
        bundle = ClinicalTextBundle(
            subject_id=bundle.subject_id,
            source_label=bundle.source_label,
            notes=[
                n
                for n in bundle.notes
                if q in n.text.lower() or q in n.category.lower() or q in n.filename.lower()
            ],
            censoring=bundle.censoring,
            covariates=bundle.covariates,
        )
    if args.summary or not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(format_text_summary(bundle))
    else:
        run_text_tui(bundle, initial_query=args.search)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
