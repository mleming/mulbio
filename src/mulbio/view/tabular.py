"""Interactive in-shell (`curses`) and `--summary` viewer for MulBio structured EHR (`ehr_tab`)."""

from __future__ import annotations

import argparse
import csv
import curses
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class TabularSubjectBundle:
    title: str
    source_label: str
    feature_names: list[str]
    values: np.ndarray
    obs_mask: np.ndarray
    visit_labels: list[str]
    static_items: list[tuple[str, str]] = field(default_factory=list)
    censoring: dict[str, Any] = field(default_factory=dict)
    covariates: dict[str, Any] = field(default_factory=dict)


def _find_upward_file(start: Path, candidates: Sequence[str], max_up: int = 4) -> Path | None:
    cur = start if start.is_dir() else start.parent
    for _ in range(max_up):
        for name in candidates:
            p = cur / name
            if p.is_file():
                return p
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _load_companion_timeline(target: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    tl_p = _find_upward_file(target, ("subject_timeline.json",), max_up=3)
    if tl_p is None:
        sid = target.parent.parent.name if target.parent.name == "ehr_tab" else target.stem
        return sid, {}, {}
    try:
        raw = json.loads(tl_p.read_text(encoding="utf-8"))
    except Exception:
        return tl_p.parent.name, {}, {}
    sid = str(raw.get("subject_id") or tl_p.parent.name)
    return sid, dict(raw.get("censoring") or {}), dict(raw.get("static_covariates") or {})


def _resolve_feature_names(
    target: Path, n_features: int, embedded: Sequence[str] | None = None
) -> list[str]:
    if embedded and len(embedded) == n_features:
        return [str(x) for x in embedded]

    feat_json = _find_upward_file(
        target,
        ("ehr_tab_features.json", "ehr_tab_schema.json", "ehr_tab_feature_spec.json"),
        max_up=4,
    )
    if feat_json is not None:
        try:
            obj = json.loads(feat_json.read_text(encoding="utf-8"))
            for key in ("feature_names", "dynamic_features", "columns", "features"):
                cand = obj.get(key)
                if isinstance(cand, list) and len(cand) == n_features:
                    return [
                        str(x["name"] if isinstance(x, dict) and "name" in x else x)
                        for x in cand
                    ]
        except Exception:
            pass

    stats_pt = _find_upward_file(
        target, ("ehr_tab_train_stats.pt", "ehr_tab_scaler.pt"), max_up=4
    )
    if stats_pt is not None:
        try:
            st = torch.load(stats_pt, map_location="cpu", weights_only=False)
            if isinstance(st, dict):
                cand = st.get("feature_names") or st.get("dynamic_features")
                if isinstance(cand, (list, tuple)) and len(cand) == n_features:
                    return [str(x) for x in cand]
        except Exception:
            pass

    return [f"feature_{i:03d}" for i in range(n_features)]


def _load_static_sibling(ehr_dir: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    st_npz = ehr_dir / "static.npz"
    st_pt = ehr_dir / "static.pt"
    schema_p = _find_upward_file(ehr_dir, ("ehr_tab_schema.json",), max_up=3)
    static_names: list[str] = []
    if schema_p is not None:
        try:
            static_names = [
                str(x["name"] if isinstance(x, dict) and "name" in x else x)
                for x in (
                    json.loads(schema_p.read_text(encoding="utf-8")).get("static_features") or []
                )
            ]
        except Exception:
            static_names = []

    if st_npz.is_file():
        with np.load(st_npz, allow_pickle=False) as data:
            vals = np.asarray(data["values"], dtype=np.float64).reshape(-1)
            mask = (
                np.asarray(data["obs_mask"]).reshape(-1) > 0
                if "obs_mask" in data.files
                else np.isfinite(vals)
            )
            names = (
                static_names
                if len(static_names) == len(vals)
                else [f"static_{i:02d}" for i in range(len(vals))]
            )
            for n, v, m in zip(names, vals, mask, strict=True):
                if m:
                    items.append((n, f"{v:.4g}"))
    elif st_pt.is_file():
        pay = torch.load(st_pt, map_location="cpu", weights_only=False)
        if isinstance(pay, dict) and "values" in pay:
            vals = torch.as_tensor(pay["values"]).double().flatten().numpy()
            mask = (
                torch.as_tensor(pay["obs_mask"]).flatten().numpy() > 0
                if "obs_mask" in pay
                else np.isfinite(vals)
            )
            names = (
                list(pay.get("feature_names") or [])
                if len(pay.get("feature_names") or []) == len(vals)
                else (
                    static_names
                    if len(static_names) == len(vals)
                    else [f"static_{i:02d}" for i in range(len(vals))]
                )
            )
            for n, v, m in zip(names, vals, mask, strict=True):
                if m:
                    items.append((str(n), f"{v:.4g}"))
    return items


def _load_mimic_item_labels(target: Path) -> dict[str, str]:
    """Auto-discover `lab:<id>` / `icu:<id>` human-readable names from `ehr_tab_vocab.json` or `1_raw/d_labitems.csv.gz`."""
    import gzip

    labels: dict[str, str] = {}
    vocab_p = _find_upward_file(target, ("ehr_tab_vocab.json", "feature_labels.json"), max_up=4)
    if vocab_p is not None:
        try:
            obj = json.loads(vocab_p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, str) and v.strip():
                        labels[str(k)] = v.strip()
                    elif isinstance(v, dict) and v.get("label"):
                        labels[str(k)] = str(v["label"]).strip()
        except Exception:
            pass

    cur = target if target.is_dir() else target.parent
    raw_dir: Path | None = None
    for _ in range(5):
        cand = cur / "1_raw"
        if cand.is_dir():
            raw_dir = cand
            break
        if cur.parent == cur:
            break
        cur = cur.parent

    if raw_dir is not None:
        for prefix, patterns in (
            ("lab", ("d_labitems.csv.gz", "d_labitems.csv")),
            ("icu", ("d_items.csv.gz", "d_items.csv")),
        ):
            found_tbl: Path | None = None
            for pat in patterns:
                hits = list(raw_dir.rglob(pat))
                if hits:
                    found_tbl = hits[0]
                    break
            if found_tbl is None:
                continue
            opener = gzip.open if found_tbl.name.endswith(".gz") else open
            try:
                with opener(found_tbl, "rt", encoding="utf-8", errors="replace", newline="") as fh:  # type: ignore[operator]
                    for row in csv.DictReader(fh):
                        iid = (row.get("itemid") or "").strip()
                        lbl = (row.get("label") or "").strip()
                        if iid and lbl:
                            labels.setdefault(f"{prefix}:{iid}", lbl)
            except Exception:
                continue
    return labels


def load_tabular_bundle(target_str: str) -> TabularSubjectBundle:
    path = Path(target_str).expanduser().resolve()
    if path.is_dir():
        cands = [
            path / "ehr_tab" / "visits.npz",
            path / "visits.npz",
            path / "ehr_tab" / "visits.pt",
            path / "visits.pt",
        ]
        found = next((p for p in cands if p.is_file()), None)
        if found is None:
            ehr_sub = (path / "ehr_tab") if (path / "ehr_tab").is_dir() else path
            pts = sorted(p for p in ehr_sub.glob("*.pt") if p.name != "static.pt")
            csvs = sorted(ehr_sub.glob("*.csv"))
            found = (pts[0] if pts else None) or (csvs[0] if csvs else None)
        if found is None:
            raise FileNotFoundError(f"No `ehr_tab` tabular files found under {path}")
        path = found

    if not path.is_file():
        raise FileNotFoundError(f"Tabular file not found: {path}")

    sid, censoring, covariates = _load_companion_timeline(path)
    low = path.name.lower()

    if low.endswith(".npz"):
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if "values" not in keys:
                raise ValueError(f"{path} is not a MulBio tabular `.npz` (keys={sorted(keys)})")
            raw_vals = np.asarray(data["values"], dtype=np.float64)
            if raw_vals.ndim == 1:
                raw_vals = raw_vals[None, :]
            mask = (
                np.asarray(data["obs_mask"]) > 0
                if "obs_mask" in keys
                else np.isfinite(raw_vals)
            )
            if mask.ndim == 1:
                mask = mask[None, :]
            dates = [str(x) for x in data["dates_iso"].tolist()] if "dates_iso" in keys else []
            days = (
                np.asarray(data["days_from_t0"], dtype=np.float64).reshape(-1).tolist()
                if "days_from_t0" in keys
                else (
                    (
                        np.asarray(data["timestamps_hours"], dtype=np.float64).reshape(-1) / 24.0
                    ).tolist()
                    if "timestamps_hours" in keys
                    else []
                )
            )
            emb_names = (
                [str(x) for x in data["feature_names"].tolist()]
                if "feature_names" in keys
                else None
            )

        t_len, n_feat = raw_vals.shape
        feat_names = _resolve_feature_names(path, n_feat, emb_names)
        visit_labels: list[str] = []
        for idx in range(t_len):
            d_iso = dates[idx] if idx < len(dates) else ""
            d_off = f"d{days[idx]:+.1f}" if idx < len(days) else f"visit#{idx}"
            visit_labels.append(f"{d_iso} ({d_off})".strip() if d_iso else d_off)

        return TabularSubjectBundle(
            title=sid,
            source_label=f"Tier-2 NPZ ({path.name})",
            feature_names=feat_names,
            values=raw_vals,
            obs_mask=mask.astype(bool),
            visit_labels=visit_labels,
            static_items=_load_static_sibling(path.parent),
            censoring=censoring,
            covariates=covariates,
        )

    if low.endswith((".pt", ".pth")):
        pay = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(pay, dict):
            raise ValueError(f"{path} does not contain a tabular payload dictionary")

        if "values" in pay and (
            "obs_mask" in pay or torch.as_tensor(pay["values"]).ndim == 2
        ):
            vals_t = torch.as_tensor(pay["values"]).double()
            if vals_t.ndim == 1:
                vals_t = vals_t.unsqueeze(0)
            raw_vals = vals_t.numpy()
            mask = (
                (torch.as_tensor(pay["obs_mask"]).numpy() > 0)
                if "obs_mask" in pay
                else np.isfinite(raw_vals)
            )
            if mask.ndim == 1:
                mask = mask[None, :]
            dates = [str(x) for x in (pay.get("acq_dates_iso") or [])]
            days_raw = pay.get("days_from_t0")
            days = (
                torch.as_tensor(days_raw).double().flatten().tolist()
                if days_raw is not None
                else []
            )
            t_len, n_feat = raw_vals.shape
            feat_names = _resolve_feature_names(path, n_feat, pay.get("feature_names"))
            visit_labels = []
            for idx in range(t_len):
                d_iso = dates[idx] if idx < len(dates) else ""
                d_off = f"d{days[idx]:+.1f}" if idx < len(days) else f"bin#{idx}"
                visit_labels.append(f"{d_iso} ({d_off})".strip() if d_iso else d_off)
            return TabularSubjectBundle(
                title=sid,
                source_label=f"Tier-3 PT ({path.name}, z-scored)",
                feature_names=feat_names,
                values=raw_vals,
                obs_mask=mask.astype(bool),
                visit_labels=visit_labels,
                static_items=_load_static_sibling(path.parent),
                censoring=censoring,
                covariates=covariates,
            )

        if "code_ids" in pay and "values" in pay:
            codes = torch.as_tensor(pay["code_ids"]).long().flatten().tolist()
            vals = torch.as_tensor(pay["values"]).double().flatten().tolist()
            ts = (
                torch.as_tensor(pay.get("timestamps", torch.zeros(len(vals))))
                .double()
                .flatten()
                .tolist()
            )
            uniq_codes = sorted(set(c for c in codes if c != 0)) or [0]
            c2i = {c: i for i, c in enumerate(uniq_codes)}
            mat = np.zeros((len(vals), len(uniq_codes)), dtype=np.float64)
            msk = np.zeros_like(mat, dtype=bool)
            v_lbls: list[str] = []
            for row_i, (c, v, t_h) in enumerate(zip(codes, vals, ts, strict=True)):
                v_lbls.append(f"{t_h:.1f}h")
                if c in c2i:
                    mat[row_i, c2i[c]] = v
                    msk[row_i, c2i[c]] = True
            return TabularSubjectBundle(
                title=sid,
                source_label=f"Event Stream PT ({path.name})",
                feature_names=[f"code_{c}" for c in uniq_codes],
                values=mat,
                obs_mask=msk,
                visit_labels=v_lbls,
                censoring=censoring,
                covariates=covariates,
            )
        raise ValueError(f"Unsupported `.pt` keys in {path}: {sorted(pay.keys())[:10]}")

    if low.endswith((".csv", ".tsv")):
        delim = "\t" if low.endswith(".tsv") else ","
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            rows = [r for r in csv.reader(fh, delimiter=delim) if r]
        if len(rows) < 2:
            raise ValueError(f"{path} has fewer than 2 rows")
        hdr = [h.strip() for h in rows[0]]
        hdr_low = [h.lower() for h in hdr]

        # Long/tall clinical event CSV (e.g. MIMIC-IV `charttime_iso,days_from_t0,feature_key,valuenum,valueuom,flag`)
        if "feature_key" in hdr_low and "valuenum" in hdr_low:
            i_key = hdr_low.index("feature_key")
            i_val = hdr_low.index("valuenum")
            i_time = hdr_low.index("charttime_iso") if "charttime_iso" in hdr_low else 0
            i_days = hdr_low.index("days_from_t0") if "days_from_t0" in hdr_low else -1
            i_uom = hdr_low.index("valueuom") if "valueuom" in hdr_low else -1
            i_flag = hdr_low.index("flag") if "flag" in hdr_low else -1

            item_labels = _load_mimic_item_labels(path)
            time_order: list[str] = []
            time_to_idx: dict[str, int] = {}
            time_days: dict[str, str] = {}
            feat_order: list[str] = []
            feat_to_idx: dict[str, int] = {}
            feat_uom: dict[str, str] = {}
            feat_has_abn: set[str] = set()
            cells: list[tuple[int, int, float]] = []

            for r in rows[1:]:
                if len(r) <= max(i_key, i_val):
                    continue
                fkey = r[i_key].strip()
                if not fkey:
                    continue
                t_raw = r[i_time].strip() if i_time < len(r) else ""
                t_lbl = t_raw[:16] if len(t_raw) >= 16 else (t_raw or "t0")
                if t_lbl not in time_to_idx:
                    time_to_idx[t_lbl] = len(time_order)
                    time_order.append(t_lbl)
                    if i_days >= 0 and i_days < len(r) and r[i_days].strip():
                        try:
                            time_days[t_lbl] = f"d{float(r[i_days]):+.2f}"
                        except ValueError:
                            pass
                if fkey not in feat_to_idx:
                    feat_to_idx[fkey] = len(feat_order)
                    feat_order.append(fkey)
                if i_uom >= 0 and i_uom < len(r) and r[i_uom].strip() and fkey not in feat_uom:
                    feat_uom[fkey] = r[i_uom].strip()
                if i_flag >= 0 and i_flag < len(r) and "abn" in r[i_flag].strip().lower():
                    feat_has_abn.add(fkey)
                try:
                    fv = float(r[i_val].strip())
                    if np.isfinite(fv):
                        cells.append((time_to_idx[t_lbl], feat_to_idx[fkey], fv))
                except ValueError:
                    pass

            mat = np.zeros((len(time_order), len(feat_order)), dtype=np.float64)
            msk = np.zeros_like(mat, dtype=bool)
            for ti, fi, fv in cells:
                mat[ti, fi] = fv
                msk[ti, fi] = True

            display_feats: list[str] = []
            for fk in feat_order:
                name = item_labels.get(fk, fk)
                uom = f" [{feat_uom[fk]}]" if fk in feat_uom else ""
                abn = " *" if fk in feat_has_abn else ""
                display_feats.append(f"{name}{uom}{abn}")

            v_lbls = [
                f"{t} ({time_days[t]})" if t in time_days else t for t in time_order
            ]
            return TabularSubjectBundle(
                title=sid,
                source_label=f"Long Event CSV ({path.name})",
                feature_names=display_feats,
                values=mat,
                obs_mask=msk,
                visit_labels=v_lbls,
                censoring=censoring,
                covariates=covariates,
            )

        num_cols = hdr[1:]
        v_lbls = []
        mat_rows: list[list[float]] = []
        msk_rows: list[list[bool]] = []
        for r in rows[1:]:
            v_lbls.append(r[0].strip() if r else "")
            rv: list[float] = []
            rm: list[bool] = []
            for cell in r[1 : len(hdr)]:
                try:
                    fv = float(cell.strip())
                    rv.append(fv if np.isfinite(fv) else 0.0)
                    rm.append(bool(np.isfinite(fv)))
                except ValueError:
                    rv.append(0.0)
                    rm.append(False)
            while len(rv) < len(num_cols):
                rv.append(0.0)
                rm.append(False)
            mat_rows.append(rv)
            msk_rows.append(rm)
        return TabularSubjectBundle(
            title=sid,
            source_label=f"CSV Table ({path.name})",
            feature_names=num_cols,
            values=np.asarray(mat_rows, dtype=np.float64),
            obs_mask=np.asarray(msk_rows, dtype=bool),
            visit_labels=v_lbls,
            censoring=censoring,
            covariates=covariates,
        )

    raise ValueError(f"Unsupported tabular file format: {path}")


def _humanize_visit_labels(labels: Sequence[str], max_width: int = 15) -> list[str]:
    """Format ISO timestamps/dates compactly so column headers never truncate mid-minute."""
    from datetime import datetime
    import re

    iso_re = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::\d{2})?)?")
    parsed: list[tuple[datetime | None, bool, str]] = []
    years: set[int] = set()
    dates_seen: set[tuple[int, int, int]] = set()

    for raw in labels:
        s = raw.strip()
        m = iso_re.match(s)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            has_time = m.group(4) is not None
            hh = int(m.group(4)) if has_time else 0
            mm = int(m.group(5)) if has_time else 0
            try:
                dt = datetime(y, mo, d, hh, mm)
                years.add(y)
                dates_seen.add((y, mo, d))
                parsed.append((dt, has_time, s))
                continue
            except ValueError:
                pass
        parsed.append((None, False, s))

    same_year = len(years) == 1
    out: list[str] = []
    for dt, has_time, raw in parsed:
        if dt is None:
            out.append(raw[:max_width])
        elif has_time:
            if same_year:
                # e.g. "Oct 24, 05:15" (13 chars, fits cleanly in 15)
                out.append(dt.strftime("%b %d, %H:%M"))
            else:
                # e.g. "28-10-24 05:15" (14 chars)
                out.append(dt.strftime("%y-%m-%d %H:%M"))
        else:
            # Date-only: e.g. "Oct 24, 2128" (12 chars)
            out.append(dt.strftime("%b %d, %Y"))
    return out


def _format_cell(val: float, observed: bool) -> str:
    if not observed:
        return "—"
    av = abs(val)
    if av == 0.0:
        return "0"
    if av >= 1000 or av < 0.01:
        return f"{val:.3g}"
    if float(val).is_integer():
        return f"{int(val)}"
    return f"{val:.3f}".rstrip("0").rstrip(".")


def format_tabular_summary(bundle: TabularSubjectBundle, max_features: int = 40) -> str:
    t_len, n_feat = bundle.values.shape
    obs_total = int(bundle.obs_mask.sum())
    density = 100.0 * obs_total / max(1, t_len * n_feat)
    lines = [
        "=" * 84,
        f"Subject : {bundle.title}  |  Source: {bundle.source_label}",
        f"Shape   : {t_len} timepoint(s) x {n_feat} feature(s)  |  Observed: {obs_total:,} ({density:.1f}%)",
    ]
    if bundle.covariates:
        cov_s = ", ".join(f"{k}={v}" for k, v in bundle.covariates.items() if v is not None)
        if cov_s:
            lines.append(f"Static  : {cov_s}")
    if bundle.censoring:
        cen_s = ", ".join(f"{k}={v}" for k, v in bundle.censoring.items() if v is not None)
        if cen_s:
            lines.append(f"Survival: {cen_s}")
    if bundle.static_items:
        st_s = ", ".join(f"{k}={v}" for k, v in bundle.static_items[:10])
        lines.append(f"Baseline: {st_s}")

    lines.append("-" * 84)
    shown_visits = min(t_len, 6)
    col_hdrs = _humanize_visit_labels(bundle.visit_labels[:shown_visits], max_width=14)
    hdr_row = f"{'Feature':<28} {'Obs':>5}  " + "  ".join(f"{h:>14}" for h in col_hdrs)
    lines.append(hdr_row)
    lines.append("-" * len(hdr_row))

    feat_order = sorted(
        range(n_feat), key=lambda fi: (-int(bundle.obs_mask[:, fi].sum()), fi)
    )
    for fi in feat_order[:max_features]:
        fname = bundle.feature_names[fi][:28]
        n_obs = int(bundle.obs_mask[:, fi].sum())
        cells = [
            f"{_format_cell(float(bundle.values[ti, fi]), bool(bundle.obs_mask[ti, fi])):>14}"
            for ti in range(shown_visits)
        ]
        lines.append(f"{fname:<28} {n_obs:>3}/{t_len:<1}  " + "  ".join(cells))
    if n_feat > max_features:
        lines.append(f"  ... ({n_feat - max_features} additional feature(s); open TUI to browse)")
    lines.append("=" * 84)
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


def run_tabular_tui(bundle: TabularSubjectBundle, initial_filter: str = "") -> None:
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
                curses.init_pair(4, curses.COLOR_GREEN, -1)
                has_colors = True
            except curses.error:
                has_colors = False

        c_hdr = (curses.color_pair(1) | curses.A_BOLD) if has_colors else curses.A_BOLD
        c_sel = (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE
        c_yel = curses.color_pair(3) if has_colors else curses.A_BOLD
        c_grn = curses.color_pair(4) if has_colors else curses.A_NORMAL

        t_len, n_feat = bundle.values.shape
        row_cursor = 0
        visit_offset = 0
        observed_only = False
        query = initial_filter.strip().lower()
        status = ""

        while True:
            indices = [
                i
                for i in range(n_feat)
                if (not query or query in bundle.feature_names[i].lower())
                and (not observed_only or bool(bundle.obs_mask[:, i].any()))
            ]
            row_cursor = max(0, min(row_cursor, len(indices) - 1)) if indices else 0

            stdscr.erase()
            max_y, max_x = stdscr.getmaxyx()
            w_usable = max(30, max_x - 2)

            hdr1 = (
                f" MulBio Tabular EHR Viewer | Subject: {bundle.title} | {bundle.source_label} | "
                f"Visits={t_len} | Features={len(indices)}/{n_feat} | Observed={int(bundle.obs_mask.sum()):,}"
            )
            cen_parts = [f"{k}={v}" for k, v in bundle.censoring.items() if v is not None]
            cov_parts = [f"{k}={v}" for k, v in bundle.covariates.items() if v is not None]
            hdr2 = " " + " | ".join(
                p
                for p in (
                    ", ".join(cov_parts),
                    ("Survival: " + ", ".join(cen_parts)) if cen_parts else "",
                    f"Filter={query!r}" if query else "Filter=all ('/' to search)",
                    "Observed-only=ON" if observed_only else "Observed-only=OFF ('o' toggle)",
                )
                if p
            )
            _safe_addstr(stdscr, 0, 0, hdr1.ljust(w_usable), w_usable, c_hdr)
            _safe_addstr(stdscr, 1, 0, hdr2.ljust(w_usable), w_usable, c_yel)

            feat_col_w, obs_col_w, cell_w = 28, 7, 15
            avail_cols = max(1, (w_usable - feat_col_w - obs_col_w - 4) // (cell_w + 1))
            visit_offset = max(0, min(visit_offset, max(0, t_len - avail_cols)))
            v_slice = range(visit_offset, min(t_len, visit_offset + avail_cols))

            nice_lbls = _humanize_visit_labels(bundle.visit_labels, max_width=cell_w)
            col_hdr = f" {'Feature':<{feat_col_w}} {'Obs':>{obs_col_w}} " + " ".join(
                f"{nice_lbls[vi]:>{cell_w}}" for vi in v_slice
            )
            _safe_addstr(stdscr, 3, 0, col_hdr.ljust(w_usable), w_usable, c_hdr)

            table_top = 4
            list_rows = max(1, max_y - table_top - 4)
            start_r = max(0, min(row_cursor - list_rows // 2, max(0, len(indices) - list_rows)))

            if not indices:
                _safe_addstr(
                    stdscr,
                    table_top + 1,
                    2,
                    "No features match current filter ('c' clears filter, 'o' toggles unobserved).",
                    w_usable,
                )
            else:
                for off in range(min(list_rows, len(indices) - start_r)):
                    pos_i = start_r + off
                    fi = indices[pos_i]
                    n_obs = int(bundle.obs_mask[:, fi].sum())
                    cells = [
                        f"{_format_cell(float(bundle.values[vi, fi]), bool(bundle.obs_mask[vi, fi])):>{cell_w}}"
                        for vi in v_slice
                    ]
                    line = (
                        f" {bundle.feature_names[fi][:feat_col_w]:<{feat_col_w}} "
                        f"{f'{n_obs}/{t_len}':>{obs_col_w}} "
                        + " ".join(cells)
                    )
                    attr = c_sel if pos_i == row_cursor else (c_grn if n_obs > 0 else curses.A_DIM)
                    _safe_addstr(stdscr, table_top + off, 0, line.ljust(w_usable), w_usable, attr)

                sel_fi = indices[row_cursor]
                obs_vals = bundle.values[bundle.obs_mask[:, sel_fi], sel_fi]
                stats_txt = (
                    f" Selected: {bundle.feature_names[sel_fi]} | n={obs_vals.size}/{t_len} | "
                    f"min={obs_vals.min():.4g} | mean={obs_vals.mean():.4g} | max={obs_vals.max():.4g}"
                    if obs_vals.size > 0
                    else f" Selected: {bundle.feature_names[sel_fi]} | unobserved (0/{t_len})"
                )
                _safe_addstr(stdscr, max_y - 3, 0, stats_txt, w_usable, c_hdr)

            if status:
                _safe_addstr(stdscr, max_y - 2, 1, f"Status: {status}", w_usable, c_yel)
            footer = " [Up/Down] Feature  [Left/Right] Visits  [/] Filter  [c] Clear  [o] Observed-Only  [q] Quit"
            _safe_addstr(stdscr, max_y - 1, 0, footer.ljust(w_usable), w_usable, curses.A_REVERSE)
            stdscr.refresh()

            key = stdscr.getch()
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (curses.KEY_UP, ord("k")):
                row_cursor = max(0, row_cursor - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                row_cursor = min(max(0, len(indices) - 1), row_cursor + 1)
            elif key in (curses.KEY_PPAGE, ord("K")):
                row_cursor = max(0, row_cursor - 10)
            elif key in (curses.KEY_NPAGE, ord("J")):
                row_cursor = min(max(0, len(indices) - 1), row_cursor + 10)
            elif key in (curses.KEY_LEFT, ord("h")):
                visit_offset = max(0, visit_offset - 1)
            elif key in (curses.KEY_RIGHT, ord("l")):
                visit_offset = min(max(0, t_len - 1), visit_offset + 1)
            elif key in (ord("o"), ord("O")):
                observed_only = not observed_only
                status = f"Observed-only: {'ON' if observed_only else 'OFF'}"
            elif key in (ord("c"), ord("C")):
                query = ""
                status = "Cleared filter."
            elif key in (ord("/"), ord("f"), ord("F")):
                query = _prompt_line(stdscr, "Filter feature (substring, Enter=clear):").lower()
                row_cursor = 0

    curses.wrapper(_loop)


def build_parser(prog: str = "mulbio-view tab") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="In-shell TUI and summary inspector for MulBio Tier-2/Tier-3 tabular EHR (`ehr_tab`).",
    )
    parser.add_argument("target", type=str, help="Path to visits.npz, visits.pt, .csv, or subject dir.")
    parser.add_argument("--filter", type=str, default="", help="Substring filter on feature names.")
    parser.add_argument("--summary", action="store_true", help="Print formatted table to stdout and exit.")
    return parser


def main(argv: Sequence[str] | None = None, prog: str = "mulbio-view tab") -> int:
    args = build_parser(prog=prog).parse_args(list(argv) if argv is not None else None)
    bundle = load_tabular_bundle(args.target)
    if args.filter and (args.summary or not (sys.stdin.isatty() and sys.stdout.isatty())):
        q = args.filter.strip().lower()
        keep = [i for i, n in enumerate(bundle.feature_names) if q in n.lower()]
        bundle = TabularSubjectBundle(
            title=bundle.title,
            source_label=bundle.source_label,
            feature_names=[bundle.feature_names[i] for i in keep],
            values=bundle.values[:, keep],
            obs_mask=bundle.obs_mask[:, keep],
            visit_labels=bundle.visit_labels,
            static_items=bundle.static_items,
            censoring=bundle.censoring,
            covariates=bundle.covariates,
        )
    if args.summary or not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(format_tabular_summary(bundle))
    else:
        run_tabular_tui(bundle, initial_filter=args.filter)
    return 0
