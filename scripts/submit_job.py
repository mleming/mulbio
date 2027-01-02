#!/usr/bin/env python3
"""
mulbio-submit (also invocable via scripts/submit_job.py)

Single-file interactive arrow-key terminal launcher & live status tracker for
detached (`nohup`-style) MulBio data preprocessing, tensorization, JEPA
pretraining, fusion/predictor training, CVAE decoder training, end-to-end smoke
testing, and MLflow-to-GitHub-Pages syncing.

Features:
  - Reconciles `logs/jobs_history.jsonl` against active OS process groups (`PGID`)
    with aggregated CPU% & RSS RAM across child `python3`/`pigz` processes.
  - Inline `[RUNNING]` indicators on the main menu + duplicate-job warnings +
    interactive log tailing & clean PGID stop (`kill -- -<PGID>`).
  - Auto-discovers datasets under `datasets/*/` (fallback `data/*/`) and configs under `configs/*.json`.
  - Dataset wizard with subject-limit presets (`0`, `5`, `50`, `200`, `2000`, custom)
    and resume vs. `--overwrite` prompt.
"""
from __future__ import annotations

import argparse
import ast
import curses
import getpass
import json
import netrc
import os
import re
import shlex
import signal
import socket
import stat
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast


def _extract_help_options(script_path: Path) -> list[str]:
    """Return formatted option lines from `<script> --help` (excluding `-h/--help`)."""
    import subprocess as _sp

    if not script_path.is_file():
        return []
    try:
        proc = _sp.run(
            [sys.executable, str(script_path), "--help"],
            capture_output=True,
            text=True,
            timeout=8,
        )
    except Exception:
        return []
    out = proc.stdout or ""
    if not out:
        return []

    lines = out.splitlines()
    in_opts = False
    opt_lines: list[str] = []
    for ln in lines:
        low = ln.strip().lower()
        if low in ("options:", "optional arguments:"):
            in_opts = True
            continue
        if not in_opts:
            continue
        if ln and not ln[0].isspace() and ln.rstrip().endswith(":"):
            break
        if re.match(r"^\s*-h,\s*--help\b", ln):
            continue
        if ln.strip():
            opt_lines.append(ln)
    return opt_lines


def _resolve_stage_scripts(scope: dict, stage: str) -> list[Path]:
    """Best-effort discovery of dataset stage scripts from the caller's local scope."""
    targets = ("1_download.py",) if stage == "download" else ("2_preprocess.py", "3_tensorize.py")
    found: list[Path] = []

    for val in scope.values():
        if isinstance(val, (Path, str)):
            p = Path(val)
            if p.name in targets and p.is_file() and p not in found:
                found.append(p)
    if found:
        return found

    ds_dir: Path | None = None
    for key in ("dataset_dir", "cohort_dir", "ds_dir", "dataset", "cohort", "ds", "ds_name", "selected_dataset"):
        val = scope.get(key)
        if not val:
            continue
        p = Path(str(val))
        if p.is_dir() and any((p / t).is_file() for t in targets):
            ds_dir = p
            break
        cand = Path("datasets") / str(val)
        if cand.is_dir() and any((cand / t).is_file() for t in targets):
            ds_dir = cand
            break

    if ds_dir is not None:
        for t in targets:
            sp = ds_dir / t
            if sp.is_file():
                found.append(sp)
    return found


def _print_cli_flag_hints(scope: dict, stage: str) -> None:
    """Print available CLI flags for the target stage script(s) before prompting the user."""
    scripts = _resolve_stage_scripts(scope, stage)
    for sp in scripts:
        opt_lines = _extract_help_options(sp)
        if not opt_lines:
            continue
        print(f"\nAvailable flags for {sp}:")
        for ln in opt_lines:
            print(ln)


def resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent, Path.cwd().resolve()):
        if (cand / "datasets").is_dir() or (cand / "data").is_dir():
            return cand
    return Path.cwd()


REPO_ROOT = resolve_repo_root()
DATA_DIR = (
    (REPO_ROOT / "datasets")
    if (REPO_ROOT / "datasets").is_dir()
    else (REPO_ROOT / "data")
)
CONFIGS_DIR = REPO_ROOT / "configs"
LOGS_DIR = REPO_ROOT / "logs"
HISTORY_FILE = LOGS_DIR / "jobs_history.jsonl"
CLOUD_LOG_FILE = LOGS_DIR / "mulbio_jobs.jsonl"
WATCH_PROGRESS_SCRIPT = REPO_ROOT / "scripts" / "watch_job_progress.py"
TRAINER_SCRIPT = REPO_ROOT / "src" / "mulbio" / "training" / "trainer.py"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"

VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
EXIT_CODE_RE = re.compile(r"\[EXIT\]\s+code=(-?\d+)")

STAGE_ESTIMATES: dict[str, str] = {
    "_removed_smoke_data": "~50–200 MB disk | ~15–180 sec (reads 3_tensor if present)",
    "jepa_im": "~500 MB–5 GB ckpts | ~15–60 min/epoch (GPU)",
    "jepa_gen": "~500 MB–2 GB ckpts | ~10–40 min/epoch (GPU)",
    "jepa_ehr_tab": "~200 MB–1 GB ckpts | ~5–20 min/epoch (GPU)",
    "jepa_ehr_txt": "~500 MB–2 GB ckpts | ~10–30 min/epoch (GPU)",
    "fusion_predictor": "~200–800 MB ckpt | ~5–25 min (GPU)",
    "cvae_im": "~300 MB–1.5 GB ckpt | ~15–45 min (GPU)",
    "export_bundle": "~500 MB–4 GB unified bundle | ~10–30 sec",
    "mlflow_pages": "~1–5 MB JSON export | ~5–15 sec",
}

DATASET_ESTIMATES: dict[str, str] = {
    "1000_genomes": "raw ~25–150 GB | T2/T3 ~5–20 GB | ~30–120 min",
    "abide": "raw ~4–12 GB | T2/T3 ~5–15 GB | ~15–45 min",
    "cptac": "raw ~10-250 GB (GDC+TCIA) | T2/T3 ~5-40 GB | ~20-90 min",
    "adni": "raw ~50–300 GB | T2/T3 ~20–100 GB | ~45–180 min",
    "eicu": "raw ~2–10 GB | T2/T3 ~1–5 GB | ~10–30 min",
    "hgdp": "raw ~5–390 GB (chr22 to full WGS) | T2/T3 ~2–10 GB | ~15–90 min",
    "hirid": "raw ~7–14 GB (Parquet/CSV) | T2/T3 ~2–8 GB | ~15–45 min",
    "ixi": "raw ~12–27 GB (.tar) | T2/T3 ~4–10 GB | ~10–35 min",
    "mimic_iv": "raw ~10–600 GB (CXR) | T2/T3 ~15–120 GB | ~1–6 hr",
    "oasis": "raw ~15–80 GB | T2/T3 ~10–40 GB | ~20–90 min",
    "openneuro": "raw ~10–60 GB (7-study) | T2/T3 ~8–35 GB | ~20–60 min",
}


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    path: Path
    scripts: tuple[str, ...]
    has_raw: bool
    tier2_subjects: int
    tier3_subjects: int


@dataclass(frozen=True)
class MenuOption:
    label: str
    value: str
    detail: str = ""


@dataclass
class ProcessSnapshot:
    pid: int
    pgid: int
    etime: str
    cpu_pct: float
    rss_mb: float
    cmd: str


@dataclass
class TrackedJobStatus:
    pid: int
    job_slug: str
    target_key: str
    submitted_utc: str
    command: str
    log_path: Path
    is_running: bool
    state_label: str
    etime: str
    cpu_pct: float
    rss_mb: float
    active_cmd: str
    last_log_line: str


def _update_pages_feed(
    pages_path: Path, metrics: dict[str, Any], max_entries: int = 50
) -> None:
    pages_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if pages_path.is_file():
        try:
            loaded = json.loads(pages_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
        except Exception:
            existing = []
    existing.append(metrics)
    tmp_path = pages_path.parent / f".tmp_{pages_path.name}"
    tmp_path.write_text(
        json.dumps(existing[-max_entries:], indent=2) + "\n", encoding="utf-8"
    )
    tmp_path.replace(pages_path)
    print(f"[PAGES] Updated GitHub Pages metrics feed -> {pages_path}")


def _count_subdirs(directory: Path, max_count: int | None = None) -> int:
    count = 0
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if not entry.name.startswith(".") and entry.is_dir(
                    follow_symlinks=False
                ):
                    count += 1
                    if max_count is not None and count >= max_count:
                        break
    except OSError:
        return 0
    return count


def _dir_nonempty(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    try:
        return any(not p.name.startswith(".") for p in directory.iterdir())
    except OSError:
        return False


def discover_datasets() -> list[DatasetInfo]:
    found: list[DatasetInfo] = []
    if not DATA_DIR.is_dir():
        return found

    step_names = ("1_download.py", "2_preprocess.py", "3_tensorize.py")
    for sub in sorted(DATA_DIR.iterdir()):
        if not sub.is_dir() or sub.name.startswith((".", "__", "_")):
            continue
        present_scripts = tuple(s for s in step_names if (sub / s).is_file())
        if not present_scripts and not (sub / "1_raw").is_dir():
            continue

        found.append(
            DatasetInfo(
                name=sub.name,
                path=sub,
                scripts=present_scripts,
                has_raw=_dir_nonempty(sub / "1_raw"),
                tier2_subjects=_count_subdirs(sub / "2_preprocessed"),
                tier3_subjects=_count_subdirs(sub / "3_tensor"),
            )
        )
    return found


KNOWN_JEPA_HEADS: tuple[str, ...] = ("im", "gen", "ehr_tab", "ehr_txt")


CHECKPOINT_SUFFIXES: tuple[str, ...] = (".pt", ".safetensors")


def _ensure_src_path() -> None:
    """Put `src/` on `sys.path`; the stage functions rely on this too."""
    for _p in (REPO_ROOT / "src", REPO_ROOT):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))


def load_checkpoint_any(path: Path) -> Any:
    """See `mulbio.eval.real_data.load_checkpoint_any`."""
    _ensure_src_path()
    from mulbio.eval.real_data import load_checkpoint_any as _impl

    return _impl(path)


def _iter_checkpoints(root: Path):
    for suffix in CHECKPOINT_SUFFIXES:
        yield from sorted(root.rglob(f"*{suffix}"))


def discover_trained_jepa_heads(
    ckpt_root: Path = CHECKPOINTS_DIR,
) -> dict[str, list[Path]]:
    """Scan checkpoints/ for trained JEPA head artifacts (`jepa_<head>.*` or unified bundles)."""
    found: dict[str, list[Path]] = {h: [] for h in KNOWN_JEPA_HEADS}
    seen: dict[str, set[Path]] = {h: set() for h in KNOWN_JEPA_HEADS}
    if not ckpt_root.is_dir():
        return {}

    def _add(head: str, p: Path) -> None:
        if head in found and p not in seen[head]:
            seen[head].add(p)
            found[head].append(p)

    for pt_path in _iter_checkpoints(ckpt_root):
        name = pt_path.name
        stem = pt_path.stem
        for head in KNOWN_JEPA_HEADS:
            if stem == f"jepa_{head}" or stem.startswith(f"jepa_{head}_"):
                _add(head, pt_path)
        if name == "mulbio_unified.pt":
            try:
                bundle = load_checkpoint_any(pt_path)
                if isinstance(bundle, dict):
                    enc_map = bundle.get("jepa_encoders") or {}
                    if isinstance(enc_map, dict):
                        for head in enc_map.keys():
                            _add(head, pt_path)
                    for head in bundle.get("heads") or []:
                        _add(head, pt_path)
            except Exception:
                pass

    return {k: v for k, v in found.items() if v}


def discover_stage2_checkpoints(ckpt_root: Path = CHECKPOINTS_DIR) -> list[Path]:
    if not ckpt_root.is_dir():
        return []
    found: list[Path] = []
    for pt_path in _iter_checkpoints(ckpt_root):
        if pt_path.stem in ("fusion_predictor", "mulbio_unified"):
            found.append(pt_path)
    return found


def discover_configs() -> list[Path]:
    if not CONFIGS_DIR.is_dir():
        return []
    return sorted(
        p
        for p in CONFIGS_DIR.rglob("*.json")
        if p.is_file() and not p.name.startswith(".")
    )


def query_os_processes() -> list[ProcessSnapshot]:
    try:
        res = subprocess.run(
            ["ps", "-eo", "pid,pgid,etime,%cpu,rss,args"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []

    snapshots: list[ProcessSnapshot] = []
    for line in res.stdout.splitlines()[1:]:
        parts = line.strip().split(None, 5)
        if len(parts) < 6 or not (parts[0].isdigit() and parts[1].isdigit()):
            continue
        try:
            cpu_val = float(parts[3])
        except ValueError:
            cpu_val = 0.0
        rss_val = (int(parts[4]) / 1024.0) if parts[4].isdigit() else 0.0
        snapshots.append(
            ProcessSnapshot(
                pid=int(parts[0]),
                pgid=int(parts[1]),
                etime=parts[2],
                cpu_pct=cpu_val,
                rss_mb=rss_val,
                cmd=parts[5],
            )
        )
    return snapshots


def _read_log_tail_info(log_path: Path) -> tuple[int | None, str]:
    if not log_path.is_file():
        return None, "(log file missing)"
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as fh:
            if size > 4096:
                fh.seek(size - 4096)
            tail_text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None, "(unable to read log)"

    lines = [
        ln.strip()
        for ln in tail_text.splitlines()
        if ln.strip() and not ln.startswith("---")
    ]
    if not lines:
        return None, "(waiting for output...)"

    exit_code: int | None = None
    for ln in reversed(lines[-6:]):
        m = EXIT_CODE_RE.search(ln)
        if m:
            exit_code = int(m.group(1))
            break

    preview = lines[-1]
    if exit_code is not None and len(lines) >= 2 and EXIT_CODE_RE.search(lines[-1]):
        preview = lines[-2]
    return exit_code, preview[:95]


def _infer_target_key(job_slug: str, command: str) -> str:
    if job_slug.startswith(("smoke_", "data_smoke_", "e2e_")):
        # Jobs submitted before the simulated smoke path was removed.
        return "__smoke__"
    if job_slug.startswith("fusion_"):
        return "__fusion__"
    if job_slug.startswith("cvae_"):
        return "__cvae__"
    if job_slug.startswith("train_") or "mulbio.training.trainer" in command:
        return "__trainer__"
    for ds in discover_datasets():
        if (
            job_slug.startswith(f"{ds.name}_")
            or f"datasets/{ds.name}/" in command
            or f"data.{ds.name}." in command
        ):
            return f"ds:{ds.name}"
    return "other"


def load_tracked_jobs(
    max_history: int = 35,
) -> tuple[list[TrackedJobStatus], list[ProcessSnapshot]]:
    os_procs = query_os_processes()
    by_pgid: dict[int, list[ProcessSnapshot]] = {}
    by_pid: dict[int, ProcessSnapshot] = {}
    for snap in os_procs:
        by_pgid.setdefault(snap.pgid, []).append(snap)
        by_pid[snap.pid] = snap

    raw_entries: list[dict[str, Any]] = []
    if HISTORY_FILE.is_file():
        try:
            for line in HISTORY_FILE.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.strip():
                    raw_entries.append(json.loads(line))
        except Exception:
            pass

    claimed_pids: set[int] = set()
    tracked: list[TrackedJobStatus] = []

    for entry in reversed(raw_entries[-max_history:]):
        job_pid = int(entry.get("pid", -1))
        slug = str(entry.get("job_slug", "job"))
        cmd = str(entry.get("command", ""))
        sub_utc = str(entry.get("submitted_utc", ""))
        rel_log = str(entry.get("log_file", ""))
        log_path = (REPO_ROOT / rel_log) if rel_log else Path("")
        t_key = str(entry.get("target_key") or _infer_target_key(slug, cmd))

        group_members = list(by_pgid.get(job_pid, []))
        if not group_members and job_pid in by_pid:
            group_members = [by_pid[job_pid]]

        exit_code, last_line = _read_log_tail_info(log_path)
        is_alive = bool(group_members) and (exit_code is None)

        if is_alive:
            for gm in group_members:
                claimed_pids.add(gm.pid)
            total_cpu = sum(gm.cpu_pct for gm in group_members)
            total_rss = sum(gm.rss_mb for gm in group_members)
            leader = by_pid.get(job_pid, group_members[0])
            py_children = [gm for gm in group_members if "python" in gm.cmd]
            active_cmd = py_children[-1].cmd if py_children else leader.cmd
            state_lbl = "🟢 RUNNING"
            etime_str = leader.etime
        else:
            total_cpu = 0.0
            total_rss = 0.0
            active_cmd = cmd
            etime_str = "-"
            if exit_code == 0:
                state_lbl = "✅ DONE (code=0)"
            elif exit_code == 137:
                state_lbl = "💥 OOM/SIGKILL (137)"
            elif exit_code in (143, -15):
                state_lbl = "🛑 TERMINATED (143)"
            elif exit_code is not None:
                state_lbl = f"❌ FAILED (code={exit_code})"
            else:
                state_lbl = "⚠️ STOPPED (no exit tag)"

        tracked.append(
            TrackedJobStatus(
                pid=job_pid,
                job_slug=slug,
                target_key=t_key,
                submitted_utc=sub_utc,
                command=cmd,
                log_path=log_path,
                is_running=is_alive,
                state_label=state_lbl,
                etime=etime_str,
                cpu_pct=total_cpu,
                rss_mb=total_rss,
                active_cmd=active_cmd,
                last_log_line=last_line,
            )
        )

    tracked.sort(key=lambda j: (0 if j.is_running else 1))

    my_pid = os.getpid()
    keywords = (
        "2_preprocess",
        "3_tensorize",
        "1_download",
        "mulbio.training.trainer",
    )
    untracked = [
        s
        for s in os_procs
        if s.pid != my_pid
        and s.pid not in claimed_pids
        and any(k in s.cmd for k in keywords)
        and "grep" not in s.cmd
    ]
    return tracked, untracked


def build_script_invocation(
    dataset_name: str, script_filename: str, extra_args: str
) -> str:
    py = shlex.quote(sys.executable or "python3")
    stem = script_filename[:-3] if script_filename.endswith(".py") else script_filename
    if (
        DATA_DIR.name == "data"
        and VALID_IDENT_RE.match(dataset_name)
        and VALID_IDENT_RE.match(stem)
    ):
        base_cmd = f"{py} -u -m data.{dataset_name}.{stem}"
    else:
        rel_path = Path(DATA_DIR.name) / dataset_name / script_filename
        base_cmd = f"{py} -u {shlex.quote(str(rel_path))}"
    extra = extra_args.strip()
    return f"{base_cmd} {extra}".strip() if extra else base_cmd


def _curses_select(
    stdscr: curses.window,
    title: str,
    subtitle: str,
    options: Sequence[MenuOption],
    banner_lines: Sequence[str] = (),
) -> str | None:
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

    idx = 0
    scroll_top = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        title_attr = (
            (curses.color_pair(1) | curses.A_BOLD) if has_colors else curses.A_BOLD
        )
        hint_attr = curses.color_pair(3) if has_colors else curses.A_DIM
        run_attr = (
            (curses.color_pair(4) | curses.A_BOLD) if has_colors else curses.A_BOLD
        )
        sel_attr = (
            (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE
        )

        stdscr.addnstr(1, 2, title, max(1, max_x - 4), title_attr)
        if subtitle:
            stdscr.addnstr(2, 2, subtitle, max(1, max_x - 4), curses.A_NORMAL)
        stdscr.addnstr(
            3,
            2,
            "Use ↑/↓ (or j/k) to move, Enter to select, r to refresh, q/Esc to cancel.",
            max(1, max_x - 4),
            hint_attr,
        )

        cur_y = 5
        if banner_lines:
            for b_line in banner_lines[:4]:
                if cur_y < max_y - 6:
                    stdscr.addnstr(cur_y, 2, b_line, max(1, max_x - 4), run_attr)
                    cur_y += 1
            cur_y += 1

        list_start_y = cur_y
        detail_box_rows = 3
        avail_rows = max(3, max_y - list_start_y - detail_box_rows)

        if idx < scroll_top:
            scroll_top = idx
        elif idx >= scroll_top + avail_rows:
            scroll_top = idx - avail_rows + 1

        visible = options[scroll_top : scroll_top + avail_rows]
        for row_offset, opt in enumerate(visible):
            real_i = scroll_top + row_offset
            y = list_start_y + row_offset
            if y >= max_y - detail_box_rows:
                break
            prefix = " ▶ " if real_i == idx else "   "
            line_text = f"{prefix}{opt.label}"
            padded = line_text.ljust(max(1, min(len(line_text) + 2, max_x - 4)))
            if real_i == idx:
                attr = sel_attr
            elif "RUNNING" in opt.label:
                attr = run_attr
            else:
                attr = curses.A_NORMAL
            stdscr.addnstr(y, 2, padded, max(1, max_x - 4), attr)

        current_detail = options[idx].detail
        if current_detail and max_y >= list_start_y + 3:
            stdscr.addnstr(
                max_y - 2, 2, f"Info: {current_detail}", max(1, max_x - 4), hint_attr
            )

        stdscr.refresh()
        key = stdscr.getch()

        if key in (curses.KEY_UP, ord("k"), ord("K")):
            idx = (idx - 1) % len(options)
        elif key in (curses.KEY_DOWN, ord("j"), ord("J")):
            idx = (idx + 1) % len(options)
        elif key in (ord("r"), ord("R")):
            return "__refresh__"
        elif key in (curses.KEY_ENTER, 10, 13):
            return options[idx].value
        elif key in (27, ord("q"), ord("Q")):
            return None


def _curses_multiselect(
    stdscr: curses.window,
    title: str,
    subtitle: str,
    options: Sequence[MenuOption],
    banner_lines: Sequence[str] = (),
    preselected: Sequence[str] | None = None,
) -> list[str] | None:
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

    selected_vals: set[str] = (
        set(preselected) if preselected is not None else {o.value for o in options}
    )
    idx = 0
    scroll_top = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()

        title_attr = (
            (curses.color_pair(1) | curses.A_BOLD) if has_colors else curses.A_BOLD
        )
        hint_attr = curses.color_pair(3) if has_colors else curses.A_DIM
        sel_attr = (
            (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE
        )
        on_attr = (
            (curses.color_pair(4) | curses.A_BOLD) if has_colors else curses.A_BOLD
        )

        stdscr.addnstr(1, 2, title, max(1, max_x - 4), title_attr)
        if subtitle:
            stdscr.addnstr(2, 2, subtitle, max(1, max_x - 4), curses.A_NORMAL)
        stdscr.addnstr(
            3,
            2,
            "↑/↓ move | Space toggle | a all | n none | Enter confirm | q/Esc cancel",
            max(1, max_x - 4),
            hint_attr,
        )

        cur_y = 5
        if banner_lines:
            for b_line in banner_lines[:4]:
                if cur_y < max_y - 6:
                    stdscr.addnstr(cur_y, 2, b_line, max(1, max_x - 4), on_attr)
                    cur_y += 1
            cur_y += 1

        list_start_y = cur_y
        detail_box_rows = 3
        avail_rows = max(3, max_y - list_start_y - detail_box_rows)

        if idx < scroll_top:
            scroll_top = idx
        elif idx >= scroll_top + avail_rows:
            scroll_top = idx - avail_rows + 1

        visible = options[scroll_top : scroll_top + avail_rows]
        for row_offset, opt in enumerate(visible):
            real_i = scroll_top + row_offset
            y = list_start_y + row_offset
            if y >= max_y - detail_box_rows:
                break
            box = "[x]" if opt.value in selected_vals else "[ ]"
            prefix = " ▶ " if real_i == idx else "   "
            line_text = f"{prefix}{box} {opt.label}"
            padded = line_text.ljust(max(1, min(len(line_text) + 2, max_x - 4)))
            if real_i == idx:
                attr = sel_attr
            elif opt.value in selected_vals:
                attr = on_attr
            else:
                attr = curses.A_NORMAL
            stdscr.addnstr(y, 2, padded, max(1, max_x - 4), attr)

        current_detail = options[idx].detail
        if current_detail and max_y >= list_start_y + 3:
            stdscr.addnstr(
                max_y - 2, 2, f"Info: {current_detail}", max(1, max_x - 4), hint_attr
            )

        stdscr.refresh()
        key = stdscr.getch()

        if key in (curses.KEY_UP, ord("k"), ord("K")):
            idx = (idx - 1) % len(options)
        elif key in (curses.KEY_DOWN, ord("j"), ord("J")):
            idx = (idx + 1) % len(options)
        elif key == ord(" "):
            val = options[idx].value
            if val in selected_vals:
                selected_vals.remove(val)
            else:
                selected_vals.add(val)
        elif key in (ord("a"), ord("A")):
            selected_vals = {o.value for o in options}
        elif key in (ord("n"), ord("N")):
            selected_vals.clear()
        elif key in (curses.KEY_ENTER, 10, 13):
            if not selected_vals and options:
                return [options[idx].value]
            return [o.value for o in options if o.value in selected_vals]
        elif key in (27, ord("q"), ord("Q")):
            return None


def select_multi_menu(
    title: str,
    options: Sequence[MenuOption],
    subtitle: str = "",
    banner_lines: Sequence[str] = (),
    preselected: Sequence[str] | None = None,
) -> list[str] | None:
    if not options:
        return []
    if (
        sys.stdin.isatty()
        and sys.stdout.isatty()
        and os.environ.get("TERM", "dumb") != "dumb"
    ):
        try:
            return curses.wrapper(
                _curses_multiselect, title, subtitle, options, banner_lines, preselected
            )
        except curses.error:
            pass

    print(f"\n=== {title} ===")
    if subtitle:
        print(subtitle)
    for b_line in banner_lines:
        print(f"  {b_line}")
    for i, opt in enumerate(options, start=1):
        extra = f"  ({opt.detail})" if opt.detail else ""
        print(f"  [{i}] {opt.label}{extra}")
    raw = input(
        "Enter comma-separated numbers to select (blank=all, q=cancel): "
    ).strip()
    if raw.lower() in ("q", "quit", "exit"):
        return None
    if not raw:
        return [o.value for o in options]
    chosen: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit() and 1 <= int(part) <= len(options):
            chosen.append(options[int(part) - 1].value)
    return chosen


def select_menu(
    title: str,
    options: Sequence[MenuOption],
    subtitle: str = "",
    banner_lines: Sequence[str] = (),
) -> str | None:
    if not options:
        return None
    if (
        sys.stdin.isatty()
        and sys.stdout.isatty()
        and os.environ.get("TERM", "dumb") != "dumb"
    ):
        try:
            return curses.wrapper(
                _curses_select, title, subtitle, options, banner_lines
            )
        except curses.error:
            pass

    print(f"\n=== {title} ===")
    if subtitle:
        print(subtitle)
    for b_line in banner_lines:
        print(f"  {b_line}")
    for i, opt in enumerate(options, start=1):
        extra = f"  ({opt.detail})" if opt.detail else ""
        print(f"  [{i}] {opt.label}{extra}")
    print("  [q] Cancel")
    while True:
        raw = input("Select option: ").strip()
        if raw.lower() in ("q", "quit", "exit", ""):
            return None
        if raw.lower() == "r":
            return "__refresh__"
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1].value


DEFAULT_SECRETS_ENV = Path.home() / ".config" / "mulbio" / "secrets.env"


@dataclass(frozen=True)
class DownloadAuthSpec:
    provider_label: str
    hostname: str | None
    user_env_keys: tuple[str, ...]
    secret_env_key: str
    secret_label: str = "Password"


DATASET_DOWNLOAD_AUTH: dict[str, DownloadAuthSpec] = {
    "mimic_iv": DownloadAuthSpec(
        provider_label="PhysioNet",
        hostname="physionet.org",
        user_env_keys=("PHYSIONET_USERNAME", "PHYSIONET_USER"),
        secret_env_key="PHYSIONET_PASSWORD",
    ),
    "eicu": DownloadAuthSpec(
        provider_label="PhysioNet",
        hostname="physionet.org",
        user_env_keys=("PHYSIONET_USERNAME", "PHYSIONET_USER"),
        secret_env_key="PHYSIONET_PASSWORD",
    ),
    "hirid": DownloadAuthSpec(
        provider_label="PhysioNet",
        hostname="physionet.org",
        user_env_keys=("PHYSIONET_USERNAME", "PHYSIONET_USER"),
        secret_env_key="PHYSIONET_PASSWORD",
    ),
    "oasis": DownloadAuthSpec(
        provider_label="NITRC / XNAT (OASIS-3)",
        hostname="www.nitrc.org",
        user_env_keys=("NITRC_USERNAME", "NITRC_USER"),
        secret_env_key="NITRC_PASSWORD",
    ),
    "cptac": DownloadAuthSpec(
        provider_label="NCI GDC Controlled Access",
        hostname=None,
        user_env_keys=(),
        secret_env_key="GDC_TOKEN",
        secret_label="NCI GDC Token",
    ),
}


def prompt_text(prompt_label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{prompt_label}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(0)
    return ans if ans else default


def prompt_secret(prompt_label: str) -> str:
    try:
        return getpass.getpass(f"{prompt_label} (input hidden): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(0)


def _is_stub_download_script(script_path: Path) -> bool:
    if not script_path.is_file() or script_path.stat().st_size == 0:
        return True
    try:
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
    except SyntaxError:
        return False
    body = [
        n
        for n in tree.body
        if not (
            isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
        )
        and not isinstance(n, ast.Pass)
        and not (isinstance(n, ast.ImportFrom) and n.module == "__future__")
    ]
    return len(body) == 0


def _script_declared_flags(script_path: Path) -> set[str]:
    if not script_path.is_file():
        return set()
    try:
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
    except SyntaxError:
        return set()
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("--")
                ):
                    flags.add(arg.value)
    return flags


def _read_private_secrets_env(path: Path = DEFAULT_SECRETS_ENV) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            return {}
        out: dict[str, str] = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
        return out
    except OSError:
        return {}


def _save_to_secrets_env(updates: dict[str, str], path: Path = DEFAULT_SECRETS_ENV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_private_secrets_env(path)
    existing.update(updates)
    tmp_p = path.parent / f".tmp_{os.getpid()}_{path.name}"
    fd = os.open(str(tmp_p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("# MulBio dataset credentials (chmod 600)\n")
        for k, v in sorted(existing.items()):
            fh.write(f"{k}={v}\n")
    os.chmod(tmp_p, 0o600)
    tmp_p.replace(path)


def _detect_configured_auth(spec: DownloadAuthSpec) -> str | None:
    if spec.hostname:
        netrc_p = Path.home() / ".netrc"
        if netrc_p.is_file():
            try:
                mode = stat.S_IMODE(netrc_p.stat().st_mode)
                if (mode & 0o077) == 0:
                    auth = netrc.netrc(str(netrc_p)).authenticators(spec.hostname)
                    if auth and auth[0] and auth[2]:
                        return f"~/.netrc ({auth[0]}@{spec.hostname})"
            except (OSError, netrc.NetrcParseError):
                pass

    merged = {**_read_private_secrets_env(), **os.environ}
    has_secret = bool(merged.get(spec.secret_env_key, "").strip())
    if not spec.user_env_keys:
        return f"secrets.env / env ({spec.secret_env_key})" if has_secret else None
    user_val = next(
        (merged.get(k, "").strip() for k in spec.user_env_keys if merged.get(k, "").strip()),
        "",
    )
    if user_val and has_secret:
        return f"~/.config/mulbio/secrets.env ({user_val})"
    return None


def collect_download_credentials(dataset_name: str, dl_flags: Sequence[str]) -> dict[str, str] | None:
    spec = DATASET_DOWNLOAD_AUTH.get(dataset_name)
    if spec is None:
        return {}

    tokens = [tok for part in dl_flags for tok in shlex.split(part)]
    if dataset_name == "eicu" and "--demo" in tokens:
        return {}
    if dataset_name == "cptac" and (
        "--include-controlled" not in tokens or "--gdc-token-file" in tokens
    ):
        return {}
    if dataset_name == "oasis" and not any(
        t in tokens for t in ("--oasis3-auto-limit", "--sessions", "--sessions-file")
    ):
        return {}

    existing_source = _detect_configured_auth(spec)
    if existing_source is not None:
        choice = select_menu(
            title=f"{dataset_name} ({spec.provider_label} Credentials)",
            subtitle=f"Detected existing credentials in {existing_source}.",
            options=[
                MenuOption(
                    f"Use existing credentials from {existing_source} (Recommended)",
                    "use_existing",
                    "No re-entry needed.",
                ),
                MenuOption(
                    f"Enter different {spec.provider_label} credentials for this job...",
                    "enter_new",
                    "Passed privately via child process environment (never logged or in ps).",
                ),
                MenuOption("<- Cancel", "__cancel__"),
            ],
        )
        if choice in (None, "__cancel__", "__refresh__"):
            return None
        if choice == "use_existing":
            return {}

    print(f"\n--- {spec.provider_label} Authentication for `{dataset_name}/1_download.py` ---")
    print("Credentials are captured now before detaching and passed privately in memory (not CLI argv or logs).")
    env_updates: dict[str, str] = {}
    if spec.user_env_keys:
        default_u = next(
            (os.environ.get(k, "") for k in spec.user_env_keys if os.environ.get(k)),
            "",
        )
        username = ""
        while not username:
            username = prompt_text(f"{spec.provider_label} username", default=default_u)
        for uk in spec.user_env_keys:
            env_updates[uk] = username

    secret_val = ""
    while not secret_val:
        secret_val = prompt_secret(f"{spec.provider_label} {spec.secret_label}")
    env_updates[spec.secret_env_key] = secret_val

    persist = select_menu(
        title=f"Save {spec.provider_label} Credentials for Future Runs?",
        subtitle=f"Target: {DEFAULT_SECRETS_ENV} (permissions locked to chmod 600)",
        options=[
            MenuOption(
                "Use for this detached job only (in-memory env, nothing written to disk)",
                "ephemeral",
            ),
            MenuOption(
                f"Save to {DEFAULT_SECRETS_ENV} (chmod 600) so future runs need no prompt",
                "save",
            ),
        ],
    )
    if persist == "save":
        _save_to_secrets_env(env_updates)
        print(f"Saved credentials to {DEFAULT_SECRETS_ENV} (mode 0600).")
    return env_updates


def emit_cloud_job_event(
    *,
    job_id: str,
    job_name: str,
    target_key: str,
    status: str,
    pid: int | None = None,
    exit_code: int | None = None,
    duration_sec: float | None = None,
    command: str = "",
    log_file: str = "",
    cloud_log_path: Path = CLOUD_LOG_FILE,
) -> None:
    """Append a structured JSONL lifecycle record for Google Cloud Ops Agent."""
    st = status.upper()
    severity = "ERROR" if st == "FAILED" else ("WARNING" if st == "TERMINATED" else "INFO")
    record = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f%z"),
        "severity": severity,
        "message": f"mulbio-submit job {job_name} -> {st}",
        "job_id": job_id,
        "job_name": job_name,
        "target_key": target_key,
        "status": st,
        "pid": pid,
        "exit_code": exit_code,
        "duration_sec": duration_sec,
        "host": socket.gethostname(),
        "command": command,
        "log_file": log_file,
    }
    try:
        cloud_log_path.parent.mkdir(parents=True, exist_ok=True)
        with cloud_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError:
        pass


def launch_detached_job(
    job_slug: str,
    target_key: str,
    inner_command: str,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    ts_tag = now_utc.strftime("%Y%m%d_%H%M%S")

    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_slug).strip("_")
    job_id = f"{safe_slug}_{ts_tag}"
    log_path = LOGS_DIR / f"{job_id}.log"
    latest_link = LOGS_DIR / f"{safe_slug}_latest.log"
    pid_path = LOGS_DIR / f"{safe_slug}_latest.pid"
    rel_log_str = str(log_path.relative_to(REPO_ROOT))

    py_q = shlex.quote(sys.executable or "python3")
    if WATCH_PROGRESS_SCRIPT.is_file():
        watch_q = shlex.quote(str(WATCH_PROGRESS_SCRIPT))
        cloud_log_q = shlex.quote(str(CLOUD_LOG_FILE))
        job_id_q = shlex.quote(job_id)
        slug_q = shlex.quote(safe_slug)
        tkey_q = shlex.quote(target_key)
        rel_log_q = shlex.quote(rel_log_str)
        cmd_q = shlex.quote(inner_command)
        wrapped_bash = (
            "set -o pipefail\n"
            "_mulbio_start_ts=$(date +%s)\n"
            "_mulbio_finalized=0\n"
            "_mulbio_finish() {\n"
            "  rc=$?\n"
            '  if [ "$_mulbio_finalized" -eq 1 ]; then return; fi\n'
            "  _mulbio_finalized=1\n"
            "  _mulbio_dur=$(( $(date +%s) - _mulbio_start_ts ))\n"
            '  if [ "$rc" -eq 0 ]; then _st="SUCCEEDED"; '
            'elif [ "$rc" -eq 143 ] || [ "$rc" -eq 130 ]; then _st="TERMINATED"; '
            'else _st="FAILED"; fi\n'
            f"  {py_q} {watch_q} --emit-event --job-id {job_id_q} --job-name {slug_q} "
            f'--target-key {tkey_q} --status "$_st" --pid $$ --exit-code "$rc" '
            f'--duration-sec "$_mulbio_dur" --log-file {rel_log_q} '
            f"--cloud-log {cloud_log_q} --command {cmd_q} >/dev/null 2>&1 || true\n"
            '  echo "------------------------------------------------------------------------"\n'
            '  echo "[EXIT] code=$rc at $(date -Is)"\n'
            "}\n"
            "trap '_mulbio_finish' EXIT\n"
            f'echo "[START] job={safe_slug} host=$(hostname) pid=$$ at $(date -Is)"\n'
            f'echo "[CMD]   {inner_command}"\n'
            f'echo "------------------------------------------------------------------------"\n'
            f"{py_q} {watch_q} --emit-event --job-id {job_id_q} --job-name {slug_q} "
            f"--target-key {tkey_q} --status RUNNING --pid $$ --log-file {rel_log_q} "
            f"--cloud-log {cloud_log_q} --command {cmd_q} >/dev/null 2>&1 || true\n"
            f"{{ {inner_command}; }} 2>&1 | {py_q} -u {watch_q} --job-id {job_id_q} "
            f"--job-name {slug_q} --target-key {tkey_q} --pid $$ --log-file {rel_log_q} "
            f"--cloud-log {cloud_log_q} --interval 15\n"
            "exit $?\n"
        )
    else:
        wrapped_bash = (
            f'echo "[START] job={safe_slug} host=$(hostname) pid=$$ at $(date -Is)"\n'
            f'echo "[CMD]   {inner_command}"\n'
            f'echo "------------------------------------------------------------------------"\n'
            f"{inner_command}\n"
            f"rc=$?\n"
            f'echo "------------------------------------------------------------------------"\n'
            f'echo "[EXIT] code=$rc at $(date -Is)"\n'
            f"exit $rc\n"
        )

    child_env = os.environ.copy()
    if extra_env:
        child_env.update(extra_env)

    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            ["nohup", "bash", "-c", wrapped_bash],
            cwd=str(REPO_ROOT),
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
    tmp_link = LOGS_DIR / f".tmp_{safe_slug}_latest.log"
    try:
        tmp_link.unlink(missing_ok=True)
        tmp_link.symlink_to(log_path.name)
        tmp_link.replace(latest_link)
    except OSError:
        latest_link = log_path

    history_entry = {
        "submitted_utc": now_utc.isoformat(),
        "job_id": job_id,
        "pid": proc.pid,
        "job_slug": safe_slug,
        "target_key": target_key,
        "command": inner_command,
        "log_file": rel_log_str,
        "cloud_log_file": str(CLOUD_LOG_FILE.relative_to(REPO_ROOT)),
    }
    with open(HISTORY_FILE, "a", encoding="utf-8") as hist_fh:
        hist_fh.write(json.dumps(history_entry) + "\n")

    emit_cloud_job_event(
        job_id=job_id,
        job_name=safe_slug,
        target_key=target_key,
        status="SUBMITTED",
        pid=proc.pid,
        command=inner_command,
        log_file=rel_log_str,
    )

    return proc.pid, log_path, latest_link


def manage_submitted_jobs_menu() -> None:
    while True:
        tracked, untracked = load_tracked_jobs(max_history=35)
        n_running = sum(1 for j in tracked if j.is_running)

        banners: list[str] = []
        if untracked:
            banners.append(
                f"Note: {len(untracked)} external CLI process(es) running outside mulbio-submit "
                f"(e.g. PID {untracked[0].pid}: {untracked[0].cmd[:55]})"
            )

        opts: list[MenuOption] = [
            MenuOption(
                "↻ Refresh Live Process Status",
                "__refresh__",
                "Re-poll `ps` and log exit markers.",
            )
        ]
        for idx, j in enumerate(tracked):
            sub_short = (
                j.submitted_utc[:16].replace("T", " ")
                if j.submitted_utc
                else "unknown-time"
            )
            metrics = (
                f"up {j.etime:>8} | CPU {j.cpu_pct:>5.1f}% | RSS {j.rss_mb:>6.0f} MB"
                if j.is_running
                else f"submitted {sub_short} UTC"
            )
            opts.append(
                MenuOption(
                    label=f"{j.state_label:<22} | PID {j.pid:<7} | {j.job_slug:<28} | {metrics}",
                    value=f"job:{idx}",
                    detail=f"Last log: {j.last_log_line}",
                )
            )
        opts.append(MenuOption("← Back to Main Menu", "__back__"))

        sel = select_menu(
            title=f"Previously Submitted Jobs ({n_running} Currently Running / {len(tracked)} Tracked)",
            subtitle=f"History: {HISTORY_FILE.relative_to(REPO_ROOT) if HISTORY_FILE.exists() else 'logs/jobs_history.jsonl'}",
            options=opts,
            banner_lines=banners,
        )
        if sel in (None, "__back__"):
            return
        if sel == "__refresh__":
            continue
        if sel.startswith("job:"):
            j_idx = int(sel.split(":", 1)[1])
            if 0 <= j_idx < len(tracked):
                _inspect_single_job(tracked[j_idx])


def _inspect_single_job(job: TrackedJobStatus) -> None:
    action_opts: list[MenuOption] = []
    if job.log_path.is_file():
        action_opts.append(
            MenuOption(
                "📜 Print Last 40 Lines of Log",
                "tail_40",
                str(job.log_path.relative_to(REPO_ROOT)),
            )
        )
        action_opts.append(
            MenuOption(
                "📡 Attach Live `tail -f` (Ctrl+C returns safely without stopping job)",
                "tail_follow",
                f"Stream {job.log_path.name} in real time.",
            )
        )
    if job.is_running:
        action_opts.append(
            MenuOption(
                f"🛑 Stop Running Job Group (SIGTERM -> kill -- -{job.pid})",
                "kill_group",
                "Cleanly terminates wrapper bash + active Python/pigz child processes.",
            )
        )
    action_opts.append(MenuOption("← Back to Submitted Jobs List", "__back__"))

    act = select_menu(
        title=f"Job PID {job.pid}: {job.job_slug}  [{job.state_label}]",
        subtitle=f"Command: {job.command}",
        options=action_opts,
        banner_lines=[f"Latest log line: {job.last_log_line}"],
    )
    if act in (None, "__back__", "__refresh__"):
        return
    if act == "tail_40" and job.log_path.is_file():
        print("\n" + "=" * 78)
        print(f" Last 40 lines of {job.log_path.relative_to(REPO_ROOT)}")
        print("=" * 78)
        subprocess.run(["tail", "-n", "40", str(job.log_path)], check=False)
        print("=" * 78)
        input("\nPress Enter to return...")
    elif act == "tail_follow" and job.log_path.is_file():
        print(
            f"\nAttaching `tail -f {job.log_path.name}` (Press Ctrl+C anytime to return to menu)...\n"
        )
        try:
            subprocess.run(["tail", "-n", "25", "-f", str(job.log_path)], check=False)
        except KeyboardInterrupt:
            print("\nDetached from log stream.")
            time.sleep(0.4)
    elif act == "kill_group" and job.is_running:
        confirm = select_menu(
            title=f"Confirm Termination of Running Job PID {job.pid} ({job.job_slug})?",
            subtitle=f"Active command: {job.active_cmd}",
            options=[
                MenuOption("Cancel — Keep Job Running", "no"),
                MenuOption(f"Yes — Send SIGTERM to process group -{job.pid}", "yes"),
            ],
        )
        if confirm == "yes":
            try:
                os.killpg(job.pid, signal.SIGTERM)
                print(f"\nSent SIGTERM to process group -{job.pid}.")
            except ProcessLookupError:
                print(f"\nProcess group -{job.pid} already exited.")
            except PermissionError as err:
                print(f"\nPermission error stopping -{job.pid}: {err}")
            time.sleep(0.8)


def _prompt_cohort_download_preset(ds_name: str) -> list[str] | None:
    if ds_name == "eicu":
        mode = select_menu(
            title="eICU Download Edition",
            subtitle="Full eICU-CRD v2.0 requires PhysioNet credentials; Demo v2.0.1 is open-access.",
            options=[
                MenuOption("Full eICU-CRD v2.0 (PhysioNet login required)", "full"),
                MenuOption("Open Demo v2.0.1 (--demo, no login required)", "demo"),
                MenuOption("<- Back", "__back__"),
            ],
        )
        if mode in (None, "__back__", "__refresh__"):
            return None
        return ["--demo"] if mode == "demo" else []

    if ds_name == "oasis":
        mode = select_menu(
            title="OASIS Download Target (oasis/1_download.py requires an explicit release flag)",
            subtitle="OASIS-1 and OASIS-2 are open downloads; OASIS-3 pulls from NITRC-IR XNAT with login.",
            options=[
                MenuOption("OASIS-1 Cross-Sectional Disc 1 (--oasis1-disc 1, open)", "o1"),
                MenuOption("OASIS-2 Longitudinal Part 1 (--oasis2-part 1, open)", "o2"),
                MenuOption("OASIS-3 XNAT Auto-Discovery (--oasis3-auto-limit, NITRC login)", "o3"),
                MenuOption("Custom flags (enter manually at next prompt)", "custom"),
                MenuOption("<- Back", "__back__"),
            ],
        )
        if mode in (None, "__back__", "__refresh__"):
            return None
        if mode == "o1":
            return ["--oasis1-disc 1"]
        if mode == "o2":
            return ["--oasis2-part 1"]
        if mode == "o3":
            lim = prompt_text("OASIS-3 session limit (--oasis3-auto-limit)", default="50")
            return [f"--oasis3-auto-limit {shlex.quote(lim)}"]
        return []

    if ds_name == "cptac":
        mode = select_menu(
            title="CPTAC Access Tier",
            subtitle="Open L1 pulls clinical, somatic MAFs, pathology PDFs & TCIA 3D scans; L2 adds controlled VCFs.",
            options=[
                MenuOption("Open-Access L1 Only (GDC + TCIA, no token required)", "open"),
                MenuOption("Include Controlled GDC VCFs (--include-controlled, requires GDC token)", "ctrl"),
                MenuOption("<- Back", "__back__"),
            ],
        )
        if mode in (None, "__back__", "__refresh__"):
            return None
        return ["--include-controlled"] if mode == "ctrl" else []

    return []


def build_dataset_workflow(
    ds: DatasetInfo,
) -> tuple[str, str, str, dict[str, str]] | None:
    est = DATASET_ESTIMATES.get(ds.name, "disk/time varies by cohort size")
    dl_script = ds.path / "1_download.py"
    has_runnable_dl = "1_download.py" in ds.scripts and not _is_stub_download_script(dl_script)

    stage_opts: list[MenuOption] = []
    if has_runnable_dl and "2_preprocess.py" in ds.scripts and "3_tensorize.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="1_download  -->  2_preprocess  -->  3_tensorize  (Full end-to-end ETL)",
                value="chain_1_2_3",
                detail=f"Downloads raw archives (prompts for login first if needed), then Tier-2 & Tier-3 | Est: {est}",
            )
        )
    if has_runnable_dl:
        auth_spec = DATASET_DOWNLOAD_AUTH.get(ds.name)
        auth_note = f" ({auth_spec.provider_label} login supported)" if auth_spec else " (open access)"
        stage_opts.append(
            MenuOption(
                label=f"1_download.py only    (Download raw cohort archives -> 1_raw){auth_note}",
                value="1_download.py",
                detail=f"Runs dataset download script into 1_raw/ | Est: {est}",
            )
        )
    if "2_preprocess.py" in ds.scripts and "3_tensorize.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="2_preprocess  -->  3_tensorize  (Chained: runs Step 3 only if Step 2 succeeds)",
                value="chain_2_3",
                detail=f"Raw -> Tier-2 -> Tier-3 pipeline | Est: {est}",
            )
        )
    if "2_preprocess.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="2_preprocess.py only  (1_raw -> 2_preprocessed)",
                value="2_preprocess.py",
                detail=f"Currently {ds.tier2_subjects:,} subject folder(s) in 2_preprocessed/ | Est: {est}",
            )
        )
    if "3_tensorize.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="3_tensorize.py only   (2_preprocessed -> 3_tensor)",
                value="3_tensorize.py",
                detail=f"Currently {ds.tier3_subjects:,} subject folder(s) in 3_tensor/ | Est: {est}",
            )
        )
    stage_opts.append(MenuOption("<- Back", "__back__"))

    banners: list[str] = []
    if "1_download.py" in ds.scripts and not has_runnable_dl:
        banners.append(
            f"Note: {ds.name}/1_download.py is a manual-portal stub (place raw archives in 1_raw/ manually; see datasets/README.md)."
        )

    stage = select_menu(
        title=f"Dataset: {ds.name} (Select Pipeline Stage)",
        subtitle=(
            f"Path: {ds.path.relative_to(REPO_ROOT)} | raw={'yes' if ds.has_raw else 'empty'} | "
            f"tier2={ds.tier2_subjects:,} | tier3={ds.tier3_subjects:,}"
        ),
        options=stage_opts,
        banner_lines=banners,
    )
    if stage in (None, "__back__", "__refresh__"):
        return None

    runs_dl = stage in ("1_download.py", "chain_1_2_3")
    runs_later = stage != "1_download.py"
    dl_supported = _script_declared_flags(dl_script) if runs_dl else set()

    dl_flags: list[str] = []
    proc_flags: list[str] = []

    if runs_dl:
        preset = _prompt_cohort_download_preset(ds.name)
        if preset is None:
            return None
        dl_flags.extend(preset)

    if runs_later or ("--max-subjects" in dl_supported):
        subj_presets = [
            MenuOption(
                "All subjects (--max-subjects 0)", "0", "Process entire available cohort."
            ),
            MenuOption(
                "Smoke test: 5 subjects (--max-subjects 5)",
                "5",
                "Quick end-to-end verification.",
            ),
            MenuOption(
                "Small batch: 50 subjects (--max-subjects 50)", "50", "Fast dev subset."
            ),
            MenuOption(
                "Medium batch: 200 subjects (--max-subjects 200)", "200", "Pilot cohort."
            ),
            MenuOption(
                "Large batch: 2,000 subjects (--max-subjects 2000)",
                "2000",
                "Mid-scale run.",
            ),
            MenuOption(
                "Custom / Omit --max-subjects flag...",
                "__custom__",
                "Enter a custom integer or skip flag.",
            ),
        ]
        subj_choice = select_menu(
            title=f"{ds.name} ({stage}) - Subject Limit",
            subtitle="Choose how many subjects to process in this submission.",
            options=subj_presets,
        )
        if subj_choice in (None, "__refresh__"):
            return None

        chosen_max: str | None = None
        if subj_choice == "__custom__":
            custom_n = prompt_text(
                "Enter --max-subjects integer (leave blank to omit flag)", default=""
            )
            if custom_n:
                chosen_max = shlex.quote(custom_n)
        else:
            chosen_max = subj_choice

        if chosen_max is not None:
            if runs_later:
                proc_flags.append(f"--max-subjects {chosen_max}")
            if runs_dl and "--max-subjects" in dl_supported and chosen_max != "0":
                dl_flags.append(f"--max-subjects {chosen_max}")

    dl_ow_flag = (
        "--overwrite"
        if "--overwrite" in dl_supported
        else ("--force" if "--force" in dl_supported else None)
    )
    if runs_later or dl_ow_flag is not None:
        ow_choice = select_menu(
            title=f"{ds.name} ({stage}) - Existing Output Behavior",
            options=[
                MenuOption(
                    "Resume / Skip already completed files (Recommended)",
                    "resume",
                    "Keeps verified cached downloads & completed subjects.",
                ),
                MenuOption(
                    f"Re-fetch / Overwrite existing outputs ({dl_ow_flag or '--overwrite'})",
                    "overwrite",
                    "Forces rebuild of selected targets.",
                ),
            ],
        )
        if ow_choice in (None, "__refresh__"):
            return None
        if ow_choice == "overwrite":
            if runs_later:
                proc_flags.append("--overwrite")
            if runs_dl and dl_ow_flag is not None:
                dl_flags.append(dl_ow_flag)

    if stage == "1_download.py":
        _print_cli_flag_hints(locals(), "download")
        extra_dl = prompt_text(
            "Optional extra 1_download.py CLI flags (press Enter for none, e.g. --min-free-gb 30)",
            default="",
        )
        if extra_dl:
            dl_flags.append(extra_dl)
    elif stage == "chain_1_2_3":
        extra_dl = prompt_text(
            "Optional extra 1_download.py CLI flags (press Enter for none)",
            default="",
        )
        if extra_dl:
            dl_flags.append(extra_dl)
        _print_cli_flag_hints(locals(), "preprocess_tensorize")
        extra_proc = prompt_text(
            "Optional extra 2_preprocess / 3_tensorize CLI flags (press Enter for none)",
            default="",
        )
        if extra_proc:
            proc_flags.append(extra_proc)
    else:
        extra_proc = prompt_text(
            "Optional extra CLI flags (press Enter for none, e.g. --snps-only or --min-free-gb 30)",
            default="",
        )
        if extra_proc:
            proc_flags.append(extra_proc)

    extra_env: dict[str, str] = {}
    if runs_dl:
        captured = collect_download_credentials(ds.name, dl_flags)
        if captured is None:
            return None
        extra_env = captured

    target_key = f"ds:{ds.name}"
    joined_dl = " ".join(dl_flags)
    joined_proc = " ".join(proc_flags)

    if stage == "chain_1_2_3":
        cmd_1 = build_script_invocation(ds.name, "1_download.py", joined_dl)
        cmd_2 = build_script_invocation(ds.name, "2_preprocess.py", joined_proc)
        cmd_3 = build_script_invocation(ds.name, "3_tensorize.py", joined_proc)
        return (
            f"{ds.name}_1_download_2_preprocess_3_tensorize",
            target_key,
            f"{cmd_1} && {cmd_2} && {cmd_3}",
            extra_env,
        )
    if stage == "chain_2_3":
        cmd_2 = build_script_invocation(ds.name, "2_preprocess.py", joined_proc)
        cmd_3 = build_script_invocation(ds.name, "3_tensorize.py", joined_proc)
        return (
            f"{ds.name}_2_preprocess_3_tensorize",
            target_key,
            f"{cmd_2} && {cmd_3}",
            extra_env,
        )
    if stage == "1_download.py":
        return (
            f"{ds.name}_1_download",
            target_key,
            build_script_invocation(ds.name, "1_download.py", joined_dl),
            extra_env,
        )
    return (
        f"{ds.name}_{stage[:-3]}",
        target_key,
        build_script_invocation(ds.name, stage, joined_proc),
        extra_env,
    )


def build_trainer_workflow(configs: Sequence[Path]) -> tuple[str, str, str] | None:
    opts = [
        MenuOption(
            label=str(cfg.relative_to(REPO_ROOT)),
            value=str(cfg.relative_to(REPO_ROOT)),
            detail=(
                f"Est: {STAGE_ESTIMATES.get('jepa_im', 'varies')} | "
                f"Modified {datetime.fromtimestamp(cfg.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}"
            ),
        )
        for cfg in configs
    ]
    opts.append(MenuOption("← Back", "__back__"))

    chosen_cfg = select_menu(
        title="Stage 1: Train JEPA Heads (`mulbio-train`)",
        subtitle="Select a JSON configuration file from `configs/`.",
        options=opts,
    )
    if chosen_cfg in (None, "__back__", "__refresh__"):
        return None
    extra_cli = prompt_text(
        "Optional extra mulbio-train arguments (press Enter for none)", default=""
    )
    py = shlex.quote(sys.executable or "python3")
    cmd = (
        f"{py} -u -m mulbio.training.trainer "
        f"{shlex.quote(chosen_cfg)} {extra_cli}"
    ).strip()
    return f"train_{Path(chosen_cfg).stem}", "__trainer__", cmd


def build_fusion_or_cvae_workflow(kind: str) -> tuple[str, str, str] | None:
    py = shlex.quote(sys.executable or "python3")
    this_script = Path(__file__).resolve()
    rel_script = (
        this_script.relative_to(REPO_ROOT)
        if this_script.is_relative_to(REPO_ROOT)
        else this_script
    )
    script_q = shlex.quote(str(rel_script))

    if kind == "fusion":
        detected = discover_trained_jepa_heads(CHECKPOINTS_DIR)
        detected_heads = [h for h in KNOWN_JEPA_HEADS if h in detected]
        if not detected_heads:
            print("[WARN] No trained JEPA checkpoints found under checkpoints/.")
            return None

        ckpt_options: list[MenuOption] = []
        for h in detected_heads:
            for p in detected[h]:
                rel = str(p.relative_to(REPO_ROOT))
                mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime(
                    "%Y-%m-%d %H:%M"
                )
                size_mb = p.stat().st_size / (1024 * 1024)
                ckpt_options.append(
                    MenuOption(
                        label=f"{h:<8} | {rel}",
                        value=f"{h}={rel}",
                        detail=f"Modified {mtime} | {size_mb:.1f} MB",
                    )
                )

        chosen = select_multi_menu(
            title="Stage 2: Choose Trained JEPA Head Checkpoints to Load",
            subtitle="Space to toggle, a for all, n for none, Enter to confirm.",
            options=ckpt_options,
            banner_lines=[
                f"Found {len(ckpt_options)} deduplicated checkpoint(s) across: {', '.join(detected_heads)}"
            ],
            preselected=[],
        )
        if not chosen:
            return None

        out_dir = prompt_text(
            "Output checkpoint dir", default="checkpoints/fusion_stage2"
        )
        epochs = int(prompt_text("Epochs", default="10") or "10")
        batch_size = int(prompt_text("Batch size", default="16") or "16")
        max_subj = int(
            prompt_text(
                "Max subjects per cohort (0 = ALL Tier-3 subjects)", default="0"
            )
            or "0"
        )
        ckpt_args = " ".join(shlex.quote(c) for c in chosen)
        cmd = (
            f"{py} -u {script_q} --stage2-only --head-ckpts {ckpt_args} "
            f"--out-dir {shlex.quote(out_dir)} --epochs {epochs} "
            f"--batch-size {batch_size} --max-subjects-per-cohort {max_subj}"
        )
        return ("fusion_predictor", "__fusion__", cmd)

    if kind == "cvae":
        s2_ckpts = discover_stage2_checkpoints(CHECKPOINTS_DIR)
        if not s2_ckpts:
            print(
                "[WARN] No Stage 2 fusion_predictor.pt or mulbio_unified.pt checkpoints found under checkpoints/."
            )
            return None

        s2_opts: list[MenuOption] = []
        s2_mods_map: dict[str, list[str]] = {}
        for p in s2_ckpts:
            rel = str(p.relative_to(REPO_ROOT))
            mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            mods_in_ckpt: list[str] = []
            try:
                import torch

                meta = torch.load(p, map_location="cpu", weights_only=False)
                if isinstance(meta, dict):
                    mods_in_ckpt = list(
                        meta.get("modalities") or meta.get("heads") or []
                    )
            except Exception:
                mods_in_ckpt = []
            s2_mods_map[rel] = mods_in_ckpt
            mods_lbl = ",".join(mods_in_ckpt) if mods_in_ckpt else "auto"
            s2_opts.append(
                MenuOption(
                    label=f"{rel:<48} [modalities: {mods_lbl}]",
                    value=rel,
                    detail=f"Modified {mtime} | Front-end modalities: {mods_lbl}",
                )
            )
        s2_opts.append(MenuOption("← Back", "__back__"))
        chosen_s2 = select_menu(
            title="Stage 3: Choose Stage 2 Fusion Checkpoint to Load",
            subtitle="Reconstructs every active front-end modality from the shared fused latent space.",
            options=s2_opts,
        )
        if chosen_s2 in (None, "__back__", "__refresh__"):
            return None

        avail_mods = s2_mods_map.get(chosen_s2) or list(KNOWN_JEPA_HEADS)
        mod_opts = [
            MenuOption(
                label=f"Decoder for '{m}' (reconstruct front-end '{m}' inputs from fused latent z)",
                value=m,
                detail="Trains symmetric CVAE generative head + verifies horizon=0.0 identity.",
            )
            for m in avail_mods
        ]
        chosen_mods = select_multi_menu(
            title="Stage 3: Choose Back-End Generative Decoders to Train",
            subtitle="By default all active Stage 2 input modalities are decoded symmetrically.",
            options=mod_opts,
            banner_lines=[
                f"Stage 2 checkpoint `{chosen_s2}` encodes: {', '.join(avail_mods)}"
            ],
            preselected=avail_mods,
        )
        if not chosen_mods:
            return None

        out_dir = prompt_text(
            "Output checkpoint dir", default="checkpoints/decoders_stage3"
        )
        epochs = int(prompt_text("Epochs", default="10") or "10")
        batch_size = int(prompt_text("Batch size", default="8") or "8")
        max_subj = int(
            prompt_text(
                "Max subjects per cohort (0 = ALL Tier-3 subjects)", default="0"
            )
            or "0"
        )
        mods_args = " ".join(shlex.quote(m) for m in chosen_mods)
        cmd = (
            f"{py} -u {script_q} --stage3-only --fusion-ckpt {shlex.quote(chosen_s2)} "
            f"--modalities {mods_args} --out-dir {shlex.quote(out_dir)} --epochs {epochs} "
            f"--batch-size {batch_size} --max-subjects-per-cohort {max_subj}"
        )
        return ("cvae_decoders_stage3", "__cvae__", cmd)

    return None


def _extract_head_state_dict(obj: Any, head: str) -> dict[str, Any] | None:
    """See `mulbio.eval.real_data.extract_head_state_dict`."""
    _ensure_src_path()
    from mulbio.eval.real_data import extract_head_state_dict as _impl

    return _impl(obj, head)


def _infer_jepa_arch_from_state_dict(
    sd: dict[str, Any], head: str, fallback_dim: int = 64
) -> dict[str, int]:
    """See `mulbio.eval.real_data.infer_jepa_arch_from_state_dict`."""
    _ensure_src_path()
    from mulbio.eval.real_data import infer_jepa_arch_from_state_dict as _impl

    return _impl(sd, head, fallback_dim=fallback_dim)


def _load_state_dict_lenient(
    module: Any, state_dict: dict[str, Any], label: str
) -> None:
    """See `mulbio.eval.real_data.load_state_dict_lenient`."""
    _ensure_src_path()
    from mulbio.eval.real_data import load_state_dict_lenient as _impl

    _impl(module, state_dict, label)


def _index_tier3_subjects(
    data_dir: Path,
    cohorts: Sequence[str] | None = None,
    max_subjects_per_cohort: int = 0,
) -> list[dict[str, Any]]:
    """See `mulbio.eval.real_data.index_tier3_subjects`."""
    _ensure_src_path()
    from mulbio.eval.real_data import index_tier3_subjects as _impl

    return _impl(
        data_dir, cohorts=cohorts, max_subjects_per_cohort=max_subjects_per_cohort
    )


def _extract_days_from_t0(payload: Any, fallback_path: Path | None = None) -> float:
    """See `mulbio.eval.real_data.extract_days_from_t0`."""
    _ensure_src_path()
    from mulbio.eval.real_data import extract_days_from_t0 as _impl

    return _impl(payload, fallback_path)


def _encode_im_payload(
    enc_im: Any, payload: Any, patch_size: int, grid_size: int, device: Any
) -> Any:
    """See `mulbio.eval.real_data.encode_im_payload`."""
    _ensure_src_path()
    from mulbio.eval.real_data import encode_im_payload as _impl

    return _impl(enc_im, payload, patch_size, grid_size, device)


def _build_cohort_gen_compilers(
    records: Sequence[dict[str, Any]], enc_gen: Any | None
) -> dict[str, Any]:
    """Build one deterministic Set-BPE + CADD window compiler per cohort holding `gen_grammar_compiled.pt`."""
    if enc_gen is None:
        return {}
    _ensure_src_path()
    from mulbio.eval.real_data import build_gen_view_compiler

    k_dim = int(getattr(enc_gen, "ntv3_dim", 64) or 64)
    compilers: dict[str, Any] = {}
    for rec in records:
        cohort = str(rec.get("cohort") or "")
        paths = (rec.get("files") or {}).get("gen") or []
        if not cohort or cohort in compilers or not paths:
            continue
        g_pt = Path(paths[0]).parents[2] / "gen_grammar_compiled.pt"
        comp = build_gen_view_compiler(g_pt, ntv3_dim=k_dim)
        if comp is not None:
            compilers[cohort] = comp
    return compilers


def _encode_gen_payload(
    enc_gen: Any,
    payload: Any,
    seq_len: int,
    device: Any,
    compiler: Any | None = None,
) -> Any:
    """See `mulbio.eval.real_data.encode_gen_payload`."""
    _ensure_src_path()
    from mulbio.eval.real_data import encode_gen_payload as _impl

    return _impl(enc_gen, payload, seq_len, device, compiler=compiler)


def _encode_ehr_payload(
    enc_ehr: Any, payload: Any, vocab_size: int, seq_len: int, device: Any
) -> Any:
    """See `mulbio.eval.real_data.encode_ehr_payload`."""
    _ensure_src_path()
    from mulbio.eval.real_data import encode_ehr_payload as _impl

    return _impl(enc_ehr, payload, vocab_size, seq_len, device)


def _apply_stage_config(
    parser: argparse.ArgumentParser, argv: list[str], *, stage: str
) -> list[str]:
    """Thin wrapper over `mulbio.stage_config.apply_stage_config`.

    The import is deferred and the path set up here because this script only puts
    `src/` on `sys.path` inside the stage functions, which run after this does.
    """
    for _p in (REPO_ROOT / "src", REPO_ROOT):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    from mulbio.stage_config import StageConfigError, apply_stage_config

    try:
        return apply_stage_config(parser, argv, stage=stage)
    except StageConfigError as exc:
        raise SystemExit(str(exc)) from None


def _stage_provenance(records: list[dict[str, Any]]) -> dict[str, Any]:
    """What the stage-2 checkpoint was fitted on, for the loaders to check."""
    _ensure_src_path()
    from mulbio.provenance import make_provenance

    counts: dict[str, int] = {}
    for rec in records:
        cohort = str(rec.get("cohort", "?"))
        counts[cohort] = counts.get(cohort, 0) + 1
    return make_provenance(
        "tier3_real", cohorts=counts, n_subjects=len(records), detail="stage2 fusion"
    )


def run_stage2_only(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="mulbio-submit --stage2-only")
    parser.add_argument(
        "--head-ckpts",
        nargs="+",
        required=True,
        help="One or more head=path specs (e.g. im=checkpoints/toy_smoke_im/jepa_im.pt).",
    )
    parser.add_argument(
        "--cohorts",
        nargs="*",
        default=None,
        help="Optional subset of cohorts under datasets/.",
    )
    parser.add_argument(
        "--max-subjects-per-cohort",
        type=int,
        default=0,
        help="0 = load all available subjects.",
    )
    parser.add_argument(
        "--im-grid",
        type=int,
        default=64,
        help="3D grid size for patchifying Tier-3 MRI volumes.",
    )
    parser.add_argument(
        "--gen-seq-len",
        type=int,
        default=1024,
        help="Variant sequence length read from static_gen.pt.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("checkpoints/fusion_stage2")
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--pages-out", type=Path, default=Path("docs/mlflow_metrics.json")
    )
    parser.add_argument("--no-pages", action="store_true")
    parser.add_argument(
        "--procrustes-rotations",
        type=Path,
        default=None,
        help=(
            "Optional Stage 1.5 Procrustes rotation checkpoint (.pt) fitted on "
            "frozen Stage-1 trunks; applied before Stage-2 adapters/fusion."
        ),
    )
    parser.add_argument(
        "--fit-procrustes",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Fit Stage 1.5 Generalized Orthogonal Procrustes rotations on "
            "multi-modal subjects in the loaded Stage-2 dataset before training "
            "and save to <out_dir>/procrustes_rotations.pt "
            "(pass --no-fit-procrustes to override a config that enables it)."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON file setting any of the arguments above. Explicit flags win over it.",
    )
    argv = _apply_stage_config(parser, list(argv), stage="2")
    args = parser.parse_args(argv)

    import random

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    for _p in (REPO_ROOT / "src", REPO_ROOT):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    from mulbio.models.ehr_jepa import EHRJEPA
    from mulbio.models.fusion import ModalityFusionBlock
    from mulbio.models.genomic_jepa import GenomicJEPA
    from mulbio.models.imaging_jepa import ImagingJEPA
    from mulbio.models.latent_space import SharedLatentSpace
    from mulbio.models.procrustes_align import (
        ProcrustesPreAlign,
        fit_generalized_procrustes,
    )

    _ensure_src_path()
    from mulbio.device import configure_backend, resolve_device

    device = resolve_device(args.device)
    configure_backend(device)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    parsed_ckpts: list[tuple[str, Path]] = []
    for spec in args.head_ckpts:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --head-ckpts entry '{spec}'; expected <head>=<path>."
            )
        h, p_str = spec.split("=", 1)
        h = h.strip()
        p = Path(p_str.strip())
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint for head '{h}' not found: {p}")
        parsed_ckpts.append((h, p))

    requested_heads = list(dict.fromkeys(h for h, _ in parsed_ckpts))

    # 1. Load each selected JEPA head checkpoint with auto-inferred architecture
    encoders: dict[str, nn.Module] = {}
    # Rebound per trunk (ImagingJEPA / GenomicJEPA / EHRJEPA), so the base type
    # is declared up front rather than inferred from whichever branch came first.
    enc: nn.Module
    head_specs: dict[str, dict[str, int]] = {}
    loaded_sources: dict[str, list[str]] = {h: [] for h in requested_heads}

    for h, p in parsed_ckpts:
        raw_obj = load_checkpoint_any(p)
        sd = _extract_head_state_dict(raw_obj, h)
        if sd is None:
            print(f"[WARN] Could not extract state_dict for '{h}' from {p}; skipping.")
            continue
        arch = _infer_jepa_arch_from_state_dict(
            sd, h, fallback_dim=int(args.latent_dim)
        )
        if h not in encoders:
            if h == "im":
                enc = ImagingJEPA(
                    in_channels=arch["in_channels"],
                    patch_size=arch["patch_size"],
                    embed_dim=arch["embed_dim"],
                    num_heads=arch["num_heads"],
                    depth=arch["depth"],
                ).to(device)
            elif h == "gen":
                enc = GenomicJEPA(
                    embed_dim=arch["embed_dim"],
                    block_size=16,
                    num_heads=arch["num_heads"],
                    depth=arch["depth"],
                    predictor_depth=arch["predictor_depth"],
                    vocab_size=arch["vocab_size"],
                    ntv3_dim=arch.get("ntv3_dim", 16),
                    num_window_set_queries=arch.get("num_window_set_queries", 4),
                    num_global_set_tokens=arch.get("num_global_set_tokens", 8),
                ).to(device)
            elif h in ("ehr_tab", "ehr_txt"):
                enc = EHRJEPA(
                    vocab_size=arch["vocab_size"],
                    embed_dim=arch["embed_dim"],
                    num_heads=arch["num_heads"],
                    depth=arch["depth"],
                ).to(device)
            else:
                continue
            encoders[h] = enc
            head_specs[h] = arch
        _load_state_dict_lenient(
            encoders[h],
            sd,
            f"{h} (dim={arch['embed_dim']}, depth={arch['depth']}) <- {p}",
        )
        loaded_sources[h].append(str(p))

    for enc in encoders.values():
        enc.eval()
        for param in enc.parameters():
            param.requires_grad_(False)

    # 2. Index real Tier-3 subjects across datasets/*/3_tensor
    records = _index_tier3_subjects(
        DATA_DIR,
        cohorts=args.cohorts,
        max_subjects_per_cohort=int(args.max_subjects_per_cohort),
    )
    if not records:
        raise FileNotFoundError(
            f"No Tier-3 subject folders with .pt tensors found under {DATA_DIR}/*/3_tensor. "
            "Run 2_preprocess / 3_tensorize on at least one dataset first."
        )

    # Filter to heads that BOTH have a loaded checkpoint AND exist in real Tier-3 data on disk
    mod_subject_counts = {
        h: sum(1 for r in records if h in r["files"])
        for h in ("im", "ehr_tab", "ehr_txt", "gen")
        if h in encoders
    }
    print(
        f"[STAGE2-DATA] Indexed {len(records)} real Tier-3 subjects across {DATA_DIR}: {mod_subject_counts}"
    )

    active_heads = tuple(h for h, cnt in mod_subject_counts.items() if cnt > 0)
    dropped_heads = [h for h, cnt in mod_subject_counts.items() if cnt == 0]
    if dropped_heads:
        print(
            f"[STAGE2-DATA] Dropping head(s) {dropped_heads} because 0 real Tier-3 .pt tensors exist on disk "
            "(refusing to substitute fake random tensors)."
        )
    if not active_heads:
        raise RuntimeError(
            f"None of the selected heads {list(encoders.keys())} have real Tier-3 .pt tensors under {DATA_DIR}."
        )

    # Keep only subjects that have at least one active modality
    usable_records = [r for r in records if any(h in r["files"] for h in active_heads)]
    cohort_breakdown: dict[str, int] = {}
    for r in usable_records:
        cohort_breakdown[r["cohort"]] = cohort_breakdown.get(r["cohort"], 0) + 1
    print(
        f"[STAGE2-DATA] Training on {len(usable_records)} real subjects across cohorts={cohort_breakdown} | "
        f"active_heads={active_heads}"
    )

    latent_dim = int(head_specs[active_heads[0]]["embed_dim"])
    im_grid = max(16, int(args.im_grid))
    gen_compilers = _build_cohort_gen_compilers(usable_records, encoders.get("gen"))

    class Tier3Stage2SubjectDataset(Dataset):
        def __init__(self, subj_records: list[dict[str, Any]]) -> None:
            self.records = subj_records

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, index: int) -> dict[str, Any]:
            rec = self.records[index]
            out: dict[str, Any] = {
                "subject_id": rec["subject_id"],
                "cohort": rec["cohort"],
                "present": {},
                "payloads": {},
                "has_pair_im": False,
                "dt_months": 0.0,
            }
            files_map: dict[str, list[Path]] = rec["files"]
            for h in active_heads:
                paths = files_map.get(h, [])
                if not paths:
                    out["present"][h] = False
                    continue
                if h == "im" and len(paths) >= 2:
                    i0, i1 = sorted(random.sample(range(len(paths)), 2))
                    p0 = torch.load(paths[i0], map_location="cpu", weights_only=False)
                    p1 = torch.load(paths[i1], map_location="cpu", weights_only=False)
                    d0 = _extract_days_from_t0(p0, paths[i0])
                    d1 = _extract_days_from_t0(p1, paths[i1])
                    if d1 < d0:
                        p0, p1 = p1, p0
                        d0, d1 = d1, d0
                    out["present"]["im"] = True
                    out["payloads"]["im"] = p0
                    out["payloads"]["im_next"] = p1
                    out["has_pair_im"] = True
                    out["dt_months"] = max(0.0, (d1 - d0) / 30.4375)
                else:
                    chosen_p = random.choice(paths)
                    out["present"][h] = True
                    out["payloads"][h] = torch.load(
                        chosen_p, map_location="cpu", weights_only=False
                    )
            return out

    def _collate_raw(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return items

    dataset = Tier3Stage2SubjectDataset(usable_records)
    bsz = min(max(1, int(args.batch_size)), len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=bsz,
        shuffle=True,
        num_workers=max(0, int(args.num_workers)),
        collate_fn=_collate_raw,
        drop_last=False,
    )

    # 2.5 Optional Stage 1.5 Generalized Orthogonal Procrustes pre-alignment
    pre_align: ProcrustesPreAlign | None = None
    if args.procrustes_rotations is not None:
        pre_align = ProcrustesPreAlign.from_checkpoint(
            args.procrustes_rotations, map_location=device
        ).to(device)
        pre_align.eval()
        print(
            f"[STAGE1.5] Loaded Procrustes pre-alignment from {args.procrustes_rotations} "
            f"(anchor={pre_align.anchor}, modalities={list(pre_align.modalities)})"
        )
    elif args.fit_procrustes:
        print("[STAGE1.5] Fitting Generalized Orthogonal Procrustes on Stage-2 dataset...")
        mod_embs: dict[str, dict[str, Any]] = {h: {} for h in active_heads}
        with torch.no_grad():
            for rec_idx in range(len(dataset)):
                item = dataset[rec_idx]
                s_key = f"{item.get('cohort', '')}/{item['subject_id']}"
                for h in active_heads:
                    if not item["present"].get(h, False):
                        continue
                    pay = item["payloads"][h]
                    try:
                        if h == "im":
                            p_sz = head_specs["im"]["patch_size"]
                            g_sz = max(p_sz * 2, (im_grid // p_sz) * p_sz)
                            emb, _ = _encode_im_payload(
                                encoders["im"], pay, p_sz, g_sz, device
                            )
                        elif h == "gen":
                            emb = _encode_gen_payload(
                                encoders["gen"],
                                pay,
                                int(args.gen_seq_len),
                                device,
                                compiler=gen_compilers.get(str(item.get("cohort") or "")),
                            )
                        elif h in ("ehr_tab", "ehr_txt"):
                            emb = _encode_ehr_payload(
                                encoders[h],
                                pay,
                                head_specs[h]["vocab_size"],
                                64,
                                device,
                            )
                        else:
                            continue
                        mod_embs[h][s_key] = emb.detach().float().cpu().reshape(-1)
                    except Exception:
                        continue
        fit_res = fit_generalized_procrustes(mod_embs)
        rot_out = out_dir / "procrustes_rotations.pt"
        fit_res.save(rot_out)
        pre_align = ProcrustesPreAlign(fit_res).to(device)
        pre_align.eval()
        print(
            f"[STAGE1.5] Saved Procrustes rotations -> {rot_out} "
            f"(anchor={fit_res.anchor}, pairs={fit_res.pair_counts})"
        )

    # 3. Trainable per-modality residual adapters + ModalityFusionBlock + SharedLatentSpace
    adapters = nn.ModuleDict()
    for h in active_heads:
        in_d = int(head_specs[h]["embed_dim"])
        proj = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        ).to(device)
        adapters[h] = proj

    fusion = ModalityFusionBlock(
        modalities=active_heads, latent_dim=latent_dim, num_heads=4
    ).to(device)
    latent_space = SharedLatentSpace(
        genomic_dim=latent_dim,
        imaging_dim=latent_dim,
        ehr_dim=latent_dim,
        shared_dim=latent_dim,
    ).to(device)

    trainable_params = (
        list(adapters.parameters())
        + list(fusion.parameters())
        + list(latent_space.parameters())
    )
    opt = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=1e-4)
    epochs = max(1, int(args.epochs))

    print(
        f"[STAGE2-TRAIN] Starting {epochs} epoch(s) x {len(loader)} batch(es)/epoch "
        f"(batch_size={bsz}, device={device}, latent_dim={latent_dim})"
    )

    final_epoch_loss = 0.0
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        adapters.train()
        fusion.train()
        latent_space.train()

        running_loss = 0.0
        running_align = 0.0
        running_dyn = 0.0
        n_batches = 0
        n_longitudinal_pairs = 0

        for step_idx, batch_items in enumerate(loader, start=1):
            B = len(batch_items)
            raw_embs: dict[str, list[tuple[int, Any]]] = {h: [] for h in active_heads}
            next_im_embs: list[tuple[int, Any, float]] = []

            with torch.no_grad():
                for b_i, item in enumerate(batch_items):
                    for h in active_heads:
                        if not item["present"].get(h, False):
                            continue
                        pay = item["payloads"][h]
                        try:
                            if h == "im":
                                p_sz = head_specs["im"]["patch_size"]
                                g_sz = max(p_sz * 2, (im_grid // p_sz) * p_sz)
                                emb, _ = _encode_im_payload(
                                    encoders["im"], pay, p_sz, g_sz, device
                                )
                                raw_embs["im"].append((b_i, emb.detach()))
                                if (
                                    item["has_pair_im"]
                                    and "im_next" in item["payloads"]
                                ):
                                    emb_next, _ = _encode_im_payload(
                                        encoders["im"],
                                        item["payloads"]["im_next"],
                                        p_sz,
                                        g_sz,
                                        device,
                                    )
                                    next_im_embs.append(
                                        (
                                            b_i,
                                            emb_next.detach(),
                                            float(item["dt_months"]),
                                        )
                                    )
                            elif h == "gen":
                                emb = _encode_gen_payload(
                                    encoders["gen"],
                                    pay,
                                    int(args.gen_seq_len),
                                    device,
                                    compiler=gen_compilers.get(str(item.get("cohort") or "")),
                                )
                                raw_embs["gen"].append((b_i, emb.detach()))
                            elif h in ("ehr_tab", "ehr_txt"):
                                emb = _encode_ehr_payload(
                                    encoders[h],
                                    pay,
                                    head_specs[h]["vocab_size"],
                                    64,
                                    device,
                                )
                                raw_embs[h].append((b_i, emb.detach()))
                        except Exception as exc:
                            if ep == 1 and step_idx == 1:
                                print(
                                    f"[WARN] Skipping malformed {h} sample for {item['subject_id']}: {exc}"
                                )

            opt.zero_grad()

            adapted_bank: dict[str, Any] = {}
            present_masks: dict[str, Any] = {}
            for h in active_heads:
                h_tensor = torch.zeros(B, latent_dim, device=device)
                mask = torch.zeros(B, dtype=torch.bool, device=device)
                if raw_embs[h]:
                    idxs = [idx for idx, _ in raw_embs[h]]
                    stacked = torch.stack([e for _, e in raw_embs[h]], dim=0)
                    if pre_align is not None:
                        stacked = pre_align.align_one(h, stacked)
                    proj_out = F.normalize(adapters[h](stacked), p=2, dim=-1)
                    for k_i, b_i in enumerate(idxs):
                        h_tensor[b_i] = proj_out[k_i]
                        mask[b_i] = True
                adapted_bank[h] = h_tensor
                present_masks[h] = mask

            valid_subjects = torch.zeros(B, dtype=torch.bool, device=device)
            for h in active_heads:
                valid_subjects = valid_subjects | present_masks[h]
            if not bool(valid_subjects.any()):
                continue

            z_fused = F.normalize(fusion(adapted_bank), p=2, dim=-1)
            z_t0 = latent_space.rollout_trajectory(z_fused, horizon_months=0.0)
            id_loss = F.mse_loss(z_t0[valid_subjects], z_fused[valid_subjects])

            # Subject-level cross-modal & modality-to-fused alignment (InfoNCE / cosine consistency)
            align_terms: list[Any] = []
            for h in active_heads:
                m = present_masks[h]
                if int(m.sum().item()) >= 2:
                    zh = adapted_bank[h][m]
                    zf = z_fused[m]
                    logits = (zh @ zf.T) / 0.1
                    targets = torch.arange(zh.shape[0], device=device)
                    align_terms.append(
                        0.5
                        * (
                            F.cross_entropy(logits, targets)
                            + F.cross_entropy(logits.T, targets)
                        )
                    )
                elif int(m.sum().item()) == 1:
                    align_terms.append(
                        1.0
                        - F.cosine_similarity(
                            adapted_bank[h][m], z_fused[m], dim=-1
                        ).mean()
                    )

            # Modality-dropout consistency when subjects have >=2 modalities present
            for b_i in range(B):
                avail_h = [
                    h for h in active_heads if bool(present_masks[h][b_i].item())
                ]
                if len(avail_h) >= 2:
                    keep_h = random.choice(avail_h)
                    single_bank = {
                        h: (
                            adapted_bank[h][b_i : b_i + 1]
                            if h == keep_h
                            else torch.zeros(1, latent_dim, device=device)
                        )
                        for h in active_heads
                    }
                    z_single = F.normalize(fusion(single_bank), p=2, dim=-1)
                    align_terms.append(
                        1.0
                        - F.cosine_similarity(
                            z_single, z_fused[b_i : b_i + 1], dim=-1
                        ).mean()
                    )

            align_loss = (
                torch.stack(align_terms).mean()
                if align_terms
                else torch.tensor(0.0, device=device)
            )

            # Longitudinal continuous-time dynamics loss on real follow-up scans (when present)
            dyn_terms: list[Any] = []
            for b_i, raw_next, dt_m in next_im_embs:
                next_in = raw_next.unsqueeze(0)
                if pre_align is not None:
                    next_in = pre_align.align_one("im", next_in)
                z_next_target = F.normalize(
                    adapters["im"](next_in), p=2, dim=-1
                )
                z_pred_next = latent_space.rollout_trajectory(
                    z_fused[b_i : b_i + 1], horizon_months=float(dt_m)
                )
                dyn_terms.append(F.mse_loss(z_pred_next, z_next_target))
                n_longitudinal_pairs += 1

            if dyn_terms:
                dyn_loss = torch.stack(dyn_terms).mean()
            else:
                # Smoothness regularizer when batch contains only cross-sectional scans
                z_12 = latent_space.rollout_trajectory(
                    z_fused[valid_subjects], horizon_months=12.0
                )
                dyn_loss = 0.05 * F.mse_loss(z_12, z_t0[valid_subjects])

            loss = id_loss + align_loss + dyn_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()

            running_loss += float(loss.detach().cpu().item())
            running_align += float(align_loss.detach().cpu().item())
            running_dyn += float(dyn_loss.detach().cpu().item())
            n_batches += 1

        if n_batches == 0:
            raise RuntimeError(
                "Zero valid batches were processed during Stage 2 epoch."
            )

        final_epoch_loss = running_loss / n_batches
        avg_align = running_align / n_batches
        avg_dyn = running_dyn / n_batches
        dt_ep = time.time() - t_ep
        print(
            f"[STAGE2] epoch={ep:02d}/{epochs:02d} | batches={n_batches} | "
            f"loss={final_epoch_loss:.5f} | align={avg_align:.5f} | dyn={avg_dyn:.5f} | "
            f"longitudinal_pairs={n_longitudinal_pairs} | {dt_ep:.1f}s"
        )

    ckpt_out = out_dir / "fusion_predictor.pt"
    torch.save(
        {
            "data_provenance": _stage_provenance(records),
            "schema_version": "1.1",
            "stage": "stage2_fusion_predictor",
            "modalities": list(active_heads),
            "latent_dim": latent_dim,
            "head_specs": head_specs,
            "loaded_sources": loaded_sources,
            "cohort_subjects": cohort_breakdown,
            "procrustes_align": (
                pre_align.state_dict() if pre_align is not None else None
            ),
            "procrustes_anchor": (
                pre_align.anchor if pre_align is not None else None
            ),
            "adapters": adapters.state_dict(),
            "fusion": fusion.state_dict(),
            "latent_space": latent_space.state_dict(),
            "final_loss": final_epoch_loss,
        },
        ckpt_out,
    )
    print(f"[EXPORT] Saved Stage 2 checkpoint -> {ckpt_out}")

    if not args.no_pages:
        _update_pages_feed(
            args.pages_out,
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mode": "stage2_real_tier3",
                "modalities": list(active_heads),
                "cohort_subjects": cohort_breakdown,
                "loaded_sources": loaded_sources,
                "epochs": epochs,
                "latent_dim": latent_dim,
                "stages": {
                    "stage2_fusion_predictor": {
                        "loss": final_epoch_loss,
                        "modalities": list(active_heads),
                        "num_subjects": len(usable_records),
                    }
                },
                "checkpoint": str(ckpt_out),
            },
        )
    return 0


def _build_sequence_cvae(
    modality: str, vocab_size: int, seq_len: int, jepa_dim: int, nuisance_dim: int = 16
) -> Any:
    """
    Resolve a repo-native sequence CVAE decoder from `mulbio.models.cvae_decoders` if available,
    otherwise build a symmetric Conditional Sequence/Tabular/Genomic VAE with `.forward_elbo(target, z_ref)`
    and `.sample(z_ref, u=u)` matching `ImagingLatentCVAE`'s interface.
    """
    import inspect

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    import mulbio.models.cvae_decoders as cvae_mod

    candidate_names = {
        "gen": ("GenomicLatentCVAE", "GenomicCVAE"),
        "ehr_tab": ("EHRLatentCVAE", "TabularLatentCVAE", "EHRTabularLatentCVAE"),
        "ehr_txt": ("EHRTextLatentCVAE", "TextLatentCVAE", "EHRLatentCVAE"),
    }.get(modality, ())

    for cls_name in candidate_names:
        cls_obj = getattr(cvae_mod, cls_name, None)
        if cls_obj is not None and inspect.isclass(cls_obj):
            try:
                sig = inspect.signature(cls_obj.__init__)
                kwargs: dict[str, Any] = {}
                for k, v in (
                    ("vocab_size", vocab_size),
                    ("seq_len", seq_len),
                    ("max_seq_len", seq_len),
                    ("jepa_dim", jepa_dim),
                    ("latent_dim", jepa_dim),
                    ("nuisance_dim", nuisance_dim),
                ):
                    if k in sig.parameters:
                        kwargs[k] = v
                inst = cls_obj(**kwargs)
                if hasattr(inst, "forward_elbo") and hasattr(inst, "sample"):
                    print(
                        f"[STAGE3-MODEL] Using repo decoder `mulbio.models.cvae_decoders.{cls_name}` for '{modality}'"
                    )
                    return inst
            except Exception as exc:
                print(
                    f"[WARN] Repo decoder `{cls_name}` init differed ({exc}); using symmetric ConditionalSequenceCVAE."
                )

    class _ELBOResult:
        def __init__(self, loss: Any, recon_loss: Any, kl_loss: Any) -> None:
            self.loss = loss
            self.recon_loss = recon_loss
            self.kl_loss = kl_loss

    class ConditionalSequenceCVAE(nn.Module):
        """
        Symmetric Stage-3 Conditional VAE decoder reconstructing front-end sequence inputs from
        fused JEPA latent `z_ref` + nuisance `u`:
          - `gen`: reconstructs normalized genomic positions + allele dosages (0/1/2 logits + MSE)
          - `ehr_tab`: reconstructs tabular concept token IDs + continuous lab/vital values + timestamps
          - `ehr_txt`: reconstructs clinical text token IDs + timestamps
        """

        def __init__(
            self, mod: str, v_size: int, s_len: int, z_dim: int, u_dim: int
        ) -> None:
            super().__init__()
            self.modality = mod
            self.vocab_size = max(8, int(v_size))
            self.seq_len = max(8, int(s_len))
            self.jepa_dim = int(z_dim)
            self.nuisance_dim = int(u_dim)
            hid = max(128, self.jepa_dim * 2)

            if mod == "gen":
                in_feat = 2  # [norm_position_delta, dosage]
            else:
                self.tok_emb = nn.Embedding(self.vocab_size, 32)
                in_feat = 32 + 2  # [token_emb, numeric_value, norm_time]

            # Posterior q(u | x, z_ref)
            self.post_conv = nn.Sequential(
                nn.Conv1d(in_feat, hid, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(hid, hid, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.post_fc = nn.Linear(hid + self.jepa_dim, self.nuisance_dim * 2)

            # Generator p(x | z_ref, u)
            self.seed_LEN = 16
            self.dec_fc = nn.Linear(
                self.jepa_dim + self.nuisance_dim, hid * self.seed_LEN
            )
            self.pos_queries = nn.Parameter(torch.randn(1, hid, self.seq_len) * 0.02)
            self.dec_net = nn.Sequential(
                nn.Conv1d(hid, hid, kernel_size=3, padding=1),
                nn.GELU(),
                nn.GroupNorm(8 if hid % 8 == 0 else 1, hid),
                nn.Conv1d(hid, hid, kernel_size=3, padding=1),
                nn.GELU(),
            )

            if mod == "gen":
                self.pos_head = nn.Conv1d(hid, 1, kernel_size=1)
                self.dosage_logits_head = nn.Conv1d(
                    hid, 3, kernel_size=1
                )  # 0, 1, 2 dosage classes
            else:
                self.code_head = nn.Conv1d(hid, self.vocab_size, kernel_size=1)
                self.val_head = nn.Conv1d(hid, 1, kernel_size=1)
                self.time_head = nn.Conv1d(hid, 1, kernel_size=1)

        def _encode_posterior(
            self, target: dict[str, Any], z_ref: Any
        ) -> tuple[Any, Any]:
            if self.modality == "gen":
                pos_norm = target["pos_norm"].unsqueeze(1)  # (B, 1, L)
                dos_norm = (target["dosages"] / 2.0).unsqueeze(1)  # (B, 1, L)
                x_in = torch.cat([pos_norm, dos_norm], dim=1)
            else:
                emb = self.tok_emb(target["codes"]).transpose(1, 2)  # (B, 32, L)
                vals = target["values"].unsqueeze(1)
                tms = target["times_norm"].unsqueeze(1)
                x_in = torch.cat([emb, vals, tms], dim=1)

            h = self.post_conv(x_in).squeeze(-1)
            stats = self.post_fc(torch.cat([h, z_ref], dim=-1))
            mu, logvar = stats.chunk(2, dim=-1)
            logvar = logvar.clamp(-10.0, 6.0)
            return mu, logvar

        def _decode(self, z_ref: Any, u: Any) -> dict[str, Any]:
            B = z_ref.shape[0]
            h = self.dec_fc(torch.cat([z_ref, u], dim=-1)).view(B, -1, self.seed_LEN)
            h = (
                F.interpolate(h, size=self.seq_len, mode="linear", align_corners=False)
                + self.pos_queries
            )
            h = self.dec_net(h)
            if self.modality == "gen":
                pos_pred = torch.sigmoid(self.pos_head(h).squeeze(1))
                dos_logits = self.dosage_logits_head(h)  # (B, 3, L)
                probs = F.softmax(dos_logits, dim=1)
                expected_dos = probs[:, 1, :] + 2.0 * probs[:, 2, :]
                return {
                    "pos_norm": pos_pred,
                    "dosage_logits": dos_logits,
                    "dosages": expected_dos,
                }
            code_logits = self.code_head(h)  # (B, V, L)
            val_pred = self.val_head(h).squeeze(1)
            time_pred = torch.sigmoid(self.time_head(h).squeeze(1))
            return {
                "code_logits": code_logits,
                "values": val_pred,
                "times_norm": time_pred,
            }

        def forward_elbo(
            self, target: dict[str, Any], z_ref: Any, kl_weight: float = 0.01
        ) -> Any:
            mu, logvar = self._encode_posterior(target, z_ref)
            std = torch.exp(0.5 * logvar)
            u = mu + std * torch.randn_like(std)
            dec = self._decode(z_ref, u)

            if self.modality == "gen":
                pos_loss = F.mse_loss(dec["pos_norm"], target["pos_norm"])
                dos_targets = target["dosages"].round().clamp(0, 2).long()
                dos_ce = F.cross_entropy(dec["dosage_logits"], dos_targets)
                dos_mse = F.mse_loss(dec["dosages"], target["dosages"])
                recon_loss = pos_loss + dos_ce + 0.5 * dos_mse
            else:
                ce_loss = F.cross_entropy(
                    dec["code_logits"], target["codes"], ignore_index=0
                )
                valid_mask = (target["codes"] > 0).float()
                denom = valid_mask.sum().clamp_min(1.0)
                val_mse = (
                    ((dec["values"] - target["values"]) ** 2) * valid_mask
                ).sum() / denom
                time_mse = (
                    ((dec["times_norm"] - target["times_norm"]) ** 2) * valid_mask
                ).sum() / denom
                recon_loss = (
                    ce_loss
                    + (0.5 * val_mse if self.modality == "ehr_tab" else 0.05 * val_mse)
                    + 0.25 * time_mse
                )

            kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            total = recon_loss + kl_weight * kl_loss
            return _ELBOResult(total, recon_loss, kl_loss)

        def sample(self, z_ref: Any, u: Any | None = None) -> Any:
            if u is None:
                u = torch.zeros(
                    z_ref.shape[0],
                    self.nuisance_dim,
                    device=z_ref.device,
                    dtype=z_ref.dtype,
                )
            dec = self._decode(z_ref, u)
            if self.modality == "gen":
                return torch.stack([dec["pos_norm"], dec["dosages"] / 2.0], dim=1)
            probs = F.softmax(dec["code_logits"], dim=1)
            return torch.cat(
                [probs, dec["values"].unsqueeze(1), dec["times_norm"].unsqueeze(1)],
                dim=1,
            )

    return ConditionalSequenceCVAE(
        modality, vocab_size, seq_len, jepa_dim, nuisance_dim
    )


def _prepare_gen_decoder_target(
    payload: Any, seq_len: int, device: Any
) -> tuple[dict[str, Any], Any, Any]:
    import torch

    if isinstance(payload, dict):
        if "positions" in payload and "dosages" in payload:
            pos = payload["positions"].long().view(-1)
            dos = payload["dosages"].float().view(-1)
        elif "common_positions" in payload and "common_dosages" in payload:
            pos = payload["common_positions"].long().view(-1)
            dos = payload["common_dosages"].float().view(-1)
        else:
            raise KeyError(f"Unrecognized genomic tensor keys: {list(payload.keys())}")
    else:
        raise TypeError("Expected dict payload for genomic tensor")

    pos = pos[:seq_len]
    dos = dos[:seq_len].clamp(0.0, 2.0)
    if pos.numel() < seq_len:
        pad_n = seq_len - pos.numel()
        last_p = int(pos[-1].item()) if pos.numel() > 0 else 0
        pos = torch.cat([pos, last_p + torch.arange(1, pad_n + 1, dtype=torch.long)])
        dos = torch.cat([dos, torch.zeros(pad_n, dtype=torch.float32)])

    p_min = float(pos.min().item())
    p_max = float(pos.max().item())
    pos_norm = ((pos.float() - p_min) / max(1.0, p_max - p_min)).clamp(0.0, 1.0)
    target = {"pos_norm": pos_norm.to(device), "dosages": dos.to(device)}
    return target, pos.to(device), dos.to(device)


def _prepare_ehr_decoder_target(
    payload: Any, vocab_size: int, seq_len: int, device: Any
) -> tuple[dict[str, Any], Any, Any, Any]:
    import torch

    codes = None
    vals = None
    times = None
    if isinstance(payload, dict):
        for ck in ("codes", "concept_ids", "token_ids", "input_ids", "tokens"):
            if ck in payload and hasattr(payload[ck], "shape"):
                codes = payload[ck].long().view(-1)
                break
        for vk in ("values", "numeric_values", "vals", "weights"):
            if vk in payload and hasattr(payload[vk], "shape"):
                vals = payload[vk].float().view(-1)
                break
        for tk in ("times", "timestamps", "hours", "days_from_t0", "time_delta"):
            if (
                tk in payload
                and hasattr(payload[tk], "shape")
                and payload[tk].ndim >= 1
            ):
                times = payload[tk].float().view(-1)
                break
    elif hasattr(payload, "shape"):
        codes = payload.long().view(-1)

    if codes is None or codes.numel() == 0:
        raise KeyError("No valid EHR token/code tensor found")

    n = min(seq_len, int(codes.numel()))
    codes = (codes[:n].abs() % max(2, vocab_size - 1)) + 1
    vals = (
        vals[:n]
        if (vals is not None and vals.numel() >= n)
        else torch.zeros(n, dtype=torch.float32)
    )
    vals = vals.clamp(-10.0, 10.0)
    times = (
        times[:n]
        if (times is not None and times.numel() >= n)
        else torch.linspace(0.0, 24.0, n)
    )

    if n < seq_len:
        pad = seq_len - n
        codes = torch.cat([codes, torch.zeros(pad, dtype=torch.long)])
        vals = torch.cat([vals, torch.zeros(pad, dtype=torch.float32)])
        last_t = float(times[-1].item()) if n > 0 else 0.0
        times = torch.cat([times, torch.full((pad,), last_t, dtype=torch.float32)])

    t_min = float(times.min().item())
    t_max = float(times.max().item())
    times_norm = ((times - t_min) / max(1.0, t_max - t_min)).clamp(0.0, 1.0)
    target = {
        "codes": codes.to(device),
        "values": vals.to(device),
        "times_norm": times_norm.to(device),
    }
    return target, codes.to(device), vals.to(device), times.to(device)


def run_stage3_only(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mulbio-submit --stage3-only",
        description="Symmetrical Stage 3 Generative Decoders: reconstructs EVERY active front-end modality from fused latents.",
    )
    parser.add_argument(
        "--fusion-ckpt",
        type=Path,
        required=True,
        help="Path to Stage 2 fusion_predictor.pt or mulbio_unified.pt",
    )
    parser.add_argument(
        "--modalities",
        nargs="*",
        default=None,
        help="Optional subset of modalities to train decoders for (default: all active modalities in Stage 2 checkpoint).",
    )
    parser.add_argument(
        "--head-ckpts",
        nargs="*",
        default=[],
        help="Optional explicit <head>=<path> overrides.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="*",
        default=None,
        help="Optional subset of cohorts under datasets/.",
    )
    parser.add_argument(
        "--max-subjects-per-cohort",
        type=int,
        default=0,
        help="0 = load all Tier-3 subjects.",
    )
    parser.add_argument(
        "--base-grid",
        type=int,
        default=128,
        help=(
            "3D spatial resolution for the `im` CVAE decoder. Defaults to 128, the "
            "resolution the ETL stores, so no detail is discarded unless asked for. "
            "Over a 192 mm field of view: 128 -> 1.5 mm/voxel (3 mm Nyquist, resolves "
            "cortex), 64 -> 3 mm (6 mm, loses cortical thickness), 32 -> 6 mm (12 mm, "
            "loses sulcal folding too, keeping 1.6%% of voxels). Lower it only when "
            "VRAM forces it; the decoder cannot recover what the grid cannot represent."
        ),
    )
    parser.add_argument(
        "--gen-seq-len",
        type=int,
        default=256,
        help="Genomic sequence window reconstructed by `gen` decoder.",
    )
    parser.add_argument(
        "--ehr-seq-len",
        type=int,
        default=64,
        help="Event/token window reconstructed by `ehr_*` decoders.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("checkpoints/decoders_stage3")
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--pages-out", type=Path, default=Path("docs/mlflow_metrics.json")
    )
    parser.add_argument("--no-pages", action="store_true")
    # Backwards-compatibility aliases
    parser.add_argument("--im-ckpt", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-volumes", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="JSON file setting any of the arguments above. Explicit flags win over it.",
    )
    argv = _apply_stage_config(parser, list(argv), stage="3")
    args = parser.parse_args(argv)

    import random

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    for _p in (REPO_ROOT / "src", REPO_ROOT):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    from mulbio.models.cvae_decoders import ImagingLatentCVAE
    from mulbio.models.ehr_jepa import EHRJEPA
    from mulbio.models.fusion import ModalityFusionBlock
    from mulbio.models.genomic_jepa import GenomicJEPA
    from mulbio.models.imaging_jepa import ImagingJEPA
    from mulbio.models.latent_space import SharedLatentSpace
    from mulbio.models.procrustes_align import ProcrustesPreAlign

    if not args.fusion_ckpt.is_file():
        raise FileNotFoundError(
            f"Stage 2 fusion checkpoint not found: {args.fusion_ckpt}"
        )

    _ensure_src_path()
    from mulbio.device import configure_backend, resolve_device

    device = resolve_device(args.device)
    configure_backend(device)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(args.fusion_ckpt, map_location="cpu", weights_only=False)
    if (
        not isinstance(bundle, dict)
        or "fusion" not in bundle
        or "latent_space" not in bundle
    ):
        raise ValueError(f"Invalid Stage 2 checkpoint format in {args.fusion_ckpt}")

    latent_dim = int(bundle.get("latent_dim", args.latent_dim))
    fusion_mods = tuple(bundle.get("modalities") or bundle.get("heads") or ("im",))
    target_mods = tuple(
        m for m in (args.modalities or fusion_mods) if m in KNOWN_JEPA_HEADS
    )
    if not target_mods:
        raise ValueError(
            f"No valid modalities selected for Stage 3 decoding (got {args.modalities})."
        )

    # 0.5 Restore optional Stage 1.5 Procrustes pre-alignment stored in Stage 2 bundle
    pre_align_s3: ProcrustesPreAlign | None = None
    if isinstance(bundle.get("procrustes_align"), dict):
        pre_align_s3 = (
            ProcrustesPreAlign.from_state_dict(
                bundle["procrustes_align"],
                anchor=bundle.get("procrustes_anchor"),
            )
            .to(device)
            .eval()
        )
        print(
            f"[STAGE3] Restored Stage 1.5 Procrustes pre-alignment from {args.fusion_ckpt} "
            f"(anchor={pre_align_s3.anchor}, modalities={list(pre_align_s3.modalities)})"
        )

    # 1. Restore frozen Stage 2 Fusion + Continuous-Time SharedLatentSpace
    fusion = ModalityFusionBlock(
        modalities=fusion_mods, latent_dim=latent_dim, num_heads=4
    ).to(device)
    latent_space = SharedLatentSpace(
        genomic_dim=latent_dim,
        imaging_dim=latent_dim,
        ehr_dim=latent_dim,
        shared_dim=latent_dim,
    ).to(device)
    _load_state_dict_lenient(fusion, bundle["fusion"], f"fusion <- {args.fusion_ckpt}")
    _load_state_dict_lenient(
        latent_space, bundle["latent_space"], f"latent_space <- {args.fusion_ckpt}"
    )
    fusion.eval()
    latent_space.eval()
    for p in list(fusion.parameters()) + list(latent_space.parameters()):
        p.requires_grad_(False)

    # 2. Restore frozen Stage 1 JEPA encoders + Stage 2 adapters for every modality in fusion_mods
    explicit_overrides: dict[str, Path] = {}
    if args.im_ckpt is not None:
        explicit_overrides["im"] = args.im_ckpt
    for spec in args.head_ckpts:
        if "=" in spec:
            k, v = spec.split("=", 1)
            explicit_overrides[k.strip()] = Path(v.strip())

    discovered_heads = discover_trained_jepa_heads(CHECKPOINTS_DIR)
    encoders: dict[str, nn.Module] = {}
    # Rebound per trunk (ImagingJEPA / GenomicJEPA / EHRJEPA), so the base type
    # is declared up front rather than inferred from whichever branch came first.
    enc: nn.Module
    head_specs: dict[str, dict[str, int]] = {}
    adapters = nn.ModuleDict()
    resolved_ckpts: dict[str, str] = {}

    for h in fusion_mods:
        ckpt_p: Path | None = explicit_overrides.get(h)
        if ckpt_p is None:
            for cand in (bundle.get("loaded_sources") or {}).get(h) or []:
                if Path(cand).is_file():
                    ckpt_p = Path(cand)
                    break
        if (
            ckpt_p is None
            and "jepa_encoders" in bundle
            and h in (bundle.get("jepa_encoders") or {})
        ):
            ckpt_p = args.fusion_ckpt
        if ckpt_p is None and discovered_heads.get(h):
            ckpt_p = discovered_heads[h][-1]

        if ckpt_p is None or not ckpt_p.is_file():
            print(
                f"[WARN] Could not locate Stage 1 checkpoint for '{h}'; skipping '{h}' encoder."
            )
            continue

        raw_h = load_checkpoint_any(ckpt_p)
        sd_h = _extract_head_state_dict(raw_h, h)
        if sd_h is None:
            continue
        arch = _infer_jepa_arch_from_state_dict(sd_h, h, fallback_dim=latent_dim)
        if h == "im":
            enc = ImagingJEPA(
                in_channels=arch["in_channels"],
                patch_size=arch["patch_size"],
                embed_dim=arch["embed_dim"],
                num_heads=arch["num_heads"],
                depth=arch["depth"],
            ).to(device)
        elif h == "gen":
            enc = GenomicJEPA(
                embed_dim=arch["embed_dim"],
                block_size=16,
                num_heads=arch["num_heads"],
                depth=arch["depth"],
                predictor_depth=arch["predictor_depth"],
                vocab_size=arch["vocab_size"],
                ntv3_dim=arch.get("ntv3_dim", 16),
                num_window_set_queries=arch.get("num_window_set_queries", 4),
                num_global_set_tokens=arch.get("num_global_set_tokens", 8),
            ).to(device)
        else:
            enc = EHRJEPA(
                vocab_size=arch["vocab_size"],
                embed_dim=arch["embed_dim"],
                num_heads=arch["num_heads"],
                depth=arch["depth"],
            ).to(device)

        _load_state_dict_lenient(enc, sd_h, f"{h}_encoder <- {ckpt_p}")
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        encoders[h] = enc
        head_specs[h] = arch
        resolved_ckpts[h] = str(ckpt_p)

        if "adapters" in bundle and any(
            k.startswith(f"{h}.") for k in bundle["adapters"].keys()
        ):
            in_d = int(arch["embed_dim"])
            ad = nn.Sequential(
                nn.LayerNorm(in_d),
                nn.Linear(in_d, latent_dim),
                nn.GELU(),
                nn.Linear(latent_dim, latent_dim),
            ).to(device)
            sub_sd = {
                k[len(h) + 1 :]: v
                for k, v in bundle["adapters"].items()
                if k.startswith(f"{h}.")
            }
            ad.load_state_dict(sub_sd, strict=False)
            ad.eval()
            for p in ad.parameters():
                p.requires_grad_(False)
            if pre_align_s3 is not None and h in pre_align_s3.modalities:
                wrapped = nn.Sequential(
                    pre_align_s3.as_modality_layer(h).to(device), ad
                )
                wrapped.eval()
                adapters[h] = wrapped
            else:
                adapters[h] = ad

    # 3. Index real Tier-3 subjects across datasets/*/3_tensor
    max_subj = int(args.max_subjects_per_cohort) or int(args.max_volumes)
    records = _index_tier3_subjects(
        DATA_DIR, cohorts=args.cohorts, max_subjects_per_cohort=max_subj
    )
    if not records:
        raise FileNotFoundError(
            f"No Tier-3 subject folders found under {DATA_DIR}/*/3_tensor."
        )

    mod_counts = {
        h: sum(1 for r in records if h in r["files"])
        for h in target_mods
        if h in encoders
    }
    print(
        f"[STAGE3-DATA] Indexed {len(records)} real Tier-3 subjects across {DATA_DIR}: {mod_counts}"
    )

    active_dec_mods = tuple(h for h, cnt in mod_counts.items() if cnt > 0)
    dropped = [h for h in target_mods if h not in active_dec_mods]
    if dropped:
        print(
            f"[STAGE3-DATA] Skipping decoder(s) for {dropped} (0 real Tier-3 tensors or missing Stage 1 encoder)."
        )
    if not active_dec_mods:
        raise RuntimeError(
            f"None of target modalities {target_mods} have both a Stage 1 checkpoint and Tier-3 data."
        )

    usable_records = [
        r for r in records if any(h in r["files"] for h in active_dec_mods)
    ]
    cohort_counts: dict[str, int] = {}
    for r in usable_records:
        cohort_counts[r["cohort"]] = cohort_counts.get(r["cohort"], 0) + 1

    # 4. Build one generative decoder per active input modality (front -> back symmetry)
    base_grid = int(args.base_grid)
    # Say what this resolution can and cannot resolve, before spending a GPU on it.
    _fov_mm = 192.0
    print(
        f"[STAGE 3] base_grid={base_grid}: {_fov_mm / base_grid:.2f} mm/voxel over a "
        f"{_fov_mm:.0f} mm field of view, so structure finer than "
        f"{2 * _fov_mm / base_grid:.1f} mm cannot be represented "
        f"({base_grid ** 3 / 128 ** 3:.1%} of the voxels the ETL stores)."
    )
    gen_seq_len = int(args.gen_seq_len)
    ehr_seq_len = int(args.ehr_seq_len)
    gen_compilers_s3 = _build_cohort_gen_compilers(usable_records, encoders.get("gen"))

    decoders = nn.ModuleDict()
    for h in active_dec_mods:
        if h == "im":
            decoders["im"] = ImagingLatentCVAE(
                spatial_dims=3,
                in_channels=int(head_specs["im"]["in_channels"]),
                base_grid=base_grid,
                jepa_dim=latent_dim,
                nuisance_dim=16,
                base_ch=16,
            ).to(device)
        elif h == "gen":
            decoders["gen"] = _build_sequence_cvae(
                "gen",
                int(head_specs["gen"]["vocab_size"]),
                gen_seq_len,
                latent_dim,
                nuisance_dim=16,
            ).to(device)
        elif h in ("ehr_tab", "ehr_txt"):
            decoders[h] = _build_sequence_cvae(
                h,
                int(head_specs[h]["vocab_size"]),
                ehr_seq_len,
                latent_dim,
                nuisance_dim=16,
            ).to(device)

    print(
        f"[STAGE3-MODELS] Instantiated symmetrical back-end generative decoders for {list(decoders.keys())} | "
        f"subjects={len(usable_records)} ({cohort_counts})"
    )

    class Tier3MultiModalDecoderDataset(Dataset):
        def __init__(self, subj_records: list[dict[str, Any]]) -> None:
            self.records = subj_records

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = self.records[idx]
            payloads: dict[str, Any] = {}
            for h in fusion_mods:
                paths = rec["files"].get(h, [])
                if paths and h in encoders:
                    chosen_p = random.choice(paths)
                    payloads[h] = torch.load(
                        chosen_p, map_location="cpu", weights_only=False
                    )
            return {
                "subject_id": rec["subject_id"],
                "cohort": rec["cohort"],
                "payloads": payloads,
            }

    def _collate_raw(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return items

    ds = Tier3MultiModalDecoderDataset(usable_records)
    bsz = min(max(1, int(args.batch_size)), len(ds))
    loader = DataLoader(
        ds,
        batch_size=bsz,
        shuffle=True,
        num_workers=max(0, int(args.num_workers)),
        collate_fn=_collate_raw,
        drop_last=False,
    )

    opt = torch.optim.AdamW(decoders.parameters(), lr=float(args.lr), weight_decay=1e-5)
    epochs = max(1, int(args.epochs))

    print(
        f"[STAGE3-TRAIN] Starting {epochs} epoch(s) x {len(loader)} batch(es)/epoch "
        f"(batch_size={bsz}, decoders={list(decoders.keys())}, device={device})"
    )

    per_mod_final_loss: dict[str, float] = {h: 0.0 for h in active_dec_mods}
    last_z_ref: Any = None

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        decoders.train()
        mod_loss_sums: dict[str, float] = {h: 0.0 for h in active_dec_mods}
        mod_step_counts: dict[str, int] = {h: 0 for h in active_dec_mods}
        total_loss_sum = 0.0
        n_batches = 0

        for step_i, batch_items in enumerate(loader, start=1):
            B = len(batch_items)
            front_bank: dict[str, Any] = {
                m: torch.zeros(B, latent_dim, device=device) for m in fusion_mods
            }
            im_targets: list[tuple[int, Any]] = []
            gen_targets: list[tuple[int, dict[str, Any]]] = []
            ehr_targets: dict[str, list[tuple[int, dict[str, Any]]]] = {
                "ehr_tab": [],
                "ehr_txt": [],
            }

            with torch.no_grad():
                for b_i, item in enumerate(batch_items):
                    pays = item["payloads"]
                    for h, pay in pays.items():
                        try:
                            if h == "im":
                                p_sz = int(head_specs["im"]["patch_size"])
                                enc_g = (max(base_grid, p_sz * 4) // p_sz) * p_sz
                                vol_raw = (
                                    pay["volume"]
                                    if isinstance(pay, dict) and "volume" in pay
                                    else pay
                                ).float()
                                if vol_raw.ndim == 3:
                                    vol_raw = vol_raw.unsqueeze(0).unsqueeze(0)
                                elif vol_raw.ndim == 4:
                                    vol_raw = vol_raw.unsqueeze(0)
                                vmin = float(vol_raw.min().item())
                                vmax = float(vol_raw.max().item())
                                if vmax > vmin:
                                    vol_raw = (vol_raw - vmin) / (vmax - vmin)
                                emb, _ = _encode_im_payload(
                                    encoders["im"],
                                    {"volume": vol_raw.squeeze(0)},
                                    p_sz,
                                    enc_g,
                                    device,
                                )
                                if "im" in adapters:
                                    emb = F.normalize(
                                        adapters["im"](emb.unsqueeze(0)).squeeze(0),
                                        p=2,
                                        dim=-1,
                                    )
                                front_bank["im"][b_i] = emb
                                if "im" in decoders:
                                    v_cvae = (
                                        F.interpolate(
                                            vol_raw,
                                            size=(base_grid, base_grid, base_grid),
                                            mode="trilinear",
                                            align_corners=False,
                                        )
                                        .squeeze(0)
                                        .to(device)
                                    )
                                    im_targets.append((b_i, v_cvae))

                            elif h == "gen":
                                t_dict, _pos_t, _dos_t = _prepare_gen_decoder_target(
                                    pay, gen_seq_len, device
                                )
                                emb = _encode_gen_payload(
                                    encoders["gen"],
                                    pay,
                                    gen_seq_len,
                                    device,
                                    compiler=gen_compilers_s3.get(str(item.get("cohort") or "")),
                                )
                                if "gen" in adapters:
                                    emb = F.normalize(
                                        adapters["gen"](emb.unsqueeze(0)).squeeze(0),
                                        p=2,
                                        dim=-1,
                                    )
                                front_bank["gen"][b_i] = emb
                                if "gen" in decoders:
                                    gen_targets.append((b_i, t_dict))

                            elif h in ("ehr_tab", "ehr_txt"):
                                v_sz = int(head_specs[h]["vocab_size"])
                                t_dict, c_t, v_t, tm_t = _prepare_ehr_decoder_target(
                                    pay, v_sz, ehr_seq_len, device
                                )
                                out_e = cast(Any, encoders[h]).forward_jepa(
                                    c_t.unsqueeze(0),
                                    v_t.unsqueeze(0),
                                    tm_t.unsqueeze(0),
                                    forecast_horizon_ratio=0.25,
                                )
                                emb = out_e.pooled_embedding.squeeze(0)
                                if h in adapters:
                                    emb = F.normalize(
                                        adapters[h](emb.unsqueeze(0)).squeeze(0),
                                        p=2,
                                        dim=-1,
                                    )
                                front_bank[h][b_i] = emb
                                if h in decoders:
                                    ehr_targets[h].append((b_i, t_dict))
                        except Exception as exc:
                            if ep == 1 and step_i == 1:
                                print(
                                    f"[WARN] Skipping malformed '{h}' sample for {item['subject_id']}: {exc}"
                                )

                z_fused = F.normalize(fusion(front_bank), p=2, dim=-1)
                last_z_ref = z_fused

            opt.zero_grad()
            batch_losses: list[Any] = []

            if "im" in decoders and im_targets:
                idxs = [i for i, _ in im_targets]
                v_stack = torch.stack([v for _, v in im_targets], dim=0)
                c_out = cast(Any, decoders["im"]).forward_elbo(v_stack, z_fused[idxs])
                batch_losses.append(c_out.loss)
                mod_loss_sums["im"] += float(c_out.loss.detach().cpu().item())
                mod_step_counts["im"] += 1

            if "gen" in decoders and gen_targets:
                idxs = [i for i, _ in gen_targets]
                g_stack = {
                    k: torch.stack([td[k] for _, td in gen_targets], dim=0)
                    for k in ("pos_norm", "dosages")
                }
                g_out = cast(Any, decoders["gen"]).forward_elbo(g_stack, z_fused[idxs])
                batch_losses.append(g_out.loss)
                mod_loss_sums["gen"] += float(g_out.loss.detach().cpu().item())
                mod_step_counts["gen"] += 1

            for eh in ("ehr_tab", "ehr_txt"):
                if eh in decoders and ehr_targets[eh]:
                    idxs = [i for i, _ in ehr_targets[eh]]
                    e_stack = {
                        k: torch.stack([td[k] for _, td in ehr_targets[eh]], dim=0)
                        for k in ("codes", "values", "times_norm")
                    }
                    e_out = cast(Any, decoders[eh]).forward_elbo(e_stack, z_fused[idxs])
                    batch_losses.append(e_out.loss)
                    mod_loss_sums[eh] += float(e_out.loss.detach().cpu().item())
                    mod_step_counts[eh] += 1

            if not batch_losses:
                continue

            loss = torch.stack(batch_losses).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoders.parameters(), 1.0)
            opt.step()

            total_loss_sum += float(loss.detach().cpu().item())
            n_batches += 1

        for h in active_dec_mods:
            if mod_step_counts[h] > 0:
                per_mod_final_loss[h] = mod_loss_sums[h] / mod_step_counts[h]

        breakdown_str = " | ".join(
            f"{h}_elbo={per_mod_final_loss[h]:.5f}" for h in active_dec_mods
        )
        print(
            f"[STAGE3] epoch={ep:02d}/{epochs:02d} | batches={n_batches} | "
            f"total={total_loss_sum / max(1, n_batches):.5f} | {breakdown_str} | {time.time() - t_ep:.1f}s"
        )

    # 5. Run `age + 0` (horizon_months=0.0) generative identity check across EVERY active back-end decoder
    decoders.eval()
    age0_mse_by_mod: dict[str, float] = {}
    with torch.no_grad():
        assert last_z_ref is not None
        z_base = F.normalize(last_z_ref, p=2, dim=-1)
        z_age0 = latent_space.rollout_trajectory(z_base, horizon_months=0.0)
        latent_age0_diff = float((z_age0 - z_base).abs().max().item())
        u_fixed = torch.zeros(z_base.shape[0], 16, device=device)

        for h in active_dec_mods:
            recon_t0 = cast(Any, decoders[h]).sample(z_base, u=u_fixed)
            recon_age0 = cast(Any, decoders[h]).sample(z_age0, u=u_fixed)
            age0_mse_by_mod[h] = float(F.mse_loss(recon_age0, recon_t0).cpu().item())
            # Save individual per-modality decoder artifact (`cvae_<head>.pt`)
            single_path = out_dir / f"cvae_{h}.pt"
            torch.save(
                {
                    "schema_version": "1.2",
                    "stage": f"stage3_cvae_{h}",
                    "modality": h,
                    "fusion_checkpoint": str(args.fusion_ckpt),
                    "encoder_checkpoint": resolved_ckpts.get(h, ""),
                    "latent_dim": latent_dim,
                    "state_dict": decoders[h].state_dict(),
                    "elbo_loss": per_mod_final_loss[h],
                    "age_plus_0_identity_mse": age0_mse_by_mod[h],
                },
                single_path,
            )

    bundle_out = out_dir / "decoders_stage3.pt"
    torch.save(
        {
            "schema_version": "1.2",
            "stage": "stage3_multimodal_decoders",
            "modalities": list(active_dec_mods),
            "fusion_checkpoint": str(args.fusion_ckpt),
            "encoder_checkpoints": resolved_ckpts,
            "cohort_subjects": cohort_counts,
            "latent_dim": latent_dim,
            "base_grid": base_grid,
            "gen_seq_len": gen_seq_len,
            "ehr_seq_len": ehr_seq_len,
            "decoders": {h: decoders[h].state_dict() for h in active_dec_mods},
            "elbo_losses": per_mod_final_loss,
            "latent_age_plus_0_max_diff": latent_age0_diff,
            "age_plus_0_identity_mse_by_modality": age0_mse_by_mod,
        },
        bundle_out,
    )
    print(
        f"[EXPORT] Saved Stage 3 multi-modal decoders -> {bundle_out} (+ cvae_<mod>.pt for {list(active_dec_mods)}) | "
        f"latent age+0 max_diff={latent_age0_diff:.2e} | age+0 MSE={age0_mse_by_mod}"
    )

    if not args.no_pages:
        _update_pages_feed(
            args.pages_out,
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "mode": "stage3_multimodal_decoders",
                "modalities": list(active_dec_mods),
                "fusion_checkpoint": str(args.fusion_ckpt),
                "cohort_subjects": cohort_counts,
                "epochs": epochs,
                "latent_dim": latent_dim,
                "stages": {
                    "stage3_decoders": {
                        "elbo_losses": per_mod_final_loss,
                        "num_subjects": len(usable_records),
                        "latent_age_plus_0_max_diff": latent_age0_diff,
                        "age_plus_0_identity_mse": age0_mse_by_mod,
                    }
                },
                "checkpoint": str(bundle_out),
            },
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in ("-h", "--help"):
        print(
            "usage: mulbio-submit [--stage2-only ... | --stage3-only ...]\n\n"
            "Interactive detached (`nohup`) job launcher & live PGID tracker for MulBio\n"
            "dataset downloads (with pre-detach credential entry), preprocessing,\n"
            "tensorization, and Stages 1-3 training."
        )
        return 0
    if args_list and args_list[0] == "--stage2-only":
        return run_stage2_only(args_list[1:])
    if args_list and args_list[0] == "--stage3-only":
        return run_stage3_only(args_list[1:])

    while True:
        datasets = discover_datasets()
        configs = discover_configs()
        tracked_jobs, untracked_procs = load_tracked_jobs(max_history=35)

        running_submitted = [j for j in tracked_jobs if j.is_running]
        running_by_target: dict[str, list[TrackedJobStatus]] = {}
        for rj in running_submitted:
            running_by_target.setdefault(rj.target_key, []).append(rj)

        banners: list[str] = []
        if running_submitted:
            for rj in running_submitted[:3]:
                banners.append(
                    f"🟢 RUNNING: {rj.job_slug} (PID {rj.pid} | up {rj.etime} | "
                    f"CPU {rj.cpu_pct:.0f}% | RSS {rj.rss_mb:.0f} MB)"
                )
            if len(running_submitted) > 3:
                banners.append(
                    f"   ...and {len(running_submitted) - 3} more running job(s) (open Status below)."
                )
        else:
            banners.append("⚪ No previously submitted jobs are currently running.")

        top_options: list[MenuOption] = [
            MenuOption(
                label=(
                    f"Status & Manage Submitted Jobs  "
                    f"[{len(running_submitted)} RUNNING / {len(tracked_jobs)} in history"
                    f"{f' +{len(untracked_procs)} external' if untracked_procs else ''}]"
                ),
                value="__status__",
                detail="See which submitted jobs are running, tail logs live, or stop a job group.",
            ),
        ]

        for ds in datasets:
            scripts_label = (
                ", ".join(s.replace(".py", "") for s in ds.scripts) or "no scripts"
            )
            active_for_ds = running_by_target.get(f"ds:{ds.name}", [])
            run_badge = f"  [🟢 RUNNING: {len(active_for_ds)}]" if active_for_ds else ""
            est = DATASET_ESTIMATES.get(ds.name, "")
            top_options.append(
                MenuOption(
                    label=f"Dataset: {ds.name:<15} [{scripts_label}]{run_badge}",
                    value=f"ds:{ds.name}",
                    detail=(
                        f"1_raw={'ready' if ds.has_raw else 'empty'} | "
                        f"2_preprocessed={ds.tier2_subjects:,} subj | "
                        f"3_tensor={ds.tier3_subjects:,} subj"
                        + (f" | {est}" if est else "")
                        + (
                            f" | Active PID: {active_for_ds[0].pid}"
                            if active_for_ds
                            else ""
                        )
                    ),
                )
            )

        if TRAINER_SCRIPT.is_file() and configs:
            active_tr = running_by_target.get("__trainer__", [])
            tr_badge = f"  [🟢 RUNNING: {len(active_tr)}]" if active_tr else ""
            top_options.append(
                MenuOption(
                    label=f"Stage 1: Train JEPA Heads (`mulbio-train`)  [{len(configs)} config(s)]{tr_badge}",
                    value="__trainer__",
                    detail=STAGE_ESTIMATES["jepa_im"],
                )
            )

        active_fusion = running_by_target.get("__fusion__", [])
        fusion_badge = f"  [🟢 RUNNING: {len(active_fusion)}]" if active_fusion else ""
        detected_heads_main = list(discover_trained_jepa_heads(CHECKPOINTS_DIR).keys())
        detected_lbl = (
            ",".join(detected_heads_main) if detected_heads_main else "none found"
        )
        top_options.append(
            MenuOption(
                label=f"Stage 2: Train Fusion + Predictor (Load Checkpoints)  [{detected_lbl}]{fusion_badge}",
                value="__fusion__",
                detail=f"{STAGE_ESTIMATES['fusion_predictor']} | Detected checkpoints: {detected_lbl}",
            )
        )

        active_cvae = running_by_target.get("__cvae__", [])
        cvae_badge = f"  [🟢 RUNNING: {len(active_cvae)}]" if active_cvae else ""
        top_options.append(
            MenuOption(
                label=f"Stage 3: Train Multi-Modal Generative Decoders (All Active Inputs) + age+0{cvae_badge}",
                value="__cvae__",
                detail=STAGE_ESTIMATES["cvae_im"],
            )
        )
        top_options.append(MenuOption("Quit", "__quit__", "Exit launcher."))

        choice = select_menu(
            title="MulBio Detached Job Launcher & Tracker (nohup + logs/)",
            subtitle=f"Repo: {REPO_ROOT}   |   Data: {DATA_DIR.name}/   |   Logs: logs/",
            options=top_options,
            banner_lines=banners,
        )

        if choice == "__refresh__":
            continue
        if choice in (None, "__quit__"):
            return 0
        if choice == "__status__":
            manage_submitted_jobs_menu()
            continue

        job_spec: tuple[str, str, str] | None = None
        extra_env: dict[str, str] = {}
        if choice == "__trainer__":
            job_spec = build_trainer_workflow(configs)
        elif choice == "__fusion__":
            job_spec = build_fusion_or_cvae_workflow("fusion")
        elif choice == "__cvae__":
            job_spec = build_fusion_or_cvae_workflow("cvae")
        elif choice.startswith("ds:"):
            ds_name = choice.split(":", 1)[1]
            matched = next((d for d in datasets if d.name == ds_name), None)
            if matched is not None:
                ds_spec = build_dataset_workflow(matched)
                if ds_spec is not None:
                    job_spec = (ds_spec[0], ds_spec[1], ds_spec[2])
                    extra_env = ds_spec[3]

        if job_spec is None:
            continue

        job_slug, target_key, final_cmd = job_spec
        existing_same = running_by_target.get(target_key, [])
        warn_lines = (
            [
                f"⚠️ Warning: {len(existing_same)} job(s) already RUNNING for {target_key} (PID {existing_same[0].pid})."
            ]
            if existing_same
            else []
        )
        if extra_env:
            warn_lines.append(
                "🔒 Captured credentials ready in memory (passed via child process env; excluded from logs & argv)."
            )

        confirm = select_menu(
            title="Confirm Detached nohup Submission",
            subtitle=f"Command: {final_cmd}",
            options=[
                MenuOption(
                    label="🚀 Submit Detached Background Job Now",
                    value="submit",
                    detail=f"Logs will stream to logs/{job_slug}_<timestamp>.log",
                ),
                MenuOption(
                    label="🚀 Submit & Immediately `tail -f` the Log (Ctrl+C safe)",
                    value="submit_and_tail",
                    detail="Starts detached job, then attaches `tail -f` so you can watch startup.",
                ),
                MenuOption("← Cancel / Back to Main Menu", "cancel"),
            ],
            banner_lines=warn_lines,
        )
        if confirm not in ("submit", "submit_and_tail"):
            continue

        pid, log_path, latest_link = launch_detached_job(
            job_slug, target_key, final_cmd, extra_env=extra_env
        )
        rel_log = log_path.relative_to(REPO_ROOT)
        rel_latest = latest_link.relative_to(REPO_ROOT)

        print("\n" + "=" * 76)
        print(" Detached Job Submitted")
        print("=" * 76)
        print(f"  PID / PGID  : {pid}")
        print(f"  Command     : {final_cmd}")
        print(f"  Log file    : {rel_log}")
        print(f"  Latest link : {rel_latest}")
        print(f"  Cloud log   : {CLOUD_LOG_FILE.relative_to(REPO_ROOT)}")
        print("-" * 76)
        print(f"  Watch live  : tail -f {rel_latest}")
        print(
            "  Check status: mulbio-submit   (select 'Status & Manage Submitted Jobs')"
        )
        print(f"  Stop job    : kill -- -{pid}")
        print("=" * 76 + "\n")

        if confirm == "submit_and_tail":
            print(
                f"Attaching `tail -f {rel_log}` (Press Ctrl+C anytime; job PID {pid} keeps running)...\n"
            )
            try:
                subprocess.run(["tail", "-n", "+1", "-f", str(log_path)], check=False)
            except KeyboardInterrupt:
                print(
                    f"\nDetached from log view. Background job PID {pid} is still running."
                )
        return 0


if __name__ == "__main__":
    sys.exit(main())
