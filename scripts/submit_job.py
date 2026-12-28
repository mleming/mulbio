#!/usr/bin/env python3
"""
submit_job.py (or scripts/submit_job.py)

Interactive arrow-key terminal launcher & live status tracker for detached
(`nohup`-style) MulBio data preprocessing, tensorization, and training jobs.

Features:
  - Reconciles `logs/jobs_history.jsonl` against active OS process groups (`PGID`)
    so you can see which previously submitted jobs are currently RUNNING (with
    aggregated CPU% & RSS RAM across child `python3`/`pigz` processes) vs.
    DONE / FAILED / OOM-killed.
  - Inline `[RUNNING]` indicators on the main menu + interactive log tailing
    and clean process-group termination (`kill -- -<PGID>`).
  - Auto-discovers datasets under `data/*/` and configs under `configs/*.json`.

Usage:
    chmod +x submit_job.py
    ./submit_job.py
"""
from __future__ import annotations

import curses
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from typing import Any, Sequence


def resolve_repo_root() -> Path:
    here = Path(__file__).resolve().parent
    if (here / "data").is_dir():
        return here
    if (here.parent / "data").is_dir():
        return here.parent
    return Path.cwd()


REPO_ROOT = resolve_repo_root()
DATA_DIR = REPO_ROOT / "datasets"
CONFIGS_DIR = REPO_ROOT / "configs"
LOGS_DIR = REPO_ROOT / "logs"
HISTORY_FILE = LOGS_DIR / "jobs_history.jsonl"
TRAINER_SCRIPT = REPO_ROOT / "trainer.py"

VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
EXIT_CODE_RE = re.compile(r"\[EXIT\]\s+code=(-?\d+)")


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
    target_key: str        # e.g. "ds:mimic_iv", "ds:1000_genomes", or "trainer"
    submitted_utc: str
    command: str
    log_path: Path
    is_running: bool
    state_label: str       # e.g. "RUNNING", "DONE (0)", "OOM/KILLED (137)", "FAILED (1)"
    etime: str
    cpu_pct: float
    rss_mb: float
    active_cmd: str
    last_log_line: str


# ---------------------------------------------------------------------------
# Discovery & OS Process-Group Reconciliation
# ---------------------------------------------------------------------------
def _count_subdirs(directory: Path, max_count: int | None = None) -> int:
    count = 0
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False):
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
        if not sub.is_dir() or sub.name.startswith((".", "__")):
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


def discover_configs() -> list[Path]:
    if not CONFIGS_DIR.is_dir():
        return []
    return sorted(p for p in CONFIGS_DIR.rglob("*.json") if p.is_file() and not p.name.startswith("."))


def query_os_processes() -> list[ProcessSnapshot]:
    """Read live `(pid, pgid, etime, %cpu, rss, args)` table from `ps`."""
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
        if len(parts) < 6:
            continue
        if not (parts[0].isdigit() and parts[1].isdigit()):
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
    """Read last ~4 KB of `log_path` to extract `[EXIT] code=N` (if finished) and last status line."""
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

    lines = [ln.strip() for ln in tail_text.splitlines() if ln.strip() and not ln.startswith("---")]
    if not lines:
        return None, "(waiting for output...)"

    exit_code: int | None = None
    for ln in reversed(lines[-6:]):
        m = EXIT_CODE_RE.search(ln)
        if m:
            exit_code = int(m.group(1))
            break

    # Pick the most informative recent non-exit line as preview if available
    preview = lines[-1]
    if exit_code is not None and len(lines) >= 2 and EXIT_CODE_RE.search(lines[-1]):
        preview = lines[-2]
    return exit_code, preview[:95]


def _infer_target_key(job_slug: str, command: str) -> str:
    if job_slug.startswith("train_") or "trainer.py" in command:
        return "__trainer__"
    for ds in discover_datasets():
        if job_slug.startswith(f"{ds.name}_") or f"data.{ds.name}." in command or f"datasets/{ds.name}/" in command:
            return f"ds:{ds.name}"
    return "other"


def load_tracked_jobs(max_history: int = 30) -> tuple[list[TrackedJobStatus], list[ProcessSnapshot]]:
    """
    Reconcile `logs/jobs_history.jsonl` with active OS processes (`pgid == job_pid` or `pid == job_pid`).
    Returns `(tracked_jobs_newest_first, untracked_external_mulbio_processes)`.
    """
    os_procs = query_os_processes()
    by_pgid: dict[int, list[ProcessSnapshot]] = {}
    by_pid: dict[int, ProcessSnapshot] = {}
    for snap in os_procs:
        by_pgid.setdefault(snap.pgid, []).append(snap)
        by_pid[snap.pid] = snap

    raw_entries: list[dict[str, Any]] = []
    if HISTORY_FILE.is_file():
        try:
            for line in HISTORY_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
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

        # Match process group (`start_new_session=True` sets PGID == wrapper PID)
        group_members = list(by_pgid.get(job_pid, []))
        if not group_members and job_pid in by_pid:
            group_members = [by_pid[job_pid]]

        # Guard against PID recycling after days/weeks by checking log `[EXIT]` marker
        exit_code, last_line = _read_log_tail_info(log_path)
        is_alive = bool(group_members) and (exit_code is None)

        if is_alive:
            for gm in group_members:
                claimed_pids.add(gm.pid)
            total_cpu = sum(gm.cpu_pct for gm in group_members)
            total_rss = sum(gm.rss_mb for gm in group_members)
            leader = by_pid.get(job_pid, group_members[0])
            # Prefer showing the active python child command rather than `bash -c`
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

    # Sort so currently RUNNING jobs always appear at the top, preserving newest-first within each group
    tracked.sort(key=lambda j: (0 if j.is_running else 1))

    # Also detect any manually launched CLI jobs not submitted through `submit_job.py`
    my_pid = os.getpid()
    keywords = ("2_preprocess", "3_tensorize", "1_download", "trainer.py")
    untracked = [
        s for s in os_procs
        if s.pid != my_pid
        and s.pid not in claimed_pids
        and any(k in s.cmd for k in keywords)
        and "submit_job" not in s.cmd
        and "grep" not in s.cmd
    ]
    return tracked, untracked


def build_script_invocation(dataset_name: str, script_filename: str, extra_args: str) -> str:
    py = shlex.quote(sys.executable or "python3")
    stem = script_filename[:-3] if script_filename.endswith(".py") else script_filename
    if VALID_IDENT_RE.match(dataset_name) and VALID_IDENT_RE.match(stem):
        base_cmd = f"{py} -u -m data.{dataset_name}.{stem}"
    else:
        rel_path = Path("datasets") / dataset_name / script_filename
        base_cmd = f"{py} -u {shlex.quote(str(rel_path))}"

    extra = extra_args.strip()
    return f"{base_cmd} {extra}".strip() if extra else base_cmd


# ---------------------------------------------------------------------------
# Curses Arrow-Key UI (with clean TTY fallback)
# ---------------------------------------------------------------------------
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

        title_attr = (curses.color_pair(1) | curses.A_BOLD) if has_colors else curses.A_BOLD
        hint_attr = curses.color_pair(3) if has_colors else curses.A_DIM
        run_attr = (curses.color_pair(4) | curses.A_BOLD) if has_colors else curses.A_BOLD
        sel_attr = (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE

        stdscr.addnstr(1, 2, title, max(1, max_x - 4), title_attr)
        if subtitle:
            stdscr.addnstr(2, 2, subtitle, max(1, max_x - 4), curses.A_NORMAL)
        stdscr.addnstr(
            3, 2,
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
            stdscr.addnstr(max_y - 2, 2, f"Info: {current_detail}", max(1, max_x - 4), hint_attr)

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


def select_menu(
    title: str,
    options: Sequence[MenuOption],
    subtitle: str = "",
    banner_lines: Sequence[str] = (),
) -> str | None:
    if not options:
        return None
    if sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb":
        try:
            return curses.wrapper(_curses_select, title, subtitle, options, banner_lines)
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


def prompt_text(prompt_label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{prompt_label}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(0)
    return ans if ans else default


# ---------------------------------------------------------------------------
# Detached Background Submission (`nohup` + `logs/` Automation)
# ---------------------------------------------------------------------------
def launch_detached_job(job_slug: str, target_key: str, inner_command: str) -> tuple[int, Path, Path]:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    ts_tag = now_utc.strftime("%Y%m%d_%H%M%S")

    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_slug).strip("_")
    log_path = LOGS_DIR / f"{safe_slug}_{ts_tag}.log"
    latest_link = LOGS_DIR / f"{safe_slug}_latest.log"
    pid_path = LOGS_DIR / f"{safe_slug}_latest.pid"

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

    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            ["nohup", "bash", "-c", wrapped_bash],
            cwd=str(REPO_ROOT),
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
        "pid": proc.pid,
        "job_slug": safe_slug,
        "target_key": target_key,
        "command": inner_command,
        "log_file": str(log_path.relative_to(REPO_ROOT)),
    }
    with open(HISTORY_FILE, "a", encoding="utf-8") as hist_fh:
        hist_fh.write(json.dumps(history_entry) + "\n")

    return proc.pid, log_path, latest_link


# ---------------------------------------------------------------------------
# Interactive Submitted-Job Inspector & Workflow Builders
# ---------------------------------------------------------------------------
def manage_submitted_jobs_menu() -> None:
    """Interactive browser over previously submitted jobs showing live RUNNING vs FINISHED status."""
    while True:
        tracked, untracked = load_tracked_jobs(max_history=35)
        n_running = sum(1 for j in tracked if j.is_running)

        banners: list[str] = []
        if untracked:
            banners.append(
                f"Note: {len(untracked)} external CLI process(es) also running outside submit_job "
                f"(e.g. PID {untracked[0].pid}: {untracked[0].cmd[:55]})"
            )

        opts: list[MenuOption] = [
            MenuOption("↻ Refresh Live Process Status", "__refresh__", "Re-poll `ps` and log exit markers.")
        ]

        for idx, j in enumerate(tracked):
            sub_short = j.submitted_utc[:16].replace("T", " ") if j.submitted_utc else "unknown-time"
            if j.is_running:
                metrics = f"up {j.etime:>8} | CPU {j.cpu_pct:>5.1f}% | RSS {j.rss_mb:>6.0f} MB"
            else:
                metrics = f"submitted {sub_short} UTC"

            opts.append(
                MenuOption(
                    label=f"{j.state_label:<22} | PID {j.pid:<7} | {j.job_slug:<30} | {metrics}",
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
    """Action submenu for a single previously submitted job."""
    action_opts: list[MenuOption] = []
    if job.log_path.is_file():
        action_opts.append(
            MenuOption(
                label="📜 Print Last 40 Lines of Log",
                value="tail_40",
                detail=str(job.log_path.relative_to(REPO_ROOT)),
            )
        )
        action_opts.append(
            MenuOption(
                label="📡 Attach Live `tail -f` (Ctrl+C returns safely without stopping job)",
                value="tail_follow",
                detail=f"Stream {job.log_path.name} in real time.",
            )
        )
    if job.is_running:
        action_opts.append(
            MenuOption(
                label=f"🛑 Stop Running Job Group (SIGTERM -> kill -- -{job.pid})",
                value="kill_group",
                detail="Cleanly terminates wrapper bash + active Python/pigz child processes.",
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
        print(f"\nAttaching `tail -f {job.log_path.name}` (Press Ctrl+C anytime to return to menu)...\n")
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


def build_dataset_workflow(ds: DatasetInfo) -> tuple[str, str, str] | None:
    stage_opts: list[MenuOption] = []
    if "2_preprocess.py" in ds.scripts and "3_tensorize.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="2_preprocess  ──►  3_tensorize  (Chained: runs Step 3 only if Step 2 succeeds)",
                value="chain_2_3",
                detail="Full raw -> Tier-2 -> Tier-3 tensor pipeline in one submission.",
            )
        )
    if "2_preprocess.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="2_preprocess.py only  (1_raw -> 2_preprocessed)",
                value="2_preprocess.py",
                detail=f"Currently {ds.tier2_subjects:,} subject folder(s) in 2_preprocessed/.",
            )
        )
    if "3_tensorize.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="3_tensorize.py only   (2_preprocessed -> 3_tensor)",
                value="3_tensorize.py",
                detail=f"Currently {ds.tier3_subjects:,} subject folder(s) in 3_tensor/.",
            )
        )
    if "1_download.py" in ds.scripts:
        stage_opts.append(
            MenuOption(
                label="1_download.py only    (Download raw cohort archives -> 1_raw)",
                value="1_download.py",
                detail="Runs dataset download script into 1_raw/.",
            )
        )
    stage_opts.append(MenuOption(label="← Back", value="__back__"))

    stage = select_menu(
        title=f"Dataset: {ds.name} — Select Pipeline Stage",
        subtitle=f"Path: {ds.path.relative_to(REPO_ROOT)} | raw={'yes' if ds.has_raw else 'empty'} | "
                 f"tier2={ds.tier2_subjects:,} | tier3={ds.tier3_subjects:,}",
        options=stage_opts,
    )
    if stage in (None, "__back__", "__refresh__"):
        return None

    subj_presets = [
        MenuOption("All subjects (--max-subjects 0)", "0", "Process entire available cohort."),
        MenuOption("Smoke test: 5 subjects (--max-subjects 5)", "5", "Quick end-to-end verification."),
        MenuOption("Small batch: 50 subjects (--max-subjects 50)", "50", "Fast dev subset."),
        MenuOption("Medium batch: 200 subjects (--max-subjects 200)", "200", "Pilot cohort."),
        MenuOption("Large batch: 2,000 subjects (--max-subjects 2000)", "2000", "Mid-scale run."),
        MenuOption("Custom / Omit --max-subjects flag...", "__custom__", "Enter a custom integer or skip flag."),
    ]
    subj_choice = select_menu(
        title=f"{ds.name} ({stage}) — Subject Limit",
        subtitle="Choose how many subjects to process in this submission.",
        options=subj_presets,
    )
    if subj_choice in (None, "__refresh__"):
        return None

    flag_parts: list[str] = []
    if subj_choice == "__custom__":
        custom_n = prompt_text("Enter --max-subjects integer (leave blank to omit flag)", default="")
        if custom_n:
            flag_parts.append(f"--max-subjects {shlex.quote(custom_n)}")
    elif stage != "1_download.py":
        flag_parts.append(f"--max-subjects {subj_choice}")

    ow_choice = select_menu(
        title=f"{ds.name} ({stage}) — Existing Output Behavior",
        options=[
            MenuOption("Resume / Skip already completed subjects (Recommended)", "resume", "Omits --overwrite."),
            MenuOption("Overwrite existing outputs (--overwrite)", "overwrite", "Rebuilds all selected subjects."),
        ],
    )
    if ow_choice in (None, "__refresh__"):
        return None
    if ow_choice == "overwrite":
        flag_parts.append("--overwrite")

    extra_cli = prompt_text(
        "Optional extra CLI flags (press Enter for none, e.g. --snps-only or --min-free-gb 30)",
        default="",
    )
    if extra_cli:
        flag_parts.append(extra_cli)

    joined_flags = " ".join(flag_parts)
    target_key = f"ds:{ds.name}"

    if stage == "chain_2_3":
        cmd_2 = build_script_invocation(ds.name, "2_preprocess.py", joined_flags)
        cmd_3 = build_script_invocation(ds.name, "3_tensorize.py", joined_flags)
        return f"{ds.name}_2_preprocess_3_tensorize", target_key, f"{cmd_2} && {cmd_3}"
    return f"{ds.name}_{stage[:-3]}", target_key, build_script_invocation(ds.name, stage, joined_flags)


def build_trainer_workflow(configs: Sequence[Path]) -> tuple[str, str, str] | None:
    opts = [
        MenuOption(
            label=str(cfg.relative_to(REPO_ROOT)),
            value=str(cfg.relative_to(REPO_ROOT)),
            detail=f"Modified {datetime.fromtimestamp(cfg.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}",
        )
        for cfg in configs
    ]
    opts.append(MenuOption(label="← Back", value="__back__"))

    chosen_cfg = select_menu(
        title="Trainer (`trainer.py`) — Select Experiment Config",
        subtitle="Select a JSON configuration file from `configs/`.",
        options=opts,
    )
    if chosen_cfg in (None, "__back__", "__refresh__"):
        return None

    extra_cli = prompt_text("Optional extra trainer.py arguments (press Enter for none)", default="")
    py = shlex.quote(sys.executable or "python3")
    cmd = f"{py} -u trainer.py {shlex.quote(chosen_cfg)} {extra_cli}".strip()
    return f"train_{Path(chosen_cfg).stem}", "__trainer__", cmd


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    while True:
        datasets = discover_datasets()
        configs = discover_configs()
        tracked_jobs, untracked_procs = load_tracked_jobs(max_history=30)

        running_submitted = [j for j in tracked_jobs if j.is_running]
        running_by_target: dict[str, list[TrackedJobStatus]] = {}
        for rj in running_submitted:
            running_by_target.setdefault(rj.target_key, []).append(rj)

        # Live summary banner at top of main screen showing previously submitted jobs still running
        banners: list[str] = []
        if running_submitted:
            for rj in running_submitted[:3]:
                banners.append(
                    f"🟢 RUNNING: {rj.job_slug} (PID {rj.pid} | up {rj.etime} | "
                    f"CPU {rj.cpu_pct:.0f}% | RSS {rj.rss_mb:.0f} MB)"
                )
            if len(running_submitted) > 3:
                banners.append(f"   ...and {len(running_submitted) - 3} more running job(s) (open Status below).")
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
                detail="See which submitted jobs are currently running, tail logs live, or stop a job.",
            )
        ]

        for ds in datasets:
            scripts_label = ", ".join(s.replace(".py", "") for s in ds.scripts) or "no scripts"
            active_for_ds = running_by_target.get(f"ds:{ds.name}", [])
            run_badge = f"  [🟢 RUNNING: {len(active_for_ds)}]" if active_for_ds else ""
            top_options.append(
                MenuOption(
                    label=f"Dataset: {ds.name:<15} [{scripts_label}]{run_badge}",
                    value=f"ds:{ds.name}",
                    detail=(
                        f"1_raw={'ready' if ds.has_raw else 'empty'} | "
                        f"2_preprocessed={ds.tier2_subjects:,} subj | "
                        f"3_tensor={ds.tier3_subjects:,} subj"
                        + (f" | Active PID: {active_for_ds[0].pid}" if active_for_ds else "")
                    ),
                )
            )

        if TRAINER_SCRIPT.is_file() and configs:
            active_tr = running_by_target.get("__trainer__", [])
            tr_badge = f"  [🟢 RUNNING: {len(active_tr)}]" if active_tr else ""
            top_options.append(
                MenuOption(
                    label=f"Train JEPA Model (`trainer.py`)  [{len(configs)} config(s)]{tr_badge}",
                    value="__trainer__",
                    detail="Submit a detached GPU/CPU training experiment from configs/*.json.",
                )
            )

        top_options.append(MenuOption(label="Quit", value="__quit__", detail="Exit launcher."))

        choice = select_menu(
            title="MulBio Detached Job Launcher & Tracker (nohup + logs/)",
            subtitle=f"Repo: {REPO_ROOT}   |   Logs dir: {LOGS_DIR.relative_to(REPO_ROOT)}/",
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
        if choice == "__trainer__":
            job_spec = build_trainer_workflow(configs)
        elif choice.startswith("ds:"):
            ds_name = choice.split(":", 1)[1]
            matched = next((d for d in datasets if d.name == ds_name), None)
            if matched is not None:
                job_spec = build_dataset_workflow(matched)

        if job_spec is None:
            continue

        job_slug, target_key, final_cmd = job_spec
        existing_same = running_by_target.get(target_key, [])
        warn_lines = (
            [f"⚠️ Warning: {len(existing_same)} job(s) already RUNNING for {target_key} (PID {existing_same[0].pid})."]
            if existing_same
            else []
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
                MenuOption(label="← Cancel / Back to Main Menu", value="cancel"),
            ],
            banner_lines=warn_lines,
        )

        if confirm not in ("submit", "submit_and_tail"):
            continue

        pid, log_path, latest_link = launch_detached_job(job_slug, target_key, final_cmd)
        rel_log = log_path.relative_to(REPO_ROOT)
        rel_latest = latest_link.relative_to(REPO_ROOT)

        print("\n" + "=" * 76)
        print(" Detached Job Submitted")
        print("=" * 76)
        print(f"  PID / PGID  : {pid}")
        print(f"  Command     : {final_cmd}")
        print(f"  Log file    : {rel_log}")
        print(f"  Latest link : {rel_latest}")
        print("-" * 76)
        print(f"  Watch live  : tail -f {rel_latest}")
        print(f"  Check status: ./submit_job.py   (select 'Status & Manage Submitted Jobs')")
        print(f"  Stop job    : kill -- -{pid}")
        print("=" * 76 + "\n")

        if confirm == "submit_and_tail":
            print(f"Attaching `tail -f {rel_log}` (Press Ctrl+C anytime; job PID {pid} keeps running)...\n")
            try:
                subprocess.run(["tail", "-n", "+1", "-f", str(log_path)], check=False)
            except KeyboardInterrupt:
                print(f"\nDetached from log view. Background job PID {pid} is still running.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
