#!/usr/bin/env python3
"""
submit_job.py

Interactive arrow-key terminal launcher for detached (`nohup`-style) MulBio
data preprocessing, tensorization, and training jobs.

Features:
  - Zero third-party dependencies (uses Python stdlib `curses` with a clean
    numbered-prompt fallback if run in a non-curses terminal).
  - Auto-discovers available datasets under `data/*/` (and their tier status)
    plus training configs under `configs/*.json`.
  - Standardized logging under `logs/`:
      * `logs/<target>_<stage>_<YYYYMMDD_HHMMSS>.log`
      * `logs/<target>_<stage>_latest.log` (symlink for quick `tail -f`)
      * Appends `[START]` header and `[EXIT] code=$? at <ISO-time>` footer.

Usage:
    chmod +x submit_job.py
    python3 submit_job.py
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
import subprocess
import sys
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
CONFIGS_DIR = REPO_ROOT / "configs"
LOGS_DIR = REPO_ROOT / "logs"
TRAINER_SCRIPT = REPO_ROOT / "trainer.py"

VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    path: Path
    scripts: tuple[str, ...]  # subset of ("1_download.py", "2_preprocess.py", "3_tensorize.py")
    has_raw: bool
    tier2_subjects: int
    tier3_subjects: int


@dataclass(frozen=True)
class MenuOption:
    label: str
    value: str
    detail: str = ""


# ---------------------------------------------------------------------------
# Discovery Helpers
# ---------------------------------------------------------------------------
def _count_subdirs(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    try:
        return sum(1 for p in directory.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return 0


def _dir_nonempty(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    try:
        return any(not p.name.startswith(".") for p in directory.iterdir())
    except OSError:
        return False


def discover_datasets() -> list[DatasetInfo]:
    """Scan `data/*/` for dataset directories containing pipeline step scripts."""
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
    """Scan `configs/*.json` for trainer experiment configs."""
    if not CONFIGS_DIR.is_dir():
        return []
    return sorted(p for p in CONFIGS_DIR.rglob("*.json") if p.is_file() and not p.name.startswith("."))


def build_script_invocation(dataset_name: str, script_filename: str, extra_args: str) -> str:
    """
    Use `python3 -u -m data.<dataset>.<stem>` when `<dataset>` is a valid Python
    identifier (e.g. `mimic_iv`, `adni`), and `python3 -u data/<dataset>/<file>`
    when `<dataset>` starts with a digit (e.g. `1000_genomes`).
    """
    py = shlex.quote(sys.executable or "python3")
    stem = script_filename[:-3] if script_filename.endswith(".py") else script_filename
    if VALID_IDENT_RE.match(dataset_name) and VALID_IDENT_RE.match(stem):
        base_cmd = f"{py} -u -m data.{dataset_name}.{stem}"
    else:
        rel_path = Path("data") / dataset_name / script_filename
        base_cmd = f"{py} -u {shlex.quote(str(rel_path))}"

    extra = extra_args.strip()
    return f"{base_cmd} {extra}".strip() if extra else base_cmd


def find_running_mulbio_jobs() -> list[str]:
    """Query `ps` for currently active MulBio Python pipeline/trainer processes."""
    try:
        res = subprocess.run(
            ["ps", "-eo", "pid,etime,%cpu,%mem,rss,args"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []

    matches: list[str] = []
    my_pid = str(os.getpid())
    keywords = ("2_preprocess", "3_tensorize", "1_download", "trainer.py")
    for line in res.stdout.splitlines()[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 5)
        if len(parts) < 6 or parts[0] == my_pid:
            continue
        cmd_str = parts[5]
        if any(k in cmd_str for k in keywords) and "grep" not in cmd_str:
            rss_mb = int(parts[4]) / 1024.0 if parts[4].isdigit() else 0.0
            matches.append(
                f"PID {parts[0]:>7} | up {parts[1]:>9} | CPU {parts[2]:>5}% | "
                f"RSS {rss_mb:>7.0f} MB | {cmd_str}"
            )
    return matches


# ---------------------------------------------------------------------------
# Curses Arrow-Key UI (with clean TTY fallback)
# ---------------------------------------------------------------------------
def _curses_select(
    stdscr: curses.window,
    title: str,
    subtitle: str,
    options: Sequence[MenuOption],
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
        sel_attr = (curses.color_pair(2) | curses.A_BOLD) if has_colors else curses.A_REVERSE

        stdscr.addnstr(1, 2, title, max(1, max_x - 4), title_attr)
        if subtitle:
            stdscr.addnstr(2, 2, subtitle, max(1, max_x - 4), curses.A_NORMAL)
        stdscr.addnstr(
            3, 2,
            "Use ↑/↓ (or j/k) to move, Enter to select, q/Esc to cancel.",
            max(1, max_x - 4),
            hint_attr,
        )

        list_start_y = 5
        detail_box_rows = 4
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
            attr = sel_attr if real_i == idx else curses.A_NORMAL
            stdscr.addnstr(y, 2, padded, max(1, max_x - 4), attr)

        # Selected option detail footer
        current_detail = options[idx].detail
        if current_detail and max_y >= list_start_y + 3:
            footer_y = max_y - 2
            stdscr.addnstr(footer_y, 2, f"Info: {current_detail}", max(1, max_x - 4), hint_attr)

        stdscr.refresh()
        key = stdscr.getch()

        if key in (curses.KEY_UP, ord("k"), ord("K")):
            idx = (idx - 1) % len(options)
        elif key in (curses.KEY_DOWN, ord("j"), ord("J")):
            idx = (idx + 1) % len(options)
        elif key in (curses.KEY_ENTER, 10, 13):
            return options[idx].value
        elif key in (27, ord("q"), ord("Q")):
            return None


def select_menu(title: str, options: Sequence[MenuOption], subtitle: str = "") -> str | None:
    """Render an arrow-key menu via curses, falling back to numbered input if non-TTY."""
    if not options:
        return None
    if sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb":
        try:
            return curses.wrapper(_curses_select, title, subtitle, options)
        except curses.error:
            pass

    # Fallback numbered prompt
    print(f"\n=== {title} ===")
    if subtitle:
        print(subtitle)
    for i, opt in enumerate(options, start=1):
        extra = f"  ({opt.detail})" if opt.detail else ""
        print(f"  [{i}] {opt.label}{extra}")
    print("  [q] Cancel")
    while True:
        raw = input("Select option: ").strip()
        if raw.lower() in ("q", "quit", "exit", ""):
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1].value


def prompt_text(prompt_label: str, default: str = "") -> str:
    """Standard readline-enabled line prompt after exiting curses screen."""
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
def launch_detached_job(job_slug: str, inner_command: str) -> tuple[int, Path, Path]:
    """
    Launch `inner_command` inside a detached `nohup bash -c '...'` session,
    streaming unbuffered stdout/stderr to `logs/<job_slug>_<timestamp>.log`
    with automatic `[START]` and `[EXIT]` telemetry markers.
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    ts_tag = now_utc.strftime("%Y%m%d_%H%M%S")

    safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_slug).strip("_")
    log_path = LOGS_DIR / f"{safe_slug}_{ts_tag}.log"
    latest_link = LOGS_DIR / f"{safe_slug}_latest.log"
    pid_path = LOGS_DIR / f"{safe_slug}_latest.pid"

    # Bash wrapper prints start metadata, runs pipeline, and records exact exit code (incl. 137 OOM / 143 SIGTERM)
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
            start_new_session=True,  # Equivalent to setsid / disown (survives SSH disconnect)
            close_fds=True,
        )

    pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")

    # Atomically refresh `<job_slug>_latest.log` symlink
    tmp_link = LOGS_DIR / f".tmp_{safe_slug}_latest.log"
    try:
        tmp_link.unlink(missing_ok=True)
        tmp_link.symlink_to(log_path.name)
        tmp_link.replace(latest_link)
    except OSError:
        latest_link = log_path

    # Append audit entry to `logs/jobs_history.jsonl`
    history_entry = {
        "submitted_utc": now_utc.isoformat(),
        "pid": proc.pid,
        "job_slug": safe_slug,
        "command": inner_command,
        "log_file": str(log_path.relative_to(REPO_ROOT)),
    }
    with open(LOGS_DIR / "jobs_history.jsonl", "a", encoding="utf-8") as hist_fh:
        hist_fh.write(json.dumps(history_entry) + "\n")

    return proc.pid, log_path, latest_link


# ---------------------------------------------------------------------------
# Interactive Workflow Builders
# ---------------------------------------------------------------------------
def build_dataset_workflow(ds: DatasetInfo) -> tuple[str, str] | None:
    """Guide user through stage & flag choices for a selected `data/<dataset>` folder."""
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
    if stage in (None, "__back__"):
        return None

    # Subject count preset
    subj_presets = [
        MenuOption("All subjects (--max-subjects 0)", "0", "Process entire available cohort."),
        MenuOption("Smoke test: 5 subjects (--max-subjects 5)", "5", "Quick end-to-end verification."),
        MenuOption("Small batch: 50 subjects (--max-subjects 50)", "50", "Fast dev subset."),
        MenuOption("Medium batch: 200 subjects (--max-subjects 200)", "200", " pilot cohort."),
        MenuOption("Large batch: 2,000 subjects (--max-subjects 2000)", "2000", "Mid-scale run."),
        MenuOption("Custom / No --max-subjects flag...", "__custom__", "Enter a custom integer or skip flag."),
    ]
    subj_choice = select_menu(
        title=f"{ds.name} ({stage}) — Subject Limit",
        subtitle="Choose how many subjects to process in this submission.",
        options=subj_presets,
    )
    if subj_choice is None:
        return None

    flag_parts: list[str] = []
    if subj_choice == "__custom__":
        custom_n = prompt_text("Enter --max-subjects integer (leave blank to omit flag)", default="")
        if custom_n:
            flag_parts.append(f"--max-subjects {shlex.quote(custom_n)}")
    elif stage != "1_download.py":
        flag_parts.append(f"--max-subjects {subj_choice}")

    # Overwrite toggle
    ow_choice = select_menu(
        title=f"{ds.name} ({stage}) — Existing Output Behavior",
        options=[
            MenuOption("Resume / Skip already completed subjects (Recommended)", "resume", "Omits --overwrite."),
            MenuOption("Overwrite existing outputs (--overwrite)", "overwrite", "Rebuilds all selected subjects."),
        ],
    )
    if ow_choice is None:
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

    if stage == "chain_2_3":
        cmd_2 = build_script_invocation(ds.name, "2_preprocess.py", joined_flags)
        cmd_3 = build_script_invocation(ds.name, "3_tensorize.py", joined_flags)
        full_cmd = f"{cmd_2} && {cmd_3}"
        slug = f"{ds.name}_2_preprocess_3_tensorize"
    else:
        full_cmd = build_script_invocation(ds.name, stage, joined_flags)
        slug = f"{ds.name}_{stage[:-3]}"

    return slug, full_cmd


def build_trainer_workflow(configs: Sequence[Path]) -> tuple[str, str] | None:
    """Guide user through selecting a JSON config for `trainer.py`."""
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
    if chosen_cfg in (None, "__back__"):
        return None

    extra_cli = prompt_text("Optional extra trainer.py arguments (press Enter for none)", default="")
    py = shlex.quote(sys.executable or "python3")
    cmd = f"{py} -u trainer.py {shlex.quote(chosen_cfg)} {extra_cli}".strip()
    cfg_stem = Path(chosen_cfg).stem
    return f"train_{cfg_stem}", cmd


def show_active_jobs_screen() -> None:
    """Print active MulBio background PIDs and recent log files."""
    print("\n" + "=" * 76)
    print(" Active MulBio Background Processes")
    print("=" * 76)
    running = find_running_mulbio_jobs()
    if running:
        for line in running:
            print(f"  {line}")
    else:
        print("  (No running 1_download / 2_preprocess / 3_tensorize / trainer.py jobs found.)")

    print("\n" + "-" * 76)
    print(f" Recent Logs in {LOGS_DIR.relative_to(REPO_ROOT) if LOGS_DIR.exists() else 'logs/'}/")
    print("-" * 76)
    if LOGS_DIR.is_dir():
        real_logs = sorted(
            (p for p in LOGS_DIR.glob("*.log") if not p.is_symlink()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:8]
        if real_logs:
            for lp in real_logs:
                sz_kb = lp.stat().st_size / 1024.0
                mtime = datetime.fromtimestamp(lp.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                # Check last line for [EXIT]
                last_line = ""
                try:
                    lines = lp.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                    if lines:
                        last_line = lines[-1][:70]
                except OSError:
                    pass
                print(f"  {mtime} | {sz_kb:>8.1f} KB | {lp.name}")
                if last_line:
                    print(f"      └─ {last_line}")
        else:
            print("  (No .log files in logs/ yet.)")
    else:
        print("  (logs/ folder has not been created yet.)")

    input("\nPress Enter to return to menu...")


# ---------------------------------------------------------------------------
# Main Loop
# ---------------------------------------------------------------------------
def main() -> int:
    while True:
        datasets = discover_datasets()
        configs = discover_configs()
        active_count = len(find_running_mulbio_jobs())

        top_options: list[MenuOption] = []
        for ds in datasets:
            scripts_label = ", ".join(s.replace(".py", "") for s in ds.scripts) or "no scripts"
            top_options.append(
                MenuOption(
                    label=f"Dataset: {ds.name:<16} [{scripts_label}]",
                    value=f"ds:{ds.name}",
                    detail=(
                        f"1_raw={'ready' if ds.has_raw else 'empty'} | "
                        f"2_preprocessed={ds.tier2_subjects:,} subj | "
                        f"3_tensor={ds.tier3_subjects:,} subj"
                    ),
                )
            )

        if TRAINER_SCRIPT.is_file() and configs:
            top_options.append(
                MenuOption(
                    label=f"Train JEPA Model (`trainer.py`)  [{len(configs)} config(s) in configs/]",
                    value="__trainer__",
                    detail="Submit a detached GPU/CPU training experiment from configs/*.json.",
                )
            )

        top_options.append(
            MenuOption(
                label=f"Status: View Active Jobs ({active_count} running) & Recent Logs",
                value="__status__",
                detail="Inspect live PIDs, RAM usage, and recent logs/<job>.log statuses.",
            )
        )
        top_options.append(MenuOption(label="Quit", value="__quit__", detail="Exit launcher."))

        choice = select_menu(
            title="MulBio Detached Job Launcher (nohup + logs/)",
            subtitle=f"Repo: {REPO_ROOT}   |   Logs dir: {LOGS_DIR.relative_to(REPO_ROOT)}/",
            options=top_options,
        )

        if choice in (None, "__quit__"):
            return 0

        if choice == "__status__":
            show_active_jobs_screen()
            continue

        job_spec: tuple[str, str] | None = None
        if choice == "__trainer__":
            job_spec = build_trainer_workflow(configs)
        elif choice.startswith("ds:"):
            ds_name = choice.split(":", 1)[1]
            matched = next((d for d in datasets if d.name == ds_name), None)
            if matched is not None:
                job_spec = build_dataset_workflow(matched)

        if job_spec is None:
            continue

        job_slug, final_cmd = job_spec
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
        )

        if confirm not in ("submit", "submit_and_tail"):
            continue

        pid, log_path, latest_link = launch_detached_job(job_slug, final_cmd)
        rel_log = log_path.relative_to(REPO_ROOT)
        rel_latest = latest_link.relative_to(REPO_ROOT)

        print("\n" + "=" * 76)
        print(" Detached Job Submitted")
        print("=" * 76)
        print(f"  PID         : {pid}")
        print(f"  Command     : {final_cmd}")
        print(f"  Log file    : {rel_log}")
        print(f"  Latest link : {rel_latest}")
        print("-" * 76)
        print(f"  Watch live  : tail -f {rel_latest}")
        print(f"  Check alive : ps -fp {pid}")
        print(f"  Stop job    : kill -- -{pid}   # kills entire process group cleanly")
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