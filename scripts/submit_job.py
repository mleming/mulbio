#!/usr/bin/env python3
"""
scripts/submit_job.py

Orchestrates MulBio's three-tier dataset pipelines (`1_download.py`,
`2_preprocess.py`, `3_tensorize.py`) across one or more cohorts in `datasets/`.

Every stage is invoked with zero CLI arguments by default, matching the
zero-argument cohort contract (`adni`, `oasis`, `abide`, `openneuro`,
`1000_genomes`, `mimic_iv`, `eicu`). Cohorts that omit `1_download.py`
(such as `adni`, hosted behind LONI IDA's interactive web portal) are skipped
gracefully during the `download` stage.

Usage examples:
    # List discovered cohorts and which stages exist
    python3 scripts/submit_job.py --list

    # Dry-run all three stages for a single cohort
    python3 scripts/submit_job.py --cohorts openneuro --dry-run

    # Run only preprocess + tensorize across multiple cohorts
    python3 scripts/submit_job.py --cohorts abide openneuro --stages 2_preprocess 3_tensorize

    # Run all stages sequentially across every discovered cohort
    python3 scripts/submit_job.py --all --stages 1_download 2_preprocess 3_tensorize
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

STAGE_FILES: dict[str, str] = {
    "1_download": "1_download.py",
    "2_preprocess": "2_preprocess.py",
    "3_tensorize": "3_tensorize.py",
}
STAGE_ALIASES: dict[str, str] = {
    "1": "1_download",
    "download": "1_download",
    "1_download": "1_download",
    "2": "2_preprocess",
    "preprocess": "2_preprocess",
    "2_preprocess": "2_preprocess",
    "3": "3_tensorize",
    "tensorize": "3_tensorize",
    "3_tensorize": "3_tensorize",
}
DEFAULT_STAGE_ORDER: tuple[str, ...] = ("1_download", "2_preprocess", "3_tensorize")


def resolve_repo_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.resolve()
        if (root / "datasets").is_dir():
            return root
        raise SystemExit(f"Could not find `datasets/` under {root}.")
    here = Path(__file__).resolve()
    for cand in (here.parent, here.parents[1] if len(here.parents) > 1 else here.parent, Path.cwd().resolve()):
        if (cand / "datasets").is_dir():
            return cand
    raise SystemExit("Could not locate `datasets/`. Run from `~/mulbio` or pass `--repo-root`.")


def discover_cohorts(datasets_dir: Path) -> dict[str, dict[str, Path]]:
    """Return `{cohort: {stage_name: script_path}}` for every cohort folder under `datasets/`."""
    found: dict[str, dict[str, Path]] = {}
    if not datasets_dir.is_dir():
        return found
    for child in sorted(datasets_dir.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        stages = {
            stage_key: child / fname
            for stage_key, fname in STAGE_FILES.items()
            if (child / fname).is_file()
        }
        if stages:
            found[child.name] = stages
    return found


def normalize_stages(raw_stages: list[str] | None) -> list[str]:
    if not raw_stages:
        return list(DEFAULT_STAGE_ORDER)
    out: list[str] = []
    for tok in raw_stages:
        key = STAGE_ALIASES.get(tok.strip().lower())
        if key is None:
            raise SystemExit(
                f"Unknown stage {tok!r}. Expected one of: download/1, preprocess/2, tensorize/3."
            )
        if key not in out:
            out.append(key)
    return out


def build_stage_env(repo_root: Path, min_free_gb: float | None) -> dict[str, str]:
    env = dict(os.environ)
    src_dir = str(repo_root / "src")
    prev_py = env.get("PYTHONPATH", "")
    py_parts = [p for p in prev_py.split(os.pathsep) if p]
    if src_dir not in py_parts:
        py_parts.insert(0, src_dir)
    if str(repo_root) not in py_parts:
        py_parts.append(str(repo_root))
    env["PYTHONPATH"] = os.pathsep.join(py_parts)
    if min_free_gb is not None:
        env["MULBIO_MIN_FREE_GB"] = str(min_free_gb)
    return env


def run_stage(
    *,
    repo_root: Path,
    cohort: str,
    stage: str,
    script_path: Path,
    env: dict[str, str],
    log_dir: Path | None,
    dry_run: bool,
) -> dict[str, Any]:
    cmd = [sys.executable, str(script_path)]
    rel_script = script_path.relative_to(repo_root).as_posix()

    if dry_run:
        print(f"[DRY-RUN] {cohort}:{stage} -> {' '.join(cmd)}")
        return {"cohort": cohort, "stage": stage, "script": rel_script, "status": "dry_run", "elapsed_sec": 0.0}

    print(f"\n[SUBMIT] === {cohort} / {stage} ({rel_script}) ===")
    t0 = time.monotonic()

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        log_path = log_dir / f"{cohort}_{stage}_{stamp}.log"
        print(f"[SUBMIT] Logging output -> {log_path}")
        with open(log_path, "w", encoding="utf-8") as log_fh:
            proc = subprocess.run(cmd, cwd=repo_root, env=env, stdout=log_fh, stderr=subprocess.STDOUT, check=False)
    else:
        log_path = None
        proc = subprocess.run(cmd, cwd=repo_root, env=env, check=False)

    elapsed = round(time.monotonic() - t0, 2)
    status = "ok" if proc.returncode == 0 else f"failed(rc={proc.returncode})"
    print(f"[SUBMIT] Finished {cohort}/{stage} | status={status} | elapsed={elapsed:.1f}s")
    return {
        "cohort": cohort,
        "stage": stage,
        "script": rel_script,
        "status": status,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "log_file": str(log_path) if log_path else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=None, help="Path to mulbio repository root.")
    parser.add_argument("--cohorts", nargs="+", default=None, help="Cohort folder name(s) under datasets/.")
    parser.add_argument("--all", action="store_true", help="Run across all discovered cohorts under datasets/.")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=None,
        help="Stages to run: `1_download`/`download`, `2_preprocess`/`preprocess`, `3_tensorize`/`tensorize` (default: all 3).",
    )
    parser.add_argument("--list", action="store_true", help="List discovered cohorts and available stages, then exit.")
    parser.add_argument("--min-free-gb", type=float, default=None, help="Set MULBIO_MIN_FREE_GB for child scripts.")
    parser.add_argument("--log-dir", type=Path, default=None, help="Optional directory to write per-stage .log files.")
    parser.add_argument("--keep-going", action="store_true", help="Continue remaining cohorts/stages if a step fails.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    args = parser.parse_args(argv)

    repo_root = resolve_repo_root(args.repo_root)
    discovered = discover_cohorts(repo_root / "datasets")

    if args.list or (not args.cohorts and not args.all):
        print(f"Discovered {len(discovered)} cohort(s) under {repo_root / 'datasets'}:")
        for c_name, stage_map in discovered.items():
            avail = ", ".join(s for s in DEFAULT_STAGE_ORDER if s in stage_map)
            print(f"  - {c_name:14s} [{avail}]")
        if not args.list:
            print("\nPass `--cohorts <name...>` or `--all` to execute stages.")
        return 0

    if args.all:
        selected_cohorts = list(discovered.keys())
    else:
        missing = [c for c in args.cohorts if c not in discovered]
        if missing:
            raise SystemExit(
                f"Unknown cohort(s): {missing}. Available cohorts: {sorted(discovered.keys())}"
            )
        selected_cohorts = list(dict.fromkeys(args.cohorts))

    stages = normalize_stages(args.stages)
    env = build_stage_env(repo_root, args.min_free_gb)

    results: list[dict[str, Any]] = []
    any_failed = False

    for cohort in selected_cohorts:
        stage_map = discovered[cohort]
        for stage in stages:
            script_path = stage_map.get(stage)
            if script_path is None:
                print(f"[SKIP] {cohort}/{stage}: script not present (e.g. manual portal download).")
                results.append({"cohort": cohort, "stage": stage, "status": "skipped_missing", "elapsed_sec": 0.0})
                continue

            rec = run_stage(
                repo_root=repo_root,
                cohort=cohort,
                stage=stage,
                script_path=script_path,
                env=env,
                log_dir=args.log_dir,
                dry_run=args.dry_run,
            )
            results.append(rec)

            if rec.get("returncode", 0) != 0:
                any_failed = True
                if not args.keep_going:
                    break
        if any_failed and not args.keep_going:
            break

    print("\n=== submit_job Summary ===")
    for r in results:
        print(f"  - {r['cohort']:14s} {r['stage']:13s} {r['status']:18s} ({r['elapsed_sec']:.1f}s)")

    if args.log_dir is not None and not args.dry_run:
        summary_path = args.log_dir / "submit_job_summary.json"
        summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
