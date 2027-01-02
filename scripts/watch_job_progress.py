#!/usr/bin/env python3
"""Tee stdin from a detached `mulbio-submit` job to stdout while emitting
throttled structured JSONL lifecycle & progress events for Google Cloud Logging.

Usage (lifecycle event):
    python3 scripts/watch_job_progress.py --emit-event \
        --job-id mimic_iv_20270102_160000 --job-name mimic_iv_2_preprocess \
        --target-key ds:mimic_iv --status RUNNING --pid 12345 \
        --log-file logs/mimic_iv_20270102_160000.log

Usage (stream tee + progress parser):
    <command> 2>&1 | python3 -u scripts/watch_job_progress.py \
        --job-id mimic_iv_20270102_160000 --job-name mimic_iv_2_preprocess \
        --target-key ds:mimic_iv --log-file logs/mimic_iv_20270102_160000.log \
        --interval 15
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLOUD_LOG = REPO_ROOT / "logs" / "mulbio_jobs.jsonl"

# Matches e.g.:
#   "400/2,500 subjects", "200/1,000 series", "10,000/50,000 DICOM headers",
#   "[SKIP  16/24]", "[SHARD 3/24]", "[HASH  5/24]"
PROGRESS_RE = re.compile(
    r"(?:"
    r"(?P<done>\d[\d,]*)\s*/\s*(?P<total>\d[\d,]*)\s+"
    r"(?P<unit>subjects?|series|shards?|patients?|files?|volumes?|records?|dicom\s+headers?|samples?)"
    r"|"
    r"\[(?P<tag>SKIP|SHARD|HASH)\s+(?P<done2>\d+)\s*/\s*(?P<total2>\d+)\]"
    r")",
    re.IGNORECASE,
)

# Matches Stage 2 / Stage 3 training progress lines:
#   "[STAGE2] epoch=03/10 | batches=12 | loss=0.41200 | ..."
#   "[STAGE3] epoch=02/10 | batches=8 | total=0.35100 | ..."
EPOCH_RE = re.compile(
    r"epoch\s*=\s*(?P<ep>\d+)\s*/\s*(?P<ep_total>\d+)"
    r"(?:.*?(?:loss|total)\s*=\s*(?P<loss>[0-9]+(?:\.[0-9]+)?))?",
    re.IGNORECASE,
)

# Matches explicit structured progress tags emitted by scripts:
#   "[METRIC] subjects_done=1200 subjects_total=5000 loss=0.312"
METRIC_KV_RE = re.compile(r"\[METRIC\]\s+(.+)$")


def utc_timestamp() -> str:
    """ISO-8601 UTC timestamp compatible with Ops Agent strptime `%Y-%m-%dT%H:%M:%S.%f%z`."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f%z")


def severity_for_status(status: str) -> str:
    st = status.upper()
    if st == "FAILED":
        return "ERROR"
    if st == "TERMINATED":
        return "WARNING"
    return "INFO"


def append_jsonl(cloud_log_path: Path, record: dict[str, Any]) -> None:
    """Append one compact JSON record to the Ops Agent watched JSONL file."""
    cloud_log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, separators=(",", ":")) + "\n"
    with cloud_log_path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def parse_progress_line(line: str) -> dict[str, Any] | None:
    """Extract numeric progress fields from a single log line, if present."""
    m_kv = METRIC_KV_RE.search(line)
    if m_kv:
        out: dict[str, Any] = {}
        for tok in m_kv.group(1).split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            k = k.strip()
            v = v.strip().rstrip(",;")
            if not k:
                continue
            try:
                out[k] = int(v) if v.isdigit() else float(v)
            except ValueError:
                out[k] = v
        if out:
            return out

    m_ep = EPOCH_RE.search(line)
    if m_ep:
        ep = int(m_ep.group("ep"))
        ep_total = int(m_ep.group("ep_total"))
        res: dict[str, Any] = {
            "subjects_done": ep,
            "subjects_total": ep_total,
            "epoch": ep,
            "epochs_total": ep_total,
            "unit": "epochs",
        }
        if m_ep.group("loss"):
            res["loss"] = float(m_ep.group("loss"))
        return res

    m_prog = PROGRESS_RE.search(line)
    if m_prog:
        d_str = m_prog.group("done") or m_prog.group("done2")
        t_str = m_prog.group("total") or m_prog.group("total2")
        if d_str and t_str:
            done = int(d_str.replace(",", ""))
            total = int(t_str.replace(",", ""))
            raw_unit = m_prog.group("unit") or "shards"
            unit = " ".join(raw_unit.lower().split())
            return {
                "subjects_done": done,
                "subjects_total": total,
                "unit": unit,
            }
    return None


def emit_lifecycle_event(args: argparse.Namespace) -> int:
    status = str(args.status).upper()
    record: dict[str, Any] = {
        "timestamp": utc_timestamp(),
        "severity": severity_for_status(status),
        "message": f"mulbio-submit job {args.job_name} -> {status}",
        "job_id": args.job_id,
        "job_name": args.job_name,
        "target_key": args.target_key,
        "status": status,
        "pid": args.pid,
        "exit_code": args.exit_code,
        "duration_sec": args.duration_sec,
        "host": socket.gethostname(),
        "command": args.command,
        "log_file": args.log_file,
    }
    append_jsonl(args.cloud_log, record)
    return 0


def stream_and_watch(args: argparse.Namespace) -> int:
    start_ts = time.monotonic()
    last_emit = 0.0
    host = socket.gethostname()
    interval = max(1.0, float(args.interval))

    for line in sys.stdin:
        sys.stdout.write(line)
        sys.stdout.flush()

        parsed = parse_progress_line(line)
        if not parsed:
            continue

        done_raw = parsed.get("subjects_done")
        total_raw = parsed.get("subjects_total")
        done = int(done_raw) if isinstance(done_raw, (int, float)) else None
        total = int(total_raw) if isinstance(total_raw, (int, float)) else None

        now = time.monotonic()
        is_final = done is not None and total is not None and total > 0 and done >= total
        if not is_final and (now - last_emit) < interval:
            continue
        last_emit = now

        elapsed_min = max((now - start_ts) / 60.0, 1e-6)
        unit = str(parsed.get("unit", "subjects"))
        pct = round(100.0 * done / total, 2) if (done is not None and total and total > 0) else None
        rate = round(done / elapsed_min, 2) if done is not None else None

        if done is not None and total is not None:
            msg = f"{args.job_name}: {done:,}/{total:,} {unit}"
        elif done is not None:
            msg = f"{args.job_name}: {done:,} {unit}"
        else:
            msg = f"{args.job_name}: progress update"

        record: dict[str, Any] = {
            "timestamp": utc_timestamp(),
            "severity": "INFO",
            "message": msg,
            "job_id": args.job_id,
            "job_name": args.job_name,
            "target_key": args.target_key,
            "status": "PROGRESS",
            "pid": args.pid if args.pid is not None else os.getppid(),
            "unit": unit,
            "subjects_done": done,
            "subjects_total": total,
            "progress_pct": pct,
            "rate_per_min": rate,
            "host": host,
            "log_file": args.log_file,
        }
        for extra_k in ("epoch", "epochs_total", "loss"):
            if extra_k in parsed:
                record[extra_k] = parsed[extra_k]

        try:
            append_jsonl(args.cloud_log, record)
        except OSError:
            # Never break the underlying training/ETL job if cloud log append fails
            pass

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--target-key", default="other")
    parser.add_argument("--log-file", default="")
    parser.add_argument("--cloud-log", type=Path, default=DEFAULT_CLOUD_LOG)
    parser.add_argument("--pid", type=int, default=None)
    parser.add_argument("--interval", type=float, default=15.0)
    parser.add_argument("--emit-event", action="store_true")
    parser.add_argument("--status", default="RUNNING")
    parser.add_argument("--exit-code", type=int, default=None)
    parser.add_argument("--duration-sec", type=float, default=None)
    parser.add_argument("--command", default="")
    args = parser.parse_args(argv)

    if args.emit_event:
        return emit_lifecycle_event(args)
    return stream_and_watch(args)


if __name__ == "__main__":
    raise SystemExit(main())
